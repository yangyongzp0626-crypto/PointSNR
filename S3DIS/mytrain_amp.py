import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="mymodel")
parser.add_argument("--config", type=str, default="config")
parser.add_argument("--cur_id", type=str, default="mymodel")
args = parser.parse_args()

MODEL = args.model
CONFIG = args.config
CUR_ID = args.cur_id

import importlib

MODEL_module = importlib.import_module(MODEL)
CONFIG_module = importlib.import_module(CONFIG)

print(args.model)
print(args.config)

import os
print(os.path.basename(__file__))

import torch
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from s3dis import S3DIS, s3dis_collate_fn
from torch.utils.data import DataLoader
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).absolute().parent.parent))

from utils.timm.scheduler.cosine_lr import CosineLRScheduler
from utils.timm.optim import create_optimizer_v2
import utils.util as util

from time import time


# =========================================================
# 1. Model / Config
# =========================================================


MyModel = getattr(MODEL_module, "MyModel")


s3dis_args = getattr(CONFIG_module, "s3dis_args")
s3dis_warmup_args = getattr(CONFIG_module, "s3dis_warmup_args")
my_args = getattr(CONFIG_module, "my_args")

batch_size = getattr(CONFIG_module, "batch_size")
lr = getattr(CONFIG_module, "learning_rate")
ls = getattr(CONFIG_module, "label_smoothing")
epoch = getattr(CONFIG_module, "epoch")
warmup = getattr(CONFIG_module, "warmup")

cur_id = CUR_ID

torch.set_float32_matmul_precision("high")


# =========================================================
# 2. SNM diversity loss 配置
# =========================================================

use_aux_loss = True

# SNM diversity loss 的最大权重
div_max_weight = 1e-4

# 前 30% epoch 不加 div_loss，后面逐渐增加
div_warmup_ratio = 0.3

# 限制 div_term 最大不超过 main_loss 的 0.5%
div_max_ratio = 0.005


def get_div_weight(
    cur_epoch,
    total_epochs,
    max_weight=1e-4,
    warmup_ratio=0.3,
):
    start_epoch = int(total_epochs * warmup_ratio)

    if cur_epoch < start_epoch:
        return 0.0

    progress = (cur_epoch - start_epoch) / max(
        1,
        total_epochs - start_epoch,
    )

    progress = min(progress, 1.0)

    return max_weight * progress


# =========================================================
# 3. Warmup
# =========================================================

def warmup_fn(model, dataset):
    model.train()

    traindlr = DataLoader(
        dataset,
        batch_size=len(dataset),
        collate_fn=s3dis_collate_fn,
        pin_memory=True,
        num_workers=6,
    )

    for xyz, feature, indices, pts, y in traindlr:
        xyz = xyz.cuda(non_blocking=True)
        feature = feature.cuda(non_blocking=True)

        indices = [
            ii.cuda(non_blocking=True).long()
            for ii in indices[::-1]
        ]

        pts = pts.tolist()[::-1]

        y = y.cuda(non_blocking=True)

        with autocast('cuda'):
            # warmup 这里不强制使用 SNM div_loss，只保持原来的 BN / closs warmup 逻辑
            p, closs = model(
                xyz,
                feature,
                indices,
                pts,
            )

            loss = F.cross_entropy(
                p,
                y,
            ) + closs

        loss.backward()


# =========================================================
# 4. Output dirs / logger
# =========================================================

os.makedirs(f"output/log/{cur_id}", exist_ok=True)
os.makedirs(f"output/model/{cur_id}", exist_ok=True)

logfile = f"output/log/{cur_id}/out.log"
errfile = f"output/log/{cur_id}/err.log"

logfile = open(logfile, "a", 1)
errfile = open(errfile, "a", 1)

sys.stdout = logfile
sys.stderr = errfile

print("S3DIS + SubNeighborhoodMax")
print(f"model: {MODEL}")
print(f"config: {CONFIG}")
print(f"use_aux_loss: {use_aux_loss}")
print(f"div_max_weight: {div_max_weight}")
print(f"div_warmup_ratio: {div_warmup_ratio}")
print(f"div_max_ratio: {div_max_ratio}")


# =========================================================
# 5. DataLoader
# =========================================================

traindlr = DataLoader(
    S3DIS(
        s3dis_args,
        partition="!5",
        loop=30,
    ),
    batch_size=batch_size,
    collate_fn=s3dis_collate_fn,
    shuffle=True,
    pin_memory=True,
    persistent_workers=True,
    drop_last=True,
    num_workers=16,
)

testdlr = DataLoader(
    S3DIS(
        s3dis_args,
        partition="5",
        loop=1,
        train=False,
    ),
    batch_size=1,
    collate_fn=s3dis_collate_fn,
    pin_memory=True,
    persistent_workers=True,
    num_workers=16,
)

step_per_epoch = len(traindlr)


# =========================================================
# 6. Model / Optimizer / Scheduler / Scaler
# =========================================================

model = MyModel(my_args).cuda()

optimizer = create_optimizer_v2(
    model,
    lr=lr,
    weight_decay=5e-2,
)

scheduler = CosineLRScheduler(
    optimizer,
    t_initial=epoch * step_per_epoch,
    lr_min=lr / 10000,
    warmup_t=warmup * step_per_epoch,
    warmup_lr_init=lr / 20,
)

scaler = GradScaler(device='cuda')


# =========================================================
# 7. Resume
# =========================================================

resume = False

if resume:
    start_epoch = util.load_state(
        f"output/model/{cur_id}/last.pt",
        model=model,
        optimizer=optimizer,
        scaler=scaler,
    )["start_epoch"]
else:
    start_epoch = 0

scheduler_step = start_epoch * step_per_epoch


# =========================================================
# 8. Meters
# =========================================================

metric = util.Metric(13)

ttls = util.AverageMeter()
mainls = util.AverageMeter()
corls = util.AverageMeter()
divls = util.AverageMeter()
divtermls = util.AverageMeter()
divratiols = util.AverageMeter()

best = 0


# =========================================================
# 9. Warmup
# =========================================================

warmup_fn(
    model,
    S3DIS(
        s3dis_warmup_args,
        partition="!5",
        loop=batch_size,
        warmup=True,
    ),
)


# =========================================================
# 10. Training / Validation
# =========================================================

for i in range(start_epoch, epoch):
    model.train()

    ttls.reset()
    mainls.reset()
    corls.reset()
    divls.reset()
    divtermls.reset()
    divratiols.reset()
    metric.reset()

    now = time()

    lambda_div = get_div_weight(
        cur_epoch=i,
        total_epochs=epoch,
        max_weight=div_max_weight,
        warmup_ratio=div_warmup_ratio,
    )

    for xyz, feature, indices, pts, y in traindlr:
        # 原来的 coordinate reconstruction loss 权重
        lam = scheduler_step / (epoch * step_per_epoch)
        lam = 3e-3 ** lam * .25

        scheduler.step(scheduler_step)
        scheduler_step += 1

        xyz = xyz.cuda(non_blocking=True)
        feature = feature.cuda(non_blocking=True)

        indices = [
            ii.cuda(non_blocking=True).long()
            for ii in indices[::-1]
        ]

        pts = pts.tolist()[::-1]

        y = y.cuda(non_blocking=True)

        with autocast('cuda'):
            if use_aux_loss:
                p, closs, aux = model(
                    xyz,
                    feature,
                    indices,
                    pts,
                    return_aux=True,
                )

                main_loss = F.cross_entropy(
                    p,
                    y,
                    label_smoothing=ls,
                )

                raw_div_loss = aux["div_loss"]

                div_term = lambda_div * raw_div_loss

                # 防止辅助 loss 初期过大
                max_div_term = div_max_ratio * main_loss.detach()

                div_term = torch.minimum(
                    div_term,
                    max_div_term,
                )

                div_ratio = div_term.detach() / (
                    main_loss.detach() + 1e-8
                )

            else:
                p, closs = model(
                    xyz,
                    feature,
                    indices,
                    pts,
                )

                main_loss = F.cross_entropy(
                    p,
                    y,
                    label_smoothing=ls,
                )

                raw_div_loss = main_loss.new_tensor(0.0)
                div_term = main_loss.new_tensor(0.0)
                div_ratio = main_loss.new_tensor(0.0)

            loss = main_loss + closs * lam + div_term

        metric.update(
            p.detach(),
            y,
        )

        ttls.update(loss.item())
        mainls.update(main_loss.item())
        corls.update(closs.detach().item())
        divls.update(raw_div_loss.detach().item())
        divtermls.update(div_term.detach().item())
        divratiols.update(div_ratio.detach().item())

        optimizer.zero_grad(set_to_none=True)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    print(f"epoch {i}:")
    print(
        f"loss: {round(ttls.avg, 4)} || "
        f"main_loss: {round(mainls.avg, 4)} || "
        f"closs: {round(corls.avg, 6)} || "
        f"raw_div_loss: {round(divls.avg, 6)} || "
        f"div_term: {round(divtermls.avg, 6)} || "
        f"div_ratio: {round(divratiols.avg, 6)} || "
        f"lambda_div: {lambda_div:.2e}"
    )

    metric.print("train:")

    # =====================================================
    # Validation
    # =====================================================

    model.eval()
    metric.reset()

    with torch.no_grad():
        for xyz, feature, indices, pts, y in testdlr:
            xyz = xyz.cuda(non_blocking=True)
            feature = feature.cuda(non_blocking=True)

            indices = [
                ii.cuda(non_blocking=True).long()
                for ii in indices[::-1]
            ]

            y = y.cuda(non_blocking=True)

            with autocast('cuda'):
                # eval 阶段不需要 return_aux，也不需要 closs
                p = model(
                    xyz,
                    feature,
                    indices,
                )

            metric.update(
                p,
                y,
            )

    metric.print("val:  ")

    print(f"duration: {time() - now}")

    cur = metric.miou

    if best < cur:
        best = cur
        print("new best!")

        util.save_state(
            f"output/model/{cur_id}/best.pt",
            model=model,
        )

    util.save_state(
        f"output/model/{cur_id}/last.pt",
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        start_epoch=i + 1,
    )