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

import torch
import torch.nn.functional as F
from torch.amp import autocast
from ScanObjectNN import ScanObjectNN
from torch.utils.data import DataLoader
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).absolute().parent.parent))

from utils.timm.scheduler.cosine_lr import CosineLRScheduler
from utils.timm.optim import create_optimizer_v2
import utils.util as util
import os
from time import time

print(os.path.basename(__file__))


# =========================================================
# 1. 模型与配置
# =========================================================

# 兼容两种命名：
# - 如果你的模型类叫 MyModel，就用 MyModel
# - 如果你的模型类还叫 PointAT，就用 PointAT
if hasattr(MODEL_module, "MyModel"):
    ModelClass = getattr(MODEL_module, "MyModel")
elif hasattr(MODEL_module, "PointAT"):
    ModelClass = getattr(MODEL_module, "PointAT")
else:
    raise AttributeError(
        f"{MODEL} 中没有找到 MyModel 或 PointAT，请检查模型文件里的类名。"
    )

my_args = getattr(CONFIG_module, "my_args")

batch_size = getattr(CONFIG_module, "batch_size")
lr = getattr(CONFIG_module, "learning_rate")
ls = getattr(CONFIG_module, "label_smoothing")
epoch = getattr(CONFIG_module, "epoch")
warmup = getattr(CONFIG_module, "warmup")


# =========================================================
# 2. SNM auxiliary diversity loss 配置
# =========================================================

use_aux_loss = True

div_max_weight = 1e-4
div_warmup_ratio = 0.3
div_max_ratio = 0.005
# div_max_ratio = 0.005 表示辅助损失项最多占 main_loss 的 0.5%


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
# 3. 基础设置
# =========================================================

torch.set_float32_matmul_precision("high")

cur_id = CUR_ID

os.makedirs(f"output/log/{cur_id}", exist_ok=True)
os.makedirs(f"output/model/{cur_id}", exist_ok=True)

logfile = f"output/log/{cur_id}/out.log"
errfile = f"output/log/{cur_id}/err.log"

logfile = open(logfile, "a", 1)
errfile = open(errfile, "a", 1)

sys.stdout = logfile
sys.stderr = errfile

print("base scanobjectnn + SubNeighborhoodMax")
print(f"model: {MODEL}")
print(f"config: {CONFIG}")
print(f"use_aux_loss: {use_aux_loss}")
print(f"div_max_weight: {div_max_weight}")
print(f"div_warmup_ratio: {div_warmup_ratio}")
print(f"div_max_ratio: {div_max_ratio}")


# =========================================================
# 4. DataLoader
# =========================================================

traindlr = DataLoader(
    ScanObjectNN(),
    batch_size=batch_size,
    shuffle=True,
    pin_memory=True,
    persistent_workers=True,
    drop_last=True,
    num_workers=6,
)

testdlr = DataLoader(
    ScanObjectNN(partition="test"),
    batch_size=batch_size,
    pin_memory=True,
    persistent_workers=True,
    num_workers=6,
)

step_per_epoch = len(traindlr)


# =========================================================
# 5. Model / Optimizer / Scheduler
# =========================================================

model = ModelClass(my_args).cuda()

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


# =========================================================
# 6. Resume
# =========================================================

resume = False

if resume:
    start_epoch = util.load_state(
        f"output/model/{cur_id}/last.pt",
        model=model,
        optimizer=optimizer,
    )["start_epoch"]
else:
    start_epoch = 0

scheduler_step = start_epoch * step_per_epoch


# =========================================================
# 7. Metric / Meters
# =========================================================

metric = util.Metric(my_args.num_classes)

ttls = util.AverageMeter()
mainls = util.AverageMeter()
divls = util.AverageMeter()
divtermls = util.AverageMeter()
divratiols = util.AverageMeter()

best = 0


# =========================================================
# 8. Training
# =========================================================

for i in range(start_epoch, epoch):
    model.train()

    ttls.reset()
    mainls.reset()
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

    for xyz, y in traindlr:
        scheduler.step(scheduler_step)
        scheduler_step += 1

        xyz = xyz.cuda(non_blocking=True)

        # ScanObjectNN 训练集这里通常是 one-hot label
        yy = y.cuda(non_blocking=True)
        y_cls = yy.argmax(dim=1)

        with autocast(dtype=torch.bfloat16, device_type='cuda'):
            if use_aux_loss:
                p, aux = model(
                    xyz,
                    return_aux=True,
                )

                # 保持你原 ScanObjectNN 的写法：
                # yy 是 one-hot / soft label
                main_loss = F.cross_entropy(
                    p,
                    yy,
                )

                raw_div_loss = aux["div_loss"]

                div_term = lambda_div * raw_div_loss

                max_div_term = div_max_ratio * main_loss.detach()
                div_term = torch.minimum(
                    div_term,
                    max_div_term,
                )

                loss = main_loss + div_term

                div_ratio = div_term.detach() / (
                    main_loss.detach() + 1e-8
                )

            else:
                p = model(xyz)

                main_loss = F.cross_entropy(
                    p,
                    yy,
                )

                raw_div_loss = main_loss.new_tensor(0.0)
                div_term = main_loss.new_tensor(0.0)
                div_ratio = main_loss.new_tensor(0.0)

                loss = main_loss

        metric.update(
            p.detach(),
            y_cls,
        )

        ttls.update(loss.item())
        mainls.update(main_loss.item())
        divls.update(raw_div_loss.detach().item())
        divtermls.update(div_term.detach().item())
        divratiols.update(div_ratio.detach().item())

        optimizer.zero_grad(set_to_none=True)

        # bfloat16 autocast 下通常不需要 GradScaler
        loss.backward()
        optimizer.step()

    print(f"epoch {i}:")
    print(
        f"loss: {round(ttls.avg, 4)} || "
        f"main_loss: {round(mainls.avg, 4)} || "
        f"raw_div_loss: {round(divls.avg, 6)} || "
        f"div_term: {round(divtermls.avg, 6)} || "
        f"div_ratio: {round(divratiols.avg, 6)} || "
        f"lambda_div: {lambda_div:.2e}"
    )

    metric.print("train:", iou=False)


    # =====================================================
    # 9. Validation
    # =====================================================

    model.eval()
    metric.reset()

    with torch.no_grad():
        for xyz, y in testdlr:
            xyz = xyz.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)

            with autocast(dtype=torch.bfloat16, device_type='cuda'):
                p = model(xyz)

            metric.update(
                p,
                y,
            )

    metric.print("val:  ", iou=False)
    print(f"duration: {time() - now}")

    cur = metric.acc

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
        start_epoch=i + 1,
    )