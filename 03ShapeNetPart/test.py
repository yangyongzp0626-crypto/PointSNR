import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description="Evaluate a PointSNR checkpoint.")
parser.add_argument(
    "--ckpt",
    type=Path,
    default=Path(__file__).resolve().parent / "output/model/mymodel/best.pt",
    help="Path to the trained checkpoint.",
)
args = parser.parse_args()
if not args.ckpt.is_file():
    parser.error(f"checkpoint file not found: {args.ckpt}")

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from shapenetpart import PartTest
from torch.utils.data import DataLoader
import sys

sys.path.append(str(Path(__file__).absolute().parent.parent))
import utils.util as util
from mymodel import MyModel
from config import my_args, batch_size
import numpy as np
from putil import cls2parts, part_seg_refinement, get_ins_mious

torch.set_float32_matmul_precision("high")

testdlr = DataLoader(PartTest(), batch_size=batch_size,
                     pin_memory=True, num_workers=6)

model = MyModel(my_args).cuda()
util.load_state(args.ckpt, model=model)
model.eval()

cls_mious = torch.zeros(16, dtype=torch.float32).cuda(non_blocking=True)
cls_nums = torch.zeros(16, dtype=torch.int32).cuda(non_blocking=True)
ins_miou_list = []

with torch.no_grad():

    for xyz, norm, shape, y in testdlr:
        B, N, _ = xyz.shape
        xyz = xyz.cuda(non_blocking=True)
        shape = shape.cuda(non_blocking=True)
        norm = norm.cuda(non_blocking=True)
        y = y.cuda(non_blocking=True)
        logits = 0
        nums = 10  # 投票的次数
        for i in range(nums):
            ixyz = xyz
            inorm = norm
            if nums > 1:
                scale = torch.rand((3,), device=xyz.device) * 0.4 + 0.8
                ixyz = ixyz * scale
                inorm = inorm * (scale[[1, 2, 0]] * scale[[2, 0, 1]])
                inorm = F.normalize(inorm, p=2, dim=-1, eps=1e-8)

            new_p, idx = model(ixyz, inorm, shape)
            new_p = new_p.view(B, N, 50)  # (32 2048 50)

            # 因为每次都重新排序了，所以需要再排回来
            feat_dim = new_p.size(2)  # = 50
            idx_exp = idx[0].unsqueeze(-1).expand(-1, -1, feat_dim)  # (32, 2048, 50)
            A_rec = torch.zeros_like(new_p)  # 新 tensor，用于恢复
            A_rec.scatter_(1, idx_exp, new_p)

            logits = logits + A_rec.view(B * N, -1)

        p = logits.max(dim=1)[1].view(B, N)

        part_seg_refinement(p, xyz, shape, cls2parts, 10)
        batch_ins_mious = get_ins_mious(p, y, shape, cls2parts)
        ins_miou_list += batch_ins_mious
        for shape_idx in range(B):  # sample_idx
            cur_gt_label = int(shape[shape_idx].cpu().numpy())
            cls_mious[cur_gt_label] += batch_ins_mious[shape_idx]
            cls_nums[cur_gt_label] += 1

    ins_mious_sum, count = torch.sum(torch.stack(ins_miou_list)), torch.tensor(len(ins_miou_list)).cuda()
    for cat_idx in range(16):

        if cls_nums[cat_idx] > 0:
            cls_mious[cat_idx] = cls_mious[cat_idx] / cls_nums[cat_idx]

    ins_miou = ins_mious_sum / count
    cls_miou = torch.mean(cls_mious)
    with np.printoptions(precision=2, suppress=True):
        print(f'Instance mIoU {ins_miou:.2f}, '
              f'Class mIoU {cls_miou:.2f}, '
              f'\n Class mIoUs {cls_mious}')