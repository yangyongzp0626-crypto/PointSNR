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
from torch import nn
import torch.nn.functional as F
from s3dis import S3DIS, s3dis_test_collate_fn
from torch.utils.data import DataLoader
import sys
sys.path.append(str(Path(__file__).absolute().parent.parent))
import utils.util as util
from mymodel import MyModel
from config import s3dis_args, my_args
from torch.amp import autocast

torch.set_float32_matmul_precision("high")

loop = 12

testdlr = DataLoader(S3DIS(s3dis_args, partition="5", loop=loop, train=False, test=True), batch_size=1,
                      collate_fn=s3dis_test_collate_fn, pin_memory=True, num_workers=8)

model = MyModel(my_args).cuda()

util.load_state(args.ckpt, model=model)

model.eval()

metric = util.Metric(13)
cum = 0
cnt = 0

with torch.no_grad():
    for xyz, feature, indices, nn, y in testdlr:
            xyz = xyz.cuda(non_blocking=True)
            feature = feature.cuda(non_blocking=True)
            indices = [ii.cuda(non_blocking=True).long() for ii in indices[::-1]]
            nn = nn.cuda(non_blocking=True).long()
            with autocast('cuda'):
                p = model(xyz, feature, indices)
            cum = cum + p[nn]
            cnt += 1
            if cnt % loop == 0:
                y = y.cuda(non_blocking=True)
                metric.update(cum, y)
                cnt = cum = 0

metric.print("test: ")
