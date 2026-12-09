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
from torch.amp import autocast
from ModelNet40 import ModelNet40
from torch.utils.data import DataLoader
import sys
sys.path.append(str(Path(__file__).absolute().parent.parent))
import utils.util as util
from mymodel_3 import MyModel
from config import my_args, batch_size

torch.set_float32_matmul_precision("high")

testdlr = DataLoader(ModelNet40(partition="test"), batch_size=batch_size,
                      pin_memory=True, num_workers=6)

model = MyModel(my_args).cuda()
util.load_state(args.ckpt, model=model)
metric = util.Metric(my_args.num_classes)

model.eval()
metric.reset()
with torch.no_grad():
    for xyz, y in testdlr:
        xyz = xyz.cuda(non_blocking=True)
        y = y.cuda(non_blocking=True)
        with autocast('cuda'):
            p = model(xyz)
        metric.update(p, y)

metric.print("val:  ", iou=False)