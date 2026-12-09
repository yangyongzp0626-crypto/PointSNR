import torch
from ScanObjectNN import ScanObjectNN
from torch.utils.data import DataLoader
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).absolute().parent.parent))
import utils.util as util
from at import PointAT
from config import at_args, batch_size


torch.set_float32_matmul_precision("high")

testdlr = DataLoader(ScanObjectNN(partition="test"), batch_size=batch_size,
                      pin_memory=True, num_workers=6)

model = PointAT(at_args).cuda()
util.load_state("/home/yy/PointAT/ScanObjectNN/output/model/00.2/best.pt", model=model)

metric = util.Metric(at_args.num_classes)
model.eval()
metric.reset()
with torch.no_grad():
    for xyz, y in testdlr:
        xyz = xyz.cuda(non_blocking=True)
        y = y.cuda(non_blocking=True)
        p = model(xyz)
        metric.update(p, y)

metric.print("val:  ", iou=False)
