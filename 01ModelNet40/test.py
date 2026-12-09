import torch
from torch.amp import autocast
from ModelNet40 import ModelNet40
from torch.utils.data import DataLoader
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).absolute().parent.parent))
import utils.util as util
from mymodel_3 import MyModel
from config import my_args, batch_size

torch.set_float32_matmul_precision("high")

testdlr = DataLoader(ModelNet40(partition="test"), batch_size=batch_size,
                      pin_memory=True, num_workers=6)

model = MyModel(my_args).cuda()
util.load_state("/home/yy/01PointAT/01ModelNet40/output/model/mymodel_3_3/best.pt", model=model)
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