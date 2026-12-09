import os
from types import SimpleNamespace
from pathlib import Path
from torch import nn
import torch

# ShapeNetPart dataset path
DATA_ROOT = Path(
    os.environ.get("POINTSNR_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")
).expanduser()
data_path = DATA_ROOT / "shapenetcore_partanno_segmentation_benchmark_v0_normal"

presample_path = data_path.parent / "shapenet_part_presample.pt"

epoch = 250
warmup = 20
batch_size = 32
learning_rate = 2e-3
label_smoothing = 0.2

my_args = SimpleNamespace()

my_args.heads = [2, 3, 5, 8]
my_args.dims = [96, 192, 320, 512]
my_args.depths = [4, 4, 4, 4]
my_args.ns = [2048, 512, 192, 64]
my_args.ks = [20, 20, 20, 20]
my_args.nbr_dims = [48, 48]
my_args.head_dim = 320
my_args.num_classes = 50
my_args.shape_classes = 16
drop_path = 0.15
drop_rates = torch.linspace(0., drop_path, sum(my_args.depths)).split(my_args.depths)
my_args.drop_paths = [dpr.tolist() for dpr in drop_rates]
my_args.head_drops = torch.linspace(0., 0.15, len(my_args.depths)).tolist()
my_args.bn_momentum = 0.1
my_args.act = nn.GELU
my_args.mlp_ratio = 2
my_args.cor_std = [0.75, 1.5, 2.5, 4.7]
