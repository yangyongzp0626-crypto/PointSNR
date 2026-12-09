import os
from types import SimpleNamespace
from torch import nn
import torch
from pathlib import Path

# ScanObjectNN dataset path
# the folder should contain main_split/
DATA_ROOT = Path(
    os.environ.get("POINTSNR_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")
).expanduser()
data_path = DATA_ROOT / "h5_files"

epoch = 500  # 250
warmup = 20
batch_size = 32
learning_rate = 3e-3
label_smoothing = 0.2

my_args = SimpleNamespace()
my_args.heads = [2, 4, 8]
my_args.depths = [4, 4, 4]
my_args.ns = [1024, 256, 64]
my_args.ks = [24, 24, 24]
my_args.dims = [96, 192, 384]
my_args.nbr_dims = [48, 48]
my_args.bottleneck = 2048
my_args.num_classes = 15
drop_path = 0.1
drop_rates = torch.linspace(0., drop_path, sum(my_args.depths)).split(my_args.depths)
my_args.drop_paths = [dpr.tolist() for dpr in drop_rates]
my_args.bn_momentum = 0.1
my_args.act = nn.GELU
my_args.mlp_ratio = 2
my_args.cor_std = [2.2, 4.4, 8.8]

