import os
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
from torch import nn
import torch

# S3DIS dataset path
DATA_ROOT = Path(
    os.environ.get("POINTSNR_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")
).expanduser()
raw_data_path = DATA_ROOT / "Stanford3dDataset_v1.2_Aligned_Version"

processed_data_path = raw_data_path.parent / "s3dis"
# if you want to set the processed dataset path, uncomment here
# processed_data_path = Path("")

epoch = 100
warmup = 10
batch_size = 8
learning_rate = 6e-3
label_smoothing = 0.2

s3dis_args = SimpleNamespace()
s3dis_args.k = [24, 24, 24, 24]
s3dis_args.grid_size = [0.04, 0.08, 0.16, 0.32]

s3dis_args.max_pts = 30000

s3dis_warmup_args = deepcopy(s3dis_args)
s3dis_warmup_args.grid_size = [0.04, 3.5, 3.5, 3.5]

my_args = SimpleNamespace()

my_args.heads = [1, 2, 4, 8]

my_args.ks = s3dis_args.k
my_args.depths = [4, 4, 8, 4]
my_args.dims = [64, 128, 256, 512]
my_args.nbr_dims = [32, 32]
my_args.head_dim = 256
my_args.num_classes = 13
drop_path = 0.1
drop_rates = torch.linspace(0., drop_path, sum(my_args.depths)).split(my_args.depths)
my_args.drop_paths = [dpr.tolist() for dpr in drop_rates]
my_args.head_drops = torch.linspace(0., 0.15, len(my_args.depths)).tolist()
my_args.bn_momentum = 0.02
my_args.act = nn.GELU
my_args.mlp_ratio = 2
# gradient checkpoint
my_args.use_cp = False
my_args.disable_level0_geometry = True
my_args.geom_dim = 16  # 可选，建议先用 16
my_args.cor_std = [1.6, 3.2, 6.4, 12.8]
