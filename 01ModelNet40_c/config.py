from types import SimpleNamespace
from torch import nn
import torch
from pathlib import Path

# -----------------------------------------------------------------------------
# ModelNet40-C evaluation configuration
# -----------------------------------------------------------------------------
# Official ModelNet40-C folder should contain files like:
#   label.npy
#   data_uniform_1.npy ... data_uniform_5.npy
#   data_gaussian_1.npy ...
#   ...
# Change this path to your local ModelNet40-C directory when needed.
modelnet40c_path = Path("/home/yy/data/modelnet_c")

# The clean ModelNet40 loader used by the original project returns pc * 40.
# Keep the same input scale for ModelNet40-C so the pretrained checkpoint sees
# the same coordinate scale. Set to 1.0 only if your downloaded C data has
# already been multiplied by 40 beforehand.
input_scale = 40.0

# ModelNet40-C is a test-only corruption benchmark.
batch_size = 32
num_workers = 4
num_points = 1024

# Official 15 corruption types used by ModelNet40-C.
corruptions = [
    'uniform',
    'gaussian',
    'background',
    'impulse',
    'upsampling',
    'distortion_rbf',
    'distortion_rbf_inv',
    'density',
    'density_inc',
    'shear',
    'rotation',
    'cutout',
    'distortion',
    'occlusion',
    'lidar',
]
severities = [1, 2, 3, 4, 5]

# -----------------------------------------------------------------------------
# Network configuration
# IMPORTANT: kept identical to the original ModelNet40 config so that a
# checkpoint trained on clean ModelNet40 can be loaded without architecture
# mismatch.
# -----------------------------------------------------------------------------
gaa_args = SimpleNamespace()
gaa_args.heads = [2, 4, 8]
gaa_args.depths = [4, 4, 4]
gaa_args.ns = [1024, 256, 64]
gaa_args.ks = [20, 20, 20]
gaa_args.dims = [96, 192, 384]
gaa_args.nbr_dims = [48, 48]
gaa_args.bottleneck = 2048
gaa_args.num_classes = 40

drop_path = 0.15
drop_rates = torch.linspace(0., drop_path, sum(gaa_args.depths)).split(gaa_args.depths)
gaa_args.drop_paths = [dpr.tolist() for dpr in drop_rates]
gaa_args.bn_momentum = 0.1
gaa_args.act = nn.GELU
gaa_args.mlp_ratio = 2
gaa_args.cor_std = [2.8, 5.3, 10]
