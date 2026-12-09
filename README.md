# PointSNR

PointSNR is a PyTorch implementation for 3D point cloud classification and segmentation. This repository contains experiment code for ModelNet40, ModelNet-C, ScanObjectNN, ShapeNetPart, and S3DIS, along with saved checkpoints and logs.

## Setup

Use a Linux machine with an NVIDIA GPU, a CUDA toolkit with `nvcc`, and a C++ compiler supported by the toolkit. The S3DIS extension uses AVX2, and ScanObjectNN training uses BF16. Install a CUDA-enabled PyTorch build that provides `torch.amp.GradScaler` and matches your local CUDA toolkit. [PyTorch installation instructions](https://pytorch.org/get-started/locally/)

From the repository root, install the Python dependencies and build the PointNet++ operators.

```bash
python -m pip install numpy h5py ninja setuptools wheel
python -m pip install --no-build-isolation --no-deps ./utils/pointnet2_ops_lib
```

Set `CUDA_HOME` to your CUDA toolkit directory if the build cannot find it. The extension in `utils/cutils` compiles when imported, using the sources in `utils/cutils/srcs`.

## Datasets

Set the path in the corresponding configuration file to the dataset on your machine.

| Dataset | Task | Path to configure | Expected files |
| --- | --- | --- | --- |
| ModelNet40 | Object classification | [`01ModelNet40/config.py`](01ModelNet40/config.py) · `data_path` | `ply_data_train*.h5` and `ply_data_test*.h5` |
| ModelNet-C | Classification robustness | [`01ModelNet40_c/test.py`](01ModelNet40_c/test.py) · `DATA_DIR` | `clean.h5` and the corruption HDF5 files |
| ScanObjectNN | Object classification | [`02ScanObjectNN/config.py`](02ScanObjectNN/config.py) · `data_path` | The PB_T50_RS HDF5 files under `main_split/` |
| ShapeNetPart | Part segmentation | [`03ShapeNetPart/config.py`](03ShapeNetPart/config.py) · `data_path`, `presample_path` | Per-shape point and normal files, `synsetoffset2category.txt`, and `train_test_split/` |
| S3DIS | Indoor semantic segmentation | [`S3DIS/config.py`](S3DIS/config.py) · `raw_data_path`, `processed_data_path` | Aligned annotations for Areas 1–6 |

See the dataset preparation notes for [ModelNet40](01ModelNet40/readme.md) and [S3DIS](S3DIS/readme.md). Download the remaining datasets from [PointCloud-C](https://pointcloud-c.github.io/download.html), [ScanObjectNN](https://github.com/hkust-vgd/scanobjectnn), and the [ShapeNetPart archive with normals](https://shapenet.cs.stanford.edu/media/shapenetcore_partanno_segmentation_benchmark_v0_normal.zip).

Generate the ShapeNetPart test samples and S3DIS room tensors before training those tasks. ShapeNetPart test sampling uses CUDA.

```bash
(cd 03ShapeNetPart && python shapenetpart.py)
(cd S3DIS && python prepare_s3dis.py)
```

## Training

Run each command from the repository root. Training logs go to `output/log/<run_id>/`, and checkpoints go to `output/model/<run_id>/`, under the corresponding task directory. S3DIS uses Area 5 for evaluation.

```bash
(cd 01ModelNet40 && python mytrain_amp.py --model mymodel_3 --config config --cur_id pointsnr)
(cd 02ScanObjectNN && python mytrain_amp.py --model mymodel --config config --cur_id pointsnr)
(cd 03ShapeNetPart && python mytrain_amp.py --model mymodel --config config --cur_id pointsnr)
(cd S3DIS && python mytrain_amp.py --model mymodel --config config --cur_id pointsnr)
```

## Evaluation

For ModelNet40, ShapeNetPart, and S3DIS, set the checkpoint path in the task's `test.py`, then run `python test.py` from that task directory. Bundled checkpoints are under `output/model/mymodel/`. The ScanObjectNN training script evaluates on the test split at each epoch. Its standalone `test.py` references an older model and configuration.

For ModelNet-C, set `DATA_DIR` and `OUT_DIR` in `01ModelNet40_c/test.py`, then run this command from the repository root. Use a checkpoint trained on clean ModelNet40.

```bash
python 01ModelNet40_c/test.py \
  --model-path 01ModelNet40/mymodel_3.py \
  --config-path 01ModelNet40/config.py \
  --ckpt 01ModelNet40/output/model/mymodel/best.pt \
  --name pointsnr
```

The evaluator writes a CSV and text report with clean and corruption accuracy, mean class accuracy, mCE, and RmCE.
