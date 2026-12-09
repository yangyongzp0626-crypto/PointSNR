# PointSNR

This code accompanies the PointSNR submission. It contains the models, dataset loaders, training and evaluation entry points, and ModelNet40 analysis scripts.

## Environment

Use Linux on x86-64 with an AVX2-capable CPU, an NVIDIA GPU with BF16 support, a C++ compiler, and a CUDA toolkit with `nvcc`. The toolkit should match the CUDA version of the PyTorch build.

For example, with Python 3.10 and the CUDA 12.4 toolkit:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps ./utils/pointnet2_ops_lib
```

If autodetection fails, set `CUDA_HOME` to the toolkit directory and put its `bin` directory on `PATH` before building. Set `TORCH_CUDA_ARCH_LIST` to your GPU's compute capability if building without GPU visibility. The C++/CUDA extension under `utils/cutils` builds when imported, which first occurs in the S3DIS pipeline and some ModelNet40 baselines. Run the code from an extracted, writable directory.

## Data

By default the code reads datasets from `data/` under the extracted project. Set `POINTSNR_DATA_ROOT` to an absolute path to use a different directory. Obtain the datasets from their providers and arrange the files as follows.

| Dataset | Path relative to the data root | Expected input |
| --- | --- | --- |
| [ModelNet40](https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip) | `modelnet40_ply_hdf5_2048/` | `ply_data_train*.h5` and `ply_data_test*.h5` |
| [ModelNet-C](https://pointcloud-c.github.io/download.html) | `modelnet_c/` | `clean.h5` and the seven corruptions at levels 0 through 4 |
| [ScanObjectNN](https://github.com/hkust-vgd/scanobjectnn) | `h5_files/main_split/` | `training_objectdataset_augmentedrot_scale75.h5` and `test_objectdataset_augmentedrot_scale75.h5` (PB_T50_RS) |
| [ShapeNetPart](https://cs.stanford.edu/~ericyi/project_page/part_annotation/index.html) | `shapenetcore_partanno_segmentation_benchmark_v0_normal/` | Per-shape text files with normals, `synsetoffset2category.txt`, and `train_test_split/` |
| [S3DIS](http://buildingparser.stanford.edu/dataset.html) | `Stanford3dDataset_v1.2_Aligned_Version/` | `Area_1/` through `Area_6/` with per-room annotation files |

The ShapeNetPart loader uses the point-normal dataset distributed for PointNet++. [Dataset archive](https://shapenet.cs.stanford.edu/media/shapenetcore_partanno_segmentation_benchmark_v0_normal.zip)

From the project root, create the ShapeNetPart test samples and the S3DIS per-room tensors before training those tasks:

```bash
(cd 03ShapeNetPart && python shapenetpart.py)
(cd S3DIS && python prepare_s3dis.py)
```

These commands write `shapenet_part_presample.pt` and `s3dis/*.pt` under the data root, respectively. ShapeNetPart presampling uses CUDA.

## Train and evaluate

Run these commands from the extracted project root. Each training script writes logs and checkpoints under its task directory. Change supported hyperparameters in the task's `config.py`.

```bash
(cd 01ModelNet40 && python mytrain_amp.py)
(cd 02ScanObjectNN && python mytrain_amp.py)
(cd 03ShapeNetPart && python mytrain_amp.py)
(cd S3DIS && python mytrain_amp.py)
```

The default evaluation checkpoint is `output/model/mymodel/best.pt` in each task directory. Pass `--ckpt` to evaluate a specific checkpoint. ShapeNetPart evaluation reports instance and class mIoU using ten votes. S3DIS trains on Areas 1–4 and 6 and evaluates on Area 5.

```bash
python 01ModelNet40/test.py
python 02ScanObjectNN/test.py
python 03ShapeNetPart/test.py
python S3DIS/test.py
python 01ModelNet40_c/test.py --name pointsnr
```

ModelNet-C evaluates a clean ModelNet40 checkpoint on the clean split and all 35 corruption splits. The evaluator writes a CSV and a text report under `01ModelNet40_c/output/`, including OA, mAcc, mCE and RmCE. Use `--data-dir`, `--out-dir`, or `--ckpt` to override paths.

## ModelNet40 analysis

Use `--model` to select a routing variant and `--config` to select a head configuration. The main model uses top-k 8 with 2, 4, and 8 heads across its stages. Run IDs determine checkpoint directories.

```bash
# Top-k ablation, run 1
(cd 01ModelNet40 && python mytrain_amp.py --model mymodel_3_ab_topk_4 --cur_id mymodel_3_ab_topk_4_1)
python 01ModelNet40_c/test.py \
  --model-path 01ModelNet40/mymodel_3_ab_topk_4.py \
  --ckpt 01ModelNet40/output/model/mymodel_3_ab_topk_4_1/best.pt \
  --name mymodel_3_ab_topk_4_1

# Routing diagnostics for run 1
(cd 01ModelNet40 && python mytrain_amp.py --cur_id mymodel_3_1)
(cd 01ModelNet40 && python mytrain_amp_wo_aux.py --cur_id mymodel_3_ab_wo_aux_1)
python 01ModelNet40_c/routing_diagnostics.py --seeds 1

# Parameter counts, covered FLOPs and single-sample latency
python 01ModelNet40_c/measure_modelnet40.py
```

The routing diagnostic accepts multiple run indices via `--seeds` and reads both variants' checkpoints for each index. For the two attention baselines, use `01ModelNet40/train_amp.py` with `--model mymodel_ab_ptv1_style` or `--model mymodel_ab_ptv2_style`. The efficiency script profiles those two architectures and PointSNR at random initialization. Its optional `--vanilla-model` argument accepts an external vanilla baseline exposing `MyModel`. FLOP totals cover operators recognized by PyTorch's FLOP counter.

To evaluate the saved ModelNet-C ablation runs in sequence on a selected GPU, run `CUDA_VISIBLE_DEVICES=0 bash 01ModelNet40_c/run_batch.sh`. The batch script expects three checkpoints per listed variant. See `run_batch.sh` for the run IDs.

## Third-party code

The training and data-processing scaffold is based on DeLA. See [DeLA's MIT notice](licenses/DeLA-MIT.txt) and the [upstream project](https://github.com/Matrix-ASC/DeLA).

`utils/cutils` retains the nanoflann notice in `srcs/nanoflann.hpp`. `utils/timm` includes its [Apache 2.0 license](utils/timm/LICENSE). `utils/pointnet2_ops_lib` is adapted from [Pointnet2_PyTorch](https://github.com/erikwijmans/Pointnet2_PyTorch), released under [The Unlicense](https://raw.githubusercontent.com/erikwijmans/Pointnet2_PyTorch/master/UNLICENSE).

See the bundled notices for [PointNeXt](licenses/PointNeXt.txt) and [Pointnet_Pointnet2_pytorch](licenses/Pointnet_Pointnet2_pytorch.txt), and the attribution in `S3DIS/prepare_s3dis.py` for S3DIS preprocessing.
