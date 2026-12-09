import os
import h5py
import torch
from torch.utils.data import Dataset
from pathlib import Path


DATA_ROOT = Path(
    os.environ.get("POINTSNR_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")
).expanduser()
DEFAULT_DATA_DIR = DATA_ROOT / "modelnet_c"


class ModelNet40C(Dataset):
    """
    Official ModelNet-C / PointCloud-C HDF5 loader.

    Expected directory:
        modelnet_c/
            clean.h5
            scale_0.h5 ... scale_4.h5
            jitter_0.h5 ... jitter_4.h5
            rotate_0.h5 ... rotate_4.h5
            dropout_global_0.h5 ... dropout_global_4.h5
            dropout_local_0.h5 ... dropout_local_4.h5
            add_global_0.h5 ... add_global_4.h5
            add_local_0.h5 ... add_local_4.h5

    Each HDF5 file is expected to contain:
        data  : [num_samples, num_points, 3]
        label : [num_samples, 1] or [num_samples]

    Important:
        The original clean ModelNet40 loader in this project returns pc * 40.
        We keep exactly the same final scaling here.
    """

    def __init__(
        self,
        split="clean",
        data_root=DEFAULT_DATA_DIR,
        input_scale=40.0,
    ):
        super().__init__()

        self.split = str(split)
        self.data_root = Path(data_root)
        self.input_scale = float(input_scale)

        h5_path = self.data_root / f"{self.split}.h5"

        if not h5_path.is_file():
            raise FileNotFoundError(
                f"ModelNet-C file not found:\n{h5_path}"
            )

        with h5py.File(h5_path, "r") as f:
            if "data" not in f or "label" not in f:
                raise KeyError(
                    f"{h5_path} must contain HDF5 keys 'data' and 'label'. "
                    f"Found keys: {list(f.keys())}"
                )

            self.data = torch.from_numpy(
                f["data"][:]
            ).float()

            self.label = torch.from_numpy(
                f["label"][:]
            ).long().view(-1)

        if self.data.ndim != 3 or self.data.shape[-1] < 3:
            raise RuntimeError(
                f"Expected data shape [num_samples, num_points, >=3], "
                f"but got {tuple(self.data.shape)} in {h5_path}"
            )

        if self.data.shape[0] != self.label.shape[0]:
            raise RuntimeError(
                f"Sample count mismatch in {h5_path}: "
                f"data={self.data.shape[0]}, label={self.label.shape[0]}"
            )

    def __getitem__(self, idx):
        # xyz only
        pc = self.data[idx, :, :3]
        label = self.label[idx]

        # Keep preprocessing consistent with the original ModelNet40.py:
        #     return pc * 40, label
        pc = pc * self.input_scale

        return pc, label

    def __len__(self):
        return self.data.shape[0]


if __name__ == "__main__":
    dataset = ModelNet40C(
        split="clean",
        data_root=DEFAULT_DATA_DIR,
        input_scale=40.0,
    )

    pc, label = dataset[0]

    print("split:", dataset.split)
    print("dataset size:", len(dataset))
    print("point cloud shape:", tuple(pc.shape))
    print("label:", int(label))
    print("coordinate range after scaling:",
          float(pc.min()), float(pc.max()))