import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ModelNet40C import ModelNet40C


# =============================================================================
# USER CONFIG
# =============================================================================

MODEL_NAME = "mymodel_3"
CONFIG_NAME = "config"

MODEL_PATH = "/home/yy/04PointSNR/01ModelNet40/mymodel_3.py"
CONFIG_PATH = "/home/yy/04PointSNR/01ModelNet40/config.py"

MODEL_CLASS_NAME = "MyModel"
CONFIG_OBJECT_NAME = "my_args"

# Command-line overrides:
#   --model-path P    model definition file (default: mymodel_3.py)
#   --config-path P   config file (default: config.py)
#   --ckpt P          explicit checkpoint .pt path
#   --exp N           checkpoint output/model/mymodel_3_N/best.pt
#   --name S          write OUT_DIR/S.csv and OUT_DIR/S.txt
# Defaults keep the original third-experiment / mymodel_3 behaviour.
DEFAULT_CKPT = (
    "/home/yy/04PointSNR/01ModelNet40/output/model/"
    "mymodel_3_3/best.pt"
)

_parser = argparse.ArgumentParser(
    description="Evaluate mymodel_3 checkpoints on ModelNet-C."
)
_parser.add_argument(
    "--model-path",
    default=MODEL_PATH,
    help="Path to the model definition file.",
)
_parser.add_argument(
    "--config-path",
    default=CONFIG_PATH,
    help="Path to the config file.",
)
_parser.add_argument(
    "--ckpt",
    default="",
    help="Explicit checkpoint .pt path. Takes precedence over --exp.",
)
_parser.add_argument(
    "--exp",
    type=int,
    default=None,
    help="Checkpoint index: output/model/mymodel_3_<exp>/best.pt.",
)
_parser.add_argument(
    "--name",
    default="mymodel_3",
    help="Output file base name, without extension (default: mymodel_3).",
)
ARGS = _parser.parse_args()

MODEL_PATH = ARGS.model_path
CONFIG_PATH = ARGS.config_path
MODEL_NAME = Path(MODEL_PATH).stem
CONFIG_NAME = Path(CONFIG_PATH).stem

if ARGS.ckpt:
    CKPT_PATH = ARGS.ckpt
elif ARGS.exp is not None:
    CKPT_PATH = (
        "/home/yy/04PointSNR/01ModelNet40/output/model/"
        f"mymodel_3_{ARGS.exp}/best.pt"
    )
else:
    CKPT_PATH = DEFAULT_CKPT

DATA_DIR = "/home/yy/data/modelnet_c"

OUT_DIR = "/home/yy/04PointSNR/01ModelNet40_c/output"

OUTPUT_CSV_NAME = f"{ARGS.name}.csv"
OUTPUT_TXT_NAME = f"{ARGS.name}.txt"

BATCH_SIZE = 32
NUM_WORKERS = 4
NUM_CLASSES = 40

# Must match the original clean ModelNet40.py in this project.
INPUT_SCALE = 40.0

USE_AMP = False


# Official ModelNet-C corruptions.
CORRUPTIONS = [
    "scale",
    "jitter",
    "rotate",
    "dropout_global",
    "dropout_local",
    "add_global",
    "add_local",
]

# Official file suffixes are 0,1,2,3,4.
LEVELS = [0, 1, 2, 3, 4]


# DGCNN reference OA values used by the official ModelNet-C evaluator
# for CE / RCE normalization.
DGCNN_OA = {
    "clean": 0.926,
    "scale": 0.906,
    "jitter": 0.684,
    "rotate": 0.785,
    "dropout_global": 0.752,
    "dropout_local": 0.793,
    "add_global": 0.705,
    "add_local": 0.725,
}


# =============================================================================
# Dynamic import
# =============================================================================

def load_module_from_path(module_name, file_path):
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Python file not found:\n{file_path}"
        )

    parent = str(file_path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)

    spec = importlib.util.spec_from_file_location(
        module_name,
        str(file_path)
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Cannot create import spec for:\n{file_path}"
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


def build_model():
    # Load config first and register it as "config".
    config_module = load_module_from_path(
        CONFIG_NAME,
        CONFIG_PATH
    )

    model_module = load_module_from_path(
        MODEL_NAME,
        MODEL_PATH
    )

    if not hasattr(model_module, MODEL_CLASS_NAME):
        raise AttributeError(
            f"Model file '{MODEL_PATH}' has no class "
            f"'{MODEL_CLASS_NAME}'."
        )

    if not hasattr(config_module, CONFIG_OBJECT_NAME):
        raise AttributeError(
            f"Config file '{CONFIG_PATH}' has no object "
            f"'{CONFIG_OBJECT_NAME}'."
        )

    model_class = getattr(model_module, MODEL_CLASS_NAME)
    model_cfg = getattr(config_module, CONFIG_OBJECT_NAME)

    return model_class(model_cfg)


# =============================================================================
# Checkpoint loading
# =============================================================================

def extract_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        return checkpoint

    for key in (
        "state_dict",
        "model_state_dict",
        "model",
        "net",
    ):
        value = checkpoint.get(key, None)
        if isinstance(value, dict):
            return value

    if checkpoint and all(
        torch.is_tensor(v)
        for v in checkpoint.values()
    ):
        return checkpoint

    raise RuntimeError(
        "Cannot find model state_dict in checkpoint."
    )


def clean_state_dict(state_dict):
    cleaned = {}

    for key, value in state_dict.items():
        new_key = key

        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "_orig_mod."):
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
                    changed = True

        cleaned[new_key] = value

    return cleaned


def load_checkpoint(model, ckpt_path):
    ckpt_path = Path(ckpt_path)

    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{ckpt_path}"
        )

    try:
        checkpoint = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            ckpt_path,
            map_location="cpu",
        )

    state_dict = clean_state_dict(
        extract_state_dict(checkpoint)
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )


# =============================================================================
# Logger
# =============================================================================

class TeeLogger:
    def __init__(self, txt_path):
        self.fp = Path(txt_path).open(
            "w",
            encoding="utf-8"
        )

    def log(self, text=""):
        text = str(text)
        print(text)
        self.fp.write(text + "\n")
        self.fp.flush()

    def close(self):
        self.fp.close()


# =============================================================================
# Evaluation
# =============================================================================

@torch.inference_mode()
def evaluate_one(model, loader, device):
    model.eval()

    correct = 0
    total = 0

    class_correct = torch.zeros(
        NUM_CLASSES,
        dtype=torch.long
    )
    class_total = torch.zeros(
        NUM_CLASSES,
        dtype=torch.long
    )

    amp_enabled = (
        USE_AMP
        and device.type == "cuda"
    )

    for points, labels in loader:
        points = points.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        ).view(-1)

        if amp_enabled:
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=True
            ):
                logits = model(points)
        else:
            logits = model(points)

        pred = logits.argmax(dim=1)

        correct += (
            pred == labels
        ).sum().item()

        total += labels.numel()

        labels_cpu = labels.detach().cpu()
        pred_cpu = pred.detach().cpu()

        class_total += torch.bincount(
            labels_cpu,
            minlength=NUM_CLASSES
        )

        correct_labels = labels_cpu[
            pred_cpu == labels_cpu
        ]

        class_correct += torch.bincount(
            correct_labels,
            minlength=NUM_CLASSES
        )

    oa = correct / max(total, 1)

    valid = class_total > 0

    if valid.any():
        macc = (
            class_correct[valid].float()
            / class_total[valid].float()
        ).mean().item()
    else:
        macc = 0.0

    return oa, macc


def build_loader(split):
    dataset = ModelNet40C(
        split=split,
        data_root=DATA_DIR,
        input_scale=INPUT_SCALE,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
        persistent_workers=(NUM_WORKERS > 0),
    )

    return dataset, loader


# =============================================================================
# Main
# =============================================================================

def main():
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = out_dir / OUTPUT_CSV_NAME
    txt_path = out_dir / OUTPUT_TXT_NAME

    logger = TeeLogger(txt_path)

    try:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is required by the current GAA/PointGP model."
            )

        device = torch.device("cuda")

        logger.log("=" * 96)
        logger.log("ModelNet-C / PointCloud-C Evaluation")
        logger.log("=" * 96)
        logger.log(f"MODEL_PATH         : {MODEL_PATH}")
        logger.log(f"CONFIG_PATH        : {CONFIG_PATH}")
        logger.log(f"MODEL_CLASS_NAME   : {MODEL_CLASS_NAME}")
        logger.log(f"CONFIG_OBJECT_NAME : {CONFIG_OBJECT_NAME}")
        logger.log(f"CKPT_PATH          : {CKPT_PATH}")
        logger.log(f"DATA_DIR           : {DATA_DIR}")
        logger.log(f"OUT_DIR            : {OUT_DIR}")
        logger.log(f"CSV                : {csv_path}")
        logger.log(f"TXT                : {txt_path}")
        logger.log(f"BATCH_SIZE         : {BATCH_SIZE}")
        logger.log(f"NUM_WORKERS        : {NUM_WORKERS}")
        logger.log(f"INPUT_SCALE        : {INPUT_SCALE}")
        logger.log(f"USE_AMP            : {USE_AMP}")
        logger.log("=" * 96)

        model = build_model().to(device)
        load_checkpoint(model, CKPT_PATH)

        logger.log("Checkpoint loaded successfully.")
        logger.log()

        rows = []

        # ---------------------------------------------------------------------
        # Clean
        # ---------------------------------------------------------------------

        clean_dataset, clean_loader = build_loader("clean")

        logger.log("-" * 96)
        logger.log(
            f"Split: clean | "
            f"samples={len(clean_dataset)} | "
            f"points/sample={clean_dataset.data.shape[1]}"
        )
        logger.log("-" * 96)

        clean_oa, clean_macc = evaluate_one(
            model,
            clean_loader,
            device
        )

        logger.log(
            f"clean                | "
            f"OA={clean_oa * 100:7.3f}% | "
            f"mAcc={clean_macc * 100:7.3f}%"
        )
        logger.log()

        rows.append({
            "corruption": "clean",
            "level": "clean",
            "split": "clean",
            "num_points": int(clean_dataset.data.shape[1]),
            "oa_percent": f"{clean_oa * 100:.4f}",
            "macc_percent": f"{clean_macc * 100:.4f}",
            "error_percent": f"{(1.0 - clean_oa) * 100:.4f}",
            "CE": "",
            "RCE": "",
        })

        # ---------------------------------------------------------------------
        # Corruptions
        # ---------------------------------------------------------------------

        ce_all = []
        rce_all = []
        corruption_mean_oa_all = []

        for corruption in CORRUPTIONS:
            level_oa = []
            level_macc = []

            logger.log("-" * 96)
            logger.log(f"Corruption: {corruption}")
            logger.log("-" * 96)

            for level in LEVELS:
                split = f"{corruption}_{level}"

                dataset, loader = build_loader(split)

                oa, macc = evaluate_one(
                    model,
                    loader,
                    device
                )

                level_oa.append(oa)
                level_macc.append(macc)

                logger.log(
                    f"{split:24s} | "
                    f"N={dataset.data.shape[1]:4d} | "
                    f"OA={oa * 100:7.3f}% | "
                    f"mAcc={macc * 100:7.3f}% | "
                    f"Error={(1.0 - oa) * 100:7.3f}%"
                )

                rows.append({
                    "corruption": corruption,
                    "level": level,
                    "split": split,
                    "num_points": int(dataset.data.shape[1]),
                    "oa_percent": f"{oa * 100:.4f}",
                    "macc_percent": f"{macc * 100:.4f}",
                    "error_percent": f"{(1.0 - oa) * 100:.4f}",
                    "CE": "",
                    "RCE": "",
                })

            mean_oa = sum(level_oa) / len(level_oa)
            mean_macc = sum(level_macc) / len(level_macc)

            ce = (
                (1.0 - mean_oa)
                / (1.0 - DGCNN_OA[corruption])
            )

            rce = (
                (clean_oa - mean_oa)
                / (DGCNN_OA["clean"] - DGCNN_OA[corruption])
            )

            ce_all.append(ce)
            rce_all.append(rce)
            corruption_mean_oa_all.append(mean_oa)

            logger.log(
                f"{corruption:24s} | "
                f"MEAN OA={mean_oa * 100:7.3f}% | "
                f"MEAN mAcc={mean_macc * 100:7.3f}% | "
                f"CE={ce:.4f} | "
                f"RCE={rce:.4f}"
            )
            logger.log()

            rows.append({
                "corruption": corruption,
                "level": "Overall",
                "split": f"{corruption}_Overall",
                "num_points": "",
                "oa_percent": f"{mean_oa * 100:.4f}",
                "macc_percent": f"{mean_macc * 100:.4f}",
                "error_percent": f"{(1.0 - mean_oa) * 100:.4f}",
                "CE": f"{ce:.6f}",
                "RCE": f"{rce:.6f}",
            })

        # ---------------------------------------------------------------------
        # Official aggregate metrics
        # ---------------------------------------------------------------------

        mce = sum(ce_all) / len(ce_all)
        rmce = sum(rce_all) / len(rce_all)
        moa = (
            sum(corruption_mean_oa_all)
            / len(corruption_mean_oa_all)
        )

        rows.append({
            "corruption": "ALL",
            "level": "Overall",
            "split": "ALL",
            "num_points": "",
            "oa_percent": f"{moa * 100:.4f}",
            "macc_percent": "",
            "error_percent": f"{(1.0 - moa) * 100:.4f}",
            "CE": f"{mce:.6f}",
            "RCE": f"{rmce:.6f}",
        })

        # ---------------------------------------------------------------------
        # Save CSV
        # ---------------------------------------------------------------------

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as fp:
            writer = csv.DictWriter(
                fp,
                fieldnames=[
                    "corruption",
                    "level",
                    "split",
                    "num_points",
                    "oa_percent",
                    "macc_percent",
                    "error_percent",
                    "CE",
                    "RCE",
                ]
            )
            writer.writeheader()
            writer.writerows(rows)

        # ---------------------------------------------------------------------
        # Final summary
        # ---------------------------------------------------------------------

        logger.log("=" * 96)
        logger.log("FINAL SUMMARY")
        logger.log("=" * 96)
        logger.log(f"Clean OA  : {clean_oa * 100:.3f}%")
        logger.log(f"Clean mAcc: {clean_macc * 100:.3f}%")
        logger.log(f"mOA       : {moa * 100:.3f}%")
        logger.log(f"mCE       : {mce:.4f}")
        logger.log(f"RmCE      : {rmce:.4f}")
        logger.log(f"CSV saved : {csv_path}")
        logger.log(f"TXT saved : {txt_path}")
        logger.log("=" * 96)

    finally:
        logger.close()


if __name__ == "__main__":
    main()