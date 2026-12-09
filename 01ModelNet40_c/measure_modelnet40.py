"""Measure ModelNet40 architecture cost: params, covered-operator FLOPs,
batch=1 forward latency. No training; inference only."""

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "01ModelNet40"
OUT_DIR = ROOT / "01ModelNet40_c" / "output"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_flops(model, xyz):
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as fc:
        with torch.inference_mode():
            model(xyz)
    return float(fc.get_total_flops()) / 1e9


def measure_latency(model, device, warmup=50, groups=5, iters=200):
    xyz = torch.rand(1, 1024, 3, device=device)
    model.eval().to(device)
    with torch.inference_mode():
        for _ in range(warmup):
            model(xyz)
        torch.cuda.synchronize()
        wall, evt = [], []
        for _ in range(groups):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                model(xyz)
            e1.record()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            wall.append((t1 - t0) * 1000.0 / iters)
            evt.append(e0.elapsed_time(e1) / iters)
    def ms(v):
        m = sum(v) / len(v)
        s = (sum((x - m) ** 2 for x in v) / max(len(v) - 1, 1)) ** 0.5
        return m, s
    wm, ws = ms(wall)
    em, es = ms(evt)
    return wm, ws, em, es


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--groups", type=int, default=5)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument(
        "--vanilla-model", type=Path, help="Optional vanilla baseline file exposing MyModel."
    )
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")

    cfg = load_module("config", MODEL_DIR / "config.py")
    model_paths = {
        "PointSNR": MODEL_DIR / "mymodel_3.py",
        "PTv1-style local attention": MODEL_DIR / "mymodel_ab_ptv1_style.py",
        "PTv2-style local attention": MODEL_DIR / "mymodel_ab_ptv2_style.py",
    }
    if args.vanilla_model:
        model_paths["Vanilla Max"] = args.vanilla_model

    xyz = torch.rand(1, 1024, 3, device=device)
    rows = []
    for name, path in model_paths.items():
        print(f"\n=== {name} ===", flush=True)
        module = load_module(path.stem, path)
        model = module.MyModel(cfg.my_args).to(device).eval()
        nparam = count_params(model)
        print(f"params: {nparam} ({nparam/1e6:.4f} M)", flush=True)
        flops = count_flops(model, xyz)
        print(f"covered FLOPs: {flops:.4f} G", flush=True)
        wm, ws, em, es = measure_latency(
            model, device, args.warmup, args.groups, args.iters
        )
        print(
            f"latency wall: {wm:.4f}±{ws:.4f} ms | event: {em:.4f}±{es:.4f} ms",
            flush=True,
        )
        rows.append({
            "method": name,
            "params_m": f"{nparam/1e6:.4f}",
            "covered_flops_g": f"{flops:.4f}",
            "latency_wall_ms": f"{wm:.4f}",
            "latency_wall_std_ms": f"{ws:.4f}",
            "latency_event_ms": f"{em:.4f}",
            "latency_event_std_ms": f"{es:.4f}",
            "gpu": torch.cuda.get_device_name(device),
            "input": "1024 pts xyz, K=20, 40 classes",
            "note": "Random initialization; FLOPs cover operators supported by FlopCounterMode.",
        })
        del model
        torch.cuda.empty_cache()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "modelnet40_efficiency.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")
    with (args.out_dir / "modelnet40_efficiency.json").open("w", encoding="utf-8") as fp:
        json.dump(rows, fp, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
