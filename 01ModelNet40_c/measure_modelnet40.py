"""Measure ModelNet40 architecture cost: params, covered-operator FLOPs,
batch=1 forward latency. No training; inference only."""

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path("/home/yy/04PointSNR")
M40 = ROOT / "01ModelNet40"
UD = Path("/home/yy/04PointUD/ModelNet40_c")
OUT = ROOT / "ablation"

os.chdir(M40)
sys.path.insert(0, str(M40))
sys.path.insert(0, str(ROOT))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cfg = load_module("m40_config", M40 / "config.py")
pointsnr = load_module("m40_pointsnr", M40 / "mymodel_3.py")
ptv1 = load_module("m40_ptv1", M40 / "mymodel_ab_ptv1_style.py")
ptv2 = load_module("m40_ptv2", M40 / "mymodel_ab_ptv2_style.py")
vanilla = load_module("m40_vanilla", UD / "mymodel3_vanilla.py")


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
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")

    builders = {
        "Vanilla Max": lambda: vanilla.MyModel(cfg.my_args),
        "PTv1-style local attention": lambda: ptv1.MyModel(cfg.my_args),
        "PTv2-style local attention": lambda: ptv2.MyModel(cfg.my_args),
        "PointSNR": lambda: pointsnr.MyModel(cfg.my_args),
    }

    xyz = torch.rand(1, 1024, 3, device=device)
    rows = []
    for name, builder in builders.items():
        print(f"\n=== {name} ===", flush=True)
        model = builder().to(device).eval()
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
            "gpu": f"RTX 4090 (physical cuda:{args.gpu})",
            "input": "1024 pts xyz, K=20, 40 classes",
            "note": "random-init weights; inference only; covered FLOPs exclude custom CUDA ops (FPS/KNN/Top-K); shared GPU",
        })
        del model
        torch.cuda.empty_cache()

    out = OUT / "modelnet40_efficiency.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")
    with (OUT / "modelnet40_efficiency.json").open("w", encoding="utf-8") as fp:
        json.dump(rows, fp, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
