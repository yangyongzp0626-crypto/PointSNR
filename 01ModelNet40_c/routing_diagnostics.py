"""Routing diagnostics: support-set Jaccard, soft-routing cosine, and
head-to-channel-group permutation intervention.

Runs on the ModelNet40-C clean split (2468 samples, same clean test set used
in this round).  Three seeds are used for PointSNR and the no-diversity
variant.  Inference only; no training.
"""

import argparse
import csv
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path("/home/yy/04PointSNR")
M40 = ROOT / "01ModelNet40"
C_DIR = ROOT / "01ModelNet40_c"
OUT = ROOT / "ablation"

sys.path.insert(0, str(C_DIR))

_argv = sys.argv
sys.argv = ["routing_diagnostics.py"]
import test  # noqa: E402
sys.argv = _argv


def build_and_load(model_path, config_path, ckpt_path, tag):
    test.MODEL_PATH = str(model_path)
    test.CONFIG_PATH = str(config_path)
    test.MODEL_NAME = f"{Path(model_path).stem}_{tag}"
    test.CONFIG_NAME = f"cfg_{tag}"
    model = test.build_model()
    test.load_checkpoint(model, ckpt_path)
    return model


def collect_stages(aux):
    stages = []
    cur = aux
    while True:
        stages.append(cur)
        if "sub_aux" in cur:
            cur = cur["sub_aux"]
        else:
            break
    return stages


@torch.inference_mode()
def routing_stats(model, loader, device, max_batches):
    """Return {stage_idx: (jaccard, cosine)} for lfa0 of each stage."""
    model.eval().to(device)
    acc = {}
    for bi, (points, _) in enumerate(loader):
        if bi >= max_batches:
            break
        points = points.to(device, non_blocking=True)
        _, aux = model(points, return_aux=True)

        for si, saux in enumerate(collect_stages(aux)):
            d = saux["block_aux"]["lfa_aux"][0]
            topk = d["topk_idx"]            # [B, N, Ks, H]
            attn = d["attn"]                # [B, N, K, H]
            H = topk.shape[-1]
            Ks = topk.shape[2]
            pairs = [(m, n) for m in range(H) for n in range(m + 1, H)]
            if not pairs:
                continue
            if si not in acc:
                acc[si] = {"jac": 0.0, "cos": 0.0, "count": 0}

            a_norm = F.normalize(attn, p=2, dim=2)
            for m, n in pairs:
                eq = (
                    topk[..., m].unsqueeze(-1)
                    == topk[..., n].unsqueeze(-2)
                ).any(dim=-1)                       # [B, N, Ks]
                inter = eq.sum(dim=-1).float()
                union = 2.0 * Ks - inter
                acc[si]["jac"] += (inter / union).sum().item()
                acc[si]["cos"] += (
                    a_norm[..., m] * a_norm[..., n]
                ).sum(dim=-1).sum().item()
                acc[si]["count"] += points.shape[0] * points.shape[1]

    return {
        si: (v["jac"] / v["count"], v["cos"] / v["count"])
        for si, v in acc.items()
    }


def install_permutation_hooks(model, snm_cls):
    """Permute head->channel-group correspondence inside each router.

    Group m uses the support set selected by head perm[m], while the value
    features remain group m.  Output channel order is unchanged.
    """
    modules = [m for m in model.modules() if isinstance(m, snm_cls)]

    def fwd(self, *args, **kwargs):
        if self._perm is None:
            return self._orig_forward(*args, **kwargs)
        kwargs2 = dict(kwargs)
        kwargs2["return_aux"] = True
        _, aux = self._orig_forward(*args, **kwargs2)
        nf = kwargs.get("neighbor_feat")
        if nf is None:
            nf = args[3]
        B, N, K, C = nf.shape
        H = self.num_heads
        hd = C // H
        hm = aux["hard_mask"][..., self._perm.to(aux["hard_mask"].device)]
        fh = nf.reshape(B, N, K, H, hd)
        ho = fh.masked_fill(
            ~hm.unsqueeze(-1).bool(), float("-inf")
        ).max(dim=2)[0]
        return ho.reshape(B, N, C)

    for m in modules:
        m._orig_forward = m.forward
        m._perm = None
        m.forward = types.MethodType(fwd, m)
    return modules


def set_permutation(modules, perms_by_h):
    for m in modules:
        m._perm = perms_by_h.get(m.num_heads, None)


@torch.inference_mode()
def eval_oa(model, loader, device):
    model.eval().to(device)
    correct = total = 0
    for points, labels in loader:
        points = points.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).view(-1)
        pred = model(points).argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.numel()
    return 100.0 * correct / max(total, 1)


def mean_std(vals):
    m = sum(vals) / len(vals)
    s = (
        (sum((x - m) ** 2 for x in vals) / max(len(vals) - 1, 1)) ** 0.5
    )
    return m, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--max-batches", type=int, default=16)
    ap.add_argument("--perms", type=int, default=5)
    ap.add_argument("--skip-perm", action="store_true")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")

    dataset = test.ModelNet40C(
        split="clean", data_root=test.DATA_DIR, input_scale=test.INPUT_SCALE
    )
    full_loader = DataLoader(
        dataset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True
    )
    small_loader = DataLoader(
        Subset(dataset, list(range(min(512, len(dataset))))),
        batch_size=16,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    variants = {
        "PointSNR": (M40 / "mymodel_3.py", M40 / "config.py", "mymodel_3"),
        "No-diversity": (
            M40 / "mymodel_3_ab_wo_aux.py",
            M40 / "config.py",
            "mymodel_3_ab_wo_aux",
        ),
    }

    rows = []
    for vname, (model_path, cfg_path, prefix) in variants.items():
        for seed in args.seeds:
            ckpt = M40 / "output" / "model" / f"{prefix}_{seed}" / "best.pt"
            print(f"[{vname} seed{seed}] {ckpt}", flush=True)
            model = build_and_load(model_path, cfg_path, ckpt, f"{vname}_{seed}")
            snm_cls = sys.modules[test.MODEL_NAME].SubNeighborhoodMax

            stats = routing_stats(model, small_loader, device, args.max_batches)
            base_oa = eval_oa(model, full_loader, device)
            for si in sorted(stats):
                jac, cos = stats[si]
                print(
                    f"  stage{si} lfa0: Jaccard={jac:.4f} cosine={cos:.4f} "
                    f"| cleanOA={base_oa:.3f}",
                    flush=True,
                )
                rows.append({
                    "variant": vname,
                    "seed": seed,
                    "stage": si,
                    "module": f"stage{si}/block0/lfa0",
                    "heads": "",
                    "jaccard": f"{jac:.6f}",
                    "cosine": f"{cos:.6f}",
                    "oa_clean": f"{base_oa:.4f}",
                    "delta_oa_mean": "",
                    "delta_oa_std": "",
                    "delta_oa_values": "",
                    "n_perms": 0,
                })

            deltas = []
            if not args.skip_perm:
                modules = install_permutation_hooks(model, snm_cls)
                g = torch.Generator(device="cpu").manual_seed(1234)
                for p in range(args.perms):
                    perms_by_h = {1: None}
                    for H in (2, 4, 8):
                        perms_by_h[H] = torch.randperm(H, generator=g)
                    set_permutation(modules, perms_by_h)
                    oa = eval_oa(model, full_loader, device)
                    deltas.append(oa - base_oa)
                    print(
                        f"  perm{p}: OA={oa:.3f} dOA={oa - base_oa:+.3f}",
                        flush=True,
                    )
                set_permutation(modules, {1: None, 2: None, 4: None, 8: None})
                for m in modules:
                    m.forward = m._orig_forward

            if deltas:
                dm, ds = mean_std(deltas)
                rows.append({
                    "variant": vname,
                    "seed": seed,
                    "stage": "all",
                    "module": "all LFA modules, all stages",
                    "heads": "",
                    "jaccard": "",
                    "cosine": "",
                    "oa_clean": f"{base_oa:.4f}",
                    "delta_oa_mean": f"{dm:+.4f}",
                    "delta_oa_std": f"{ds:.4f}",
                    "delta_oa_values": ";".join(f"{x:+.4f}" for x in deltas),
                    "n_perms": len(deltas),
                })

            del model
            torch.cuda.empty_cache()

    print("\n=== Summary (mean±std over seeds) ===")
    for vname in variants:
        for si in (0, 1, 2, "all"):
            sub = [
                r for r in rows
                if r["variant"] == vname and str(r["stage"]) == str(si)
            ]
            if not sub:
                continue
            if si == "all":
                vals = [float(r["delta_oa_mean"]) for r in sub]
                m, s = mean_std(vals)
                print(f"{vname:14s} stage=all    ΔOA={m:+.2f}±{s:.2f}")
            else:
                jv = [float(r["jaccard"]) for r in sub]
                cv = [float(r["cosine"]) for r in sub]
                ov = [float(r["oa_clean"]) for r in sub]
                jm, js = mean_std(jv)
                cm, cs = mean_std(cv)
                om, os_ = mean_std(ov)
                print(
                    f"{vname:14s} stage={si}  Jaccard={jm:.4f}±{js:.4f}  "
                    f"cos={cm:.4f}±{cs:.4f}  cleanOA={om:.2f}±{os_:.2f}"
                )

    out_csv = OUT / "routing_diagnostics.csv"
    fields = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out_csv}")


if __name__ == "__main__":
    main()
