#!/usr/bin/env python
"""Report best FID per trial for the CelebA-HQ δ/κ sweep.

Reads a sweep that was logged to W&B:
    python scripts/sweeps/report_delta_kappa_fid.py --project <entity>/<project>
"""
import argparse
import math
import re

import wandb


DEFAULT_FILTER = "delta_kappa_sweep_celeba_hq_32_awgn_var"
HPARAMS = ["aux_delta_min", "aux_delta_max", "kappa_min", "kappa_max"]


def best_fid(run):
    best = math.inf
    for row in run.scan_history(keys=["fid"]):
        v = row.get("fid")
        if v is not None and v == v and v < best:  # v==v filters NaN
            best = v
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True, help="W&B project, as <entity>/<project>")
    p.add_argument("--filter", default=DEFAULT_FILTER,
                   help="regex matched against run display name")
    args = p.parse_args()

    api = wandb.Api()
    runs = api.runs(
        args.project,
        filters={"display_name": {"$regex": args.filter}},
    )

    rows = []
    for run in runs:
        cfg = run.config
        trial = None
        m = re.search(r"_t(\d+)_", run.name)
        if m:
            trial = int(m.group(1))
        rows.append({
            "trial": trial,
            "name": run.name,
            "state": run.state,
            **{k: cfg.get(k) for k in HPARAMS},
            "best_fid": best_fid(run),
        })

    rows.sort(key=lambda r: r["best_fid"])

    header = f"{'trial':>5}  {'d_min':>7} {'d_max':>6} {'k_min':>6} {'k_max':>6}  {'best_fid':>9}  state"
    print(header)
    print("-" * len(header))
    for r in rows:
        t = "?" if r["trial"] is None else r["trial"]
        fid = "n/a" if math.isinf(r["best_fid"]) else f"{r['best_fid']:.3f}"
        print(f"{t:>5}  {r['aux_delta_min']:>7} {r['aux_delta_max']:>6} "
              f"{r['kappa_min']:>6} {r['kappa_max']:>6}  {fid:>9}  {r['state']}")

    finite = [r for r in rows if not math.isinf(r["best_fid"])]
    if finite:
        b = finite[0]
        print("\nBest overall:")
        print(f"  trial {b['trial']}  ({b['name']})")
        print(f"  aux_delta_min={b['aux_delta_min']} aux_delta_max={b['aux_delta_max']} "
              f"kappa_min={b['kappa_min']} kappa_max={b['kappa_max']}")
        print(f"  best_fid={b['best_fid']:.3f}")
    print(f"\n{len(rows)} runs matched.")


if __name__ == "__main__":
    main()
