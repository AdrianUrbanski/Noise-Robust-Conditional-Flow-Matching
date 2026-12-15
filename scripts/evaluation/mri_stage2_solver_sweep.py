"""Solver sweep for one MRI stage-2 checkpoint: Heun 50/100 vs dopri5 at tol 1e-3/1e-4/1e-5.

Runs `evaluate_mri_stage2.py` once per sampler setting in the same process. Every setting uses
the same validation slices and per-batch seeds, so all of them start from the same noise and the
comparison is paired. Each run writes its usual JSON to the eval directory (the filename carries
the solver tag); a comparison table for the chosen group is printed at the end and saved as
`solver_sweep_<weights>_step<step>.json`.

    python scripts/evaluation/mri_stage2_solver_sweep.py logs/<run>/milestones/stage2-step=00072000.ckpt

Everything except `--group`, including the checkpoint and options such as `--weights current`,
`--batch-size 4` or `--num-average 4`, is passed unchanged to every evaluation run (the sweep's
solver settings are appended last, so they take precedence). By default it uses `--stride 10` for a quick check; add
`--stride 1` for the full validation set. Set `_PRIMARY_RUN_NAME` in src/config/mri/stage2.py first.
"""

import argparse
import json

from evaluate_mri_stage2 import main as evaluate  # sibling module; run this file as a script

SETTINGS = (
    ("heun", 50, None),
    ("heun", 100, None),
    ("dopri5", None, 1e-3),
    ("dopri5", None, 1e-4),
    ("dopri5", None, 1e-5),
)


def setting_args(solver, num_steps, tol):
    args = ["--solver", solver]
    if num_steps is not None:
        args += ["--num-steps", str(num_steps)]
    if tol is not None:
        args += ["--tol", str(tol)]
    return args


def summary_row(report, group):
    stats = report["groups"][group]
    protocol = stats["fastmri_protocol"]["stage2"]
    label = (f"dopri5 tol={report['tol']:g}" if report["solver"] == "dopri5"
             else f"{report['solver']} {report['num_steps']}")
    return {
        "setting": label,
        "nfe": report["sampler_cost"]["nfe_mean"],
        "seconds_per_slice": report["sampler_cost"]["seconds_per_slice"],
        "stage2_nmse_vs_y1": stats["stage2_magnitude_nmse_vs_y1"]["mean"],
        "stage2_psnr_vs_y1": stats["stage2_magnitude_psnr_db_vs_y1"]["mean"],
        "heldout_stage2_nmse": stats["heldout_nmse_pooled"]["stage2"]["value"],
        "fastmri_ssim_stage2": protocol["SSIM"]["mean"],
        "residual_over_sigma": stats["residual_over_sigma"]["mean"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--group", default="all", help="Report group for the table (e.g. all, 4x, PD-FS 8x)")
    args, passthrough = parser.parse_known_args()
    if not any(arg.startswith("--stride") for arg in passthrough):
        passthrough += ["--stride", "10"]

    rows, reports = [], []
    for solver, num_steps, tol in SETTINGS:
        print(f"\n===== {solver} {num_steps or ''}{f'tol={tol:g}' if tol else ''} =====", flush=True)
        path = evaluate([*passthrough, *setting_args(solver, num_steps, tol)])
        report = json.loads(path.read_text())
        reports.append(str(path))
        rows.append(summary_row(report, args.group))

    header = (f"{'setting':<18}{'NFE':>7}{'s/slice':>9}{'NMSE s2':>10}{'PSNR s2':>9}"
              f"{'heldout s2':>12}{'SSIM s2':>9}{'res/sigma':>11}")
    print(f"\nSolver sweep | {report['weights']} weights | step {report['step']} | "
          f"group {args.group!r} | stride {report['stride']}\n{header}")
    for row in rows:
        print(f"{row['setting']:<18}{row['nfe']:>7.1f}{row['seconds_per_slice']:>9.3f}"
              f"{row['stage2_nmse_vs_y1']:>10.5f}{row['stage2_psnr_vs_y1']:>9.3f}"
              f"{row['heldout_stage2_nmse']:>12.5f}{row['fastmri_ssim_stage2']:>9.4f}"
              f"{row['residual_over_sigma']:>11.3f}")

    output = path.parent / f"solver_sweep_{report['weights']}_step{report['step']:08d}.json"
    output.write_text(json.dumps({"group": args.group, "passthrough": passthrough,
                                  "reports": reports, "rows": rows}, indent=2) + "\n")
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
