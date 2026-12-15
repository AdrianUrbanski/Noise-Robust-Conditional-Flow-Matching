"""Tables, plots and consistency checks for the sigma' sweep (sigma_prime_sweep.py).

Reads only the JSON and TSV files, so it runs after the .npy caches are deleted
and on partial results; missing and incomplete configurations are listed.

The std convention (ddof) must match the paper's three-seed results. Nothing in
the repo computes those, so either pass the raw per-seed files
(columns run_name, seed, fid) with --paper_seed_tsv, from
which ddof is inferred, or set --ddof explicitly.

Usage:
    python scripts/sweeps/sigma_prime_report.py --run cifar10:0.05=<run_name> --paper_seed_tsv fid_results_123.tsv ...
"""

import csv
import json
from pathlib import Path

import click
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sigma_prime_sweep import lookup, next_points, read_results, sigma_eff

# (dataset, sigma) -> FID-optimal cutoff in the paper
T_OPT = {
    ("cifar10", 0.05): 0.995,
    ("cifar10", 0.1): 0.99,
    ("cifar10", 0.2): 0.975,
    ("celeba_hq_64", 0.05): 0.995,
    ("celeba_hq_64", 0.1): 0.99,
    ("celeba_hq_64", 0.2): 0.975,
}
# (dataset, sigma) -> (run, FID-optimal cutoff), filled from --run
RUNS: dict[tuple[str, float], tuple[str, float]] = {}
CUTOFFS = (0.95, 0.96, 0.97, 0.975, 0.98, 0.985, 0.99, 0.995)
OPTIONAL_CUTOFF, OPTIONAL_SIGMA = 0.9975, 0.05
SELECTION_SEED = 150_000
REPORT_SEEDS = (0, 50_000, 100_000)
RANGE_FID = 0.1

# Three-seed (mean, std) at sigma' = sigma, from the paper. Keys: (dataset, sigma, "opt" | 0.98).
PAPER = {
    ("cifar10", 0.05, 0.98): (7.00, 0.04), ("cifar10", 0.05, "opt"): (6.37, 0.04),
    ("cifar10", 0.1, 0.98): (9.51, 0.04), ("cifar10", 0.1, "opt"): (6.16, 0.03),
    ("cifar10", 0.2, 0.98): (9.71, 0.12), ("cifar10", 0.2, "opt"): (8.94, 0.10),
    ("celeba_hq_64", 0.05, 0.98): (7.15, 0.03), ("celeba_hq_64", 0.05, "opt"): (6.45, 0.03),
    ("celeba_hq_64", 0.1, 0.98): (9.88, 0.05), ("celeba_hq_64", 0.1, "opt"): (6.89, 0.02),
    ("celeba_hq_64", 0.2, 0.98): (10.09, 0.09), ("celeba_hq_64", 0.2, "opt"): (10.02, 0.08),
}

COLUMNS = (
    "dataset", "sigma", "t_cutoff", "best_sigma", "best_sigma_over_sigma",
    "fid_sigma", "fid_sigma_std", "fid_best", "fid_best_std",
    "sigma_eff", "sigma_eff_over_sigma", "fid_sigma_eff", "fid_sigma_eff_std",
    "delta_fid_sigma_minus_best", "delta_fid_std", "range_lo", "range_hi",
    "n_seeds", "best_at_grid_edge",
)


def cache_dir(root: Path, run: str, t: float, seed: int, num_images: int) -> Path:
    return root / run / f"last_dopri5_tc{t:g}_seed{seed}_n{num_images}"


def infer_ddof(paths) -> tuple[int, list[str]]:
    """Find the ddof that reproduces the paper's rounded mean ± std from raw seeds."""
    notes, votes = [], {0: 0, 1: 0}
    by_run = {run: key for key, (run, _) in RUNS.items()}
    for path in paths:
        groups: dict[str, list[float]] = {}
        with open(path) as f:
            for row in csv.DictReader(f, delimiter="\t"):
                try:
                    groups.setdefault(row["run_name"], []).append(float(row["fid"]))
                except ValueError:
                    continue
        for run, values in groups.items():
            if run not in by_run or len(values) != len(REPORT_SEEDS):
                continue
            dataset, sigma = by_run[run]
            for column in ("opt", 0.98):
                mean, std = PAPER[(dataset, sigma, column)]
                if f"{np.mean(values):.2f}" != f"{mean:.2f}":
                    continue
                match = [d for d in (0, 1) if f"{np.std(values, ddof=d):.2f}" == f"{std:.2f}"]
                notes.append(f"{path}: {run} ({column}) paper {mean:.2f}±{std:.2f}; raw std "
                             f"ddof=0 {np.std(values, ddof=0):.4f}, ddof=1 "
                             f"{np.std(values, ddof=1):.4f}; matches ddof={match}")
                if len(match) == 1:
                    votes[match[0]] += 1
    if bool(votes[0]) == bool(votes[1]):
        raise click.UsageError(
            f"Cannot infer ddof (unambiguous matches: ddof=0 {votes[0]}, ddof=1 {votes[1]}).\n"
            + "\n".join(notes))
    return (0 if votes[0] else 1), notes


def load_config(root: Path, dataset: str, sigma: float, t: float, num_images: int):
    """Return (record, None) for a converged selection, else (None, reason)."""
    run, _ = RUNS[(dataset, sigma)]
    sel_dir = cache_dir(root, run, t, SELECTION_SEED, num_images)
    results = read_results(sel_dir, "legacy_tensorflow")
    meta_path = sel_dir / "meta.json"
    if not results or not meta_path.exists():
        return None, "no selection results"
    meta = json.loads(meta_path.read_text())
    todo = next_points(results, sigma, meta["t_readout"])
    if todo:
        return None, f"selection incomplete ({len(results)} points scored, next: {todo})"

    best = min(results, key=results.__getitem__)
    s_eff = sigma_eff(sigma, meta["t_readout"])
    wanted = {"sigma": sigma, "best": best, "sigma_eff": s_eff}
    seeds = {}
    for seed in REPORT_SEEDS:
        scored = read_results(cache_dir(root, run, t, seed, num_images), "legacy_tensorflow")
        seeds[seed] = scored
    complete = all(lookup(r, x, sigma) is not None for r in seeds.values() for x in wanted.values())
    report = None
    if complete:
        report = {k: np.array([seeds[s][lookup(seeds[s], x, sigma)] for s in REPORT_SEEDS])
                  for k, x in wanted.items()}
    return {
        "dataset": dataset, "sigma": sigma, "t": t, "t_readout": meta["t_readout"],
        "selection": results, "best": best, "sigma_eff": s_eff, "wanted": wanted,
        "seeds": seeds, "report": report,
    }, None


def make_row(rec: dict, ddof: int) -> dict:
    sigma, results, best = rec["sigma"], rec["selection"], rec["best"]
    within = [x for x, v in results.items() if v <= results[best] + RANGE_FID]
    row = {
        "dataset": rec["dataset"], "sigma": sigma, "t_cutoff": rec["t"],
        "best_sigma": best, "best_sigma_over_sigma": best / sigma,
        "sigma_eff": rec["sigma_eff"], "sigma_eff_over_sigma": rec["sigma_eff"] / sigma,
        "range_lo": min(within), "range_hi": max(within),
        "best_at_grid_edge": "yes" if best in (min(results), max(results)) else "no",
    }
    names = {"sigma": "fid_sigma", "best": "fid_best", "sigma_eff": "fid_sigma_eff"}
    if rec["report"] is None:
        row["n_seeds"] = 1
        for key, name in names.items():
            row[name] = results[lookup(results, rec["wanted"][key], sigma)]
            row[f"{name}_std"] = ""
        row["delta_fid_sigma_minus_best"] = row["fid_sigma"] - row["fid_best"]
        row["delta_fid_std"] = ""
    else:
        row["n_seeds"] = len(REPORT_SEEDS)
        for key, name in names.items():
            row[name] = rec["report"][key].mean()
            row[f"{name}_std"] = rec["report"][key].std(ddof=ddof)
        # Paired by seed: the three sigma' share the same trajectories.
        delta = rec["report"]["sigma"] - rec["report"]["best"]
        row["delta_fid_sigma_minus_best"] = delta.mean()
        row["delta_fid_std"] = delta.std(ddof=ddof)
    return row


def markdown_table(rows: list[dict]) -> str:
    def pm(row, name):
        std = row[f"{name}_std"]
        return f"{row[name]:.4f}" if std == "" else f"{row[name]:.3f} ± {std:.3f}"

    head = ("| dataset | σ | t_cutoff | best σ′ | best σ′/σ | FID at σ | FID at best σ′ | σ_eff "
            "| σ_eff/σ | FID at σ_eff | ΔFID (σ − best) | σ′ range within 0.1 FID of best "
            "| n_seeds | best at grid edge? |")
    lines = [head, "|" + "---|" * 14]
    for r in rows:
        delta = f"{r['delta_fid_sigma_minus_best']:.4f}"
        if r["delta_fid_std"] != "":
            delta = f"{r['delta_fid_sigma_minus_best']:.3f} ± {r['delta_fid_std']:.3f}"
        lines.append("| " + " | ".join([
            r["dataset"], f"{r['sigma']:g}", f"{r['t_cutoff']:g}", f"{r['best_sigma']:.5f}",
            f"{r['best_sigma_over_sigma']:.4f}", pm(r, "fid_sigma"), pm(r, "fid_best"),
            f"{r['sigma_eff']:.5f}", f"{r['sigma_eff_over_sigma']:.4f}", pm(r, "fid_sigma_eff"),
            delta, f"[{r['range_lo']:.5f}, {r['range_hi']:.5f}]", str(r["n_seeds"]),
            r["best_at_grid_edge"],
        ]) + " |")
    return "\n".join(lines)


def write_tsv(path: Path, columns, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def raw_points(rec: dict):
    for seed, scored in {SELECTION_SEED: rec["selection"], **rec["seeds"]}.items():
        for x, value in sorted(scored.items()):
            yield {"dataset": rec["dataset"], "sigma": rec["sigma"], "t_cutoff": rec["t"],
                   "seed": seed, "role": "selection" if seed == SELECTION_SEED else "report",
                   "sigma_prime": x, "sigma_prime_over_sigma": x / rec["sigma"], "fid": value}


def plot_group(out_dir: Path, dataset: str, sigma: float, records: list[dict]):
    records = sorted(records, key=lambda r: r["t"])
    ts = np.array([r["t"] for r in records])
    stem = f"{dataset}_sigma{sigma:g}"

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    lo, hi = zip(*[(min(w), max(w)) for w in (
        [x for x, v in r["selection"].items() if v <= r["selection"][r["best"]] + RANGE_FID]
        for r in records)])
    ax.vlines(ts, lo, hi, color="#2a78d6", alpha=0.3, linewidth=5,
              label=f"tested σ′ within {RANGE_FID} FID of best")
    ax.plot(ts, [r["best"] for r in records], "o-", color="#2a78d6", linewidth=2,
            markersize=8, label="best σ′ (selection seed)")
    grid = np.linspace(ts.min(), ts.max(), 200)
    ax.axhline(sigma, color="#52514e", linestyle=":", linewidth=2, label="σ")
    ax.plot(grid, [sigma_eff(sigma, t) for t in grid], "--", color="#eb6834", linewidth=2,
            label="σ_eff(t)")
    ax.set(xlabel="t_cutoff", ylabel="σ′", title=f"{dataset}, σ = {sigma:g}: best σ′")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"best_sigma_{stem}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    # Ordered cutoffs: one hue, light to dark.
    colors = plt.cm.Blues(np.linspace(0.35, 1.0, len(records)))
    for rec, color in zip(records, colors):
        xs = sorted(rec["selection"])
        ax.plot(xs, [rec["selection"][x] for x in xs], color=color, linewidth=2,
                label=f"t = {rec['t']:g}")
        ax.plot(rec["best"], rec["selection"][rec["best"]], "o", color=color, markersize=8,
                markeredgecolor="white")
    ax.axvline(sigma, color="#52514e", linestyle=":", linewidth=2, label="σ")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.ScalarFormatter())
    ax.tick_params(axis="y", which="minor", labelsize=8)
    ax.set(xlabel="σ′", ylabel="FID (selection seed, log scale)",
           title=f"{dataset}, σ = {sigma:g}: FID against σ′")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(out_dir / f"fid_vs_sigma_{stem}.png", dpi=150)
    plt.close(fig)


def best_pairs(records: list[dict], ddof: int) -> list[str]:
    """Best (t, sigma') overall against the best t at sigma' = sigma, per run."""
    lines = ["| dataset | σ | best (t, σ′) | selection FID | report FID | best t at σ′=σ "
             "| selection FID | report FID | cutoffs covered |", "|" + "---|" * 9]

    def report(rec, key):
        if rec["report"] is None:
            return "not run"
        v = rec["report"][key]
        return f"{v.mean():.3f} ± {v.std(ddof=ddof):.3f}"

    for dataset, sigma in RUNS:
        group = [r for r in records if (r["dataset"], r["sigma"]) == (dataset, sigma)]
        if not group:
            continue
        pair = min(group, key=lambda r: r["selection"][r["best"]])
        at_sigma = min(group, key=lambda r: r["selection"][lookup(r["selection"], sigma, sigma)])
        covered = sum(r["t"] in CUTOFFS for r in group)
        lines.append(
            f"| {dataset} | {sigma:g} | ({pair['t']:g}, {pair['best']:.5f}) "
            f"| {pair['selection'][pair['best']]:.4f} | {report(pair, 'best')} "
            f"| {at_sigma['t']:g} "
            f"| {at_sigma['selection'][lookup(at_sigma['selection'], sigma, sigma)]:.4f} "
            f"| {report(at_sigma, 'sigma')} | {covered}/{len(CUTOFFS)} |")
    return lines


def paper_check(records: list[dict], ddof: int) -> list[str]:
    lines = ["| dataset | σ | t | paper | this sweep (σ′ = σ) | difference | within 3 paper std? |",
             "|" + "---|" * 7]
    for rec in records:
        _, t_opt = RUNS[(rec["dataset"], rec["sigma"])]
        keys = ([("opt", rec["t"] == t_opt), (0.98, rec["t"] == 0.98)])
        for column, applies in keys:
            if not applies or rec["report"] is None:
                continue
            mean, std = PAPER[(rec["dataset"], rec["sigma"], column)]
            ours = rec["report"]["sigma"]
            diff = ours.mean() - mean
            # 0.005: the paper values are rounded to two decimals.
            ok = "yes" if abs(diff) <= 3 * std + 0.005 else "NO: stop and investigate"
            lines.append(f"| {rec['dataset']} | {rec['sigma']:g} | {rec['t']:g} "
                         f"| {mean:.2f} ± {std:.2f} | {ours.mean():.3f} ± {ours.std(ddof=ddof):.3f} "
                         f"| {diff:+.3f} | {ok} |")
    return lines


@click.command()
@click.option("--out_root", default="outputs/sigma_prime_sweep", show_default=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--report_dir", default=None, type=click.Path(file_okay=False, path_type=Path), help="Defaults to <out_root>/report.")
@click.option("--paper_seed_tsv", multiple=True, type=click.Path(exists=True, dir_okay=False), help="Raw per-seed files behind the paper's ± (repeatable).")
@click.option("--run", "runs", multiple=True, required=True, metavar="DATASET:SIGMA=RUN_NAME", help="Run swept at each noise level (repeatable).")
@click.option("--ddof", default=None, type=click.IntRange(0, 1))
@click.option("--num_images", default=50_000, show_default=True)
def main(out_root, report_dir, paper_seed_tsv, runs, ddof, num_images):
    """Build the sigma' sweep deliverables."""
    for spec in runs:
        key, _, run_name = spec.partition("=")
        dataset, _, sigma = key.partition(":")
        try:
            key = (dataset, float(sigma))
            RUNS[key] = (run_name, T_OPT[key])
        except (KeyError, ValueError):
            raise click.UsageError(f"Bad --run {spec!r}; expected DATASET:SIGMA=RUN_NAME with (DATASET, SIGMA) in {list(T_OPT)}.")

    notes = []
    if paper_seed_tsv:
        inferred, notes = infer_ddof(paper_seed_tsv)
        if ddof is not None and ddof != inferred:
            raise click.UsageError(f"--ddof {ddof} contradicts the raw seeds (ddof={inferred}).")
        ddof, source = inferred, "inferred from the paper's raw per-seed files"
    elif ddof is not None:
        source = "set with --ddof; NOT verified against the paper's raw per-seed files"
    else:
        raise click.UsageError("Pass --paper_seed_tsv (preferred) or --ddof.")

    report_dir = report_dir or out_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    records, missing = [], []
    for dataset, sigma in RUNS:
        cutoffs = CUTOFFS + ((OPTIONAL_CUTOFF,) if sigma == OPTIONAL_SIGMA else ())
        for t in cutoffs:
            rec, reason = load_config(out_root, dataset, sigma, t, num_images)
            if rec is None:
                optional = " (optional)" if t == OPTIONAL_CUTOFF else ""
                missing.append(f"- {dataset} σ={sigma:g} t={t:g}{optional}: {reason}")
                continue
            records.append(rec)
            if rec["report"] is None:
                missing.append(f"- {dataset} σ={sigma:g} t={t:g}: reporting seeds incomplete")
    if not records:
        raise click.ClickException(f"No converged configuration under {out_root}.")

    rows = [make_row(rec, ddof) for rec in records]
    write_tsv(report_dir / "results.tsv", COLUMNS, rows)
    points = [p for rec in records for p in raw_points(rec)]
    write_tsv(report_dir / "all_points.tsv", list(points[0]), points)
    for key in RUNS:
        group = [r for r in records if (r["dataset"], r["sigma"]) == key]
        if group:
            plot_group(report_dir, *key, group)

    text = [
        "# AWGN readout σ′ sweep",
        "",
        "FID is computed against clean reference statistics; this is a diagnostic.",
        f"Three-seed std uses ddof={ddof} ({source}). ΔFID std is of the per-seed paired "
        "differences. Rows with n_seeds = 1 show selection-seed FIDs, where ΔFID ≥ 0 by "
        "construction. The σ′ range is the lowest and highest tested value within "
        f"{RANGE_FID} FID of the best on the selection seed.",
        "", "## Results", "", markdown_table(rows),
        "", "## Best (t, σ′) pair against the best t at σ′ = σ", "",
        "Both choices are made on the selection seed.", "", *best_pairs(records, ddof),
        "", "## Check against the paper", "", *paper_check(records, ddof),
        "", "## Missing or incomplete", "", *(missing or ["None."]),
    ]
    if notes:
        text += ["", "## ddof evidence", "", *(f"- {n}" for n in notes)]
    (report_dir / "results.md").write_text("\n".join(text) + "\n")
    print(f"{len(records)} configurations, {len(missing)} missing/incomplete -> {report_dir}")


if __name__ == "__main__":
    main()
