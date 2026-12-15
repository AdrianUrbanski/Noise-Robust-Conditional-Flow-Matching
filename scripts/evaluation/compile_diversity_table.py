"""Compile the diversity_results/<dataset> JSONs into one table.

Rows are metrics; columns are, per dataset, the real-vs-real baseline (A vs B)
followed by the clean-trained model and the AWGN models by noise level. If a
run has several seeds the cell shows mean ± std over seeds.

The noise level is parsed from the run name (``..._awgn_0_05_...`` -> 0.05,
``..._clean_...`` -> clean).

Usage:
    python scripts/evaluation/compile_diversity_table.py
    python scripts/evaluation/compile_diversity_table.py --format latex
    python scripts/evaluation/compile_diversity_table.py diversity_results/cifar10 diversity_results/celeba_hq
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import click
import numpy as np

# (key, label, direction): direction is "↑" higher is better, "↓" lower is better, "" if neither.
_METRICS = [
    ("precision", "Precision", "↑"),
    ("recall", "Recall", "↑"),
    ("density", "Density", ""),       # ideal ~1; >1 means over-concentrated on modes
    ("coverage", "Coverage", "↑"),
    ("energy_score", "Energy score", "↓"),
    ("scrps", "SCRPS", "↓"),
    ("mean_pairwise_dist", "E‖X−X′‖", ""),
]

_DATASET_LABELS = {"cifar10": "CIFAR-10", "celeba_hq": "CelebA-HQ"}


def _noise_level(run_name: str) -> float:
    """Noise std of the run (0 for the clean-trained model)."""
    m = re.search(r"awgn_(\d+)_(\d+)", run_name)
    if m:
        return float(f"{m.group(1)}.{m.group(2)}")
    if "clean" in run_name:
        return 0.0
    raise click.UsageError(f"Cannot infer the noise level from run name '{run_name}'.")


def _column_label(level: float | None) -> str:
    if level is None:
        return "Real"
    return "Clean" if level == 0.0 else f"σ={level:g}"


def load_dataset(results_dir: Path) -> dict[float | None, list[dict[str, float]]]:
    """Map noise level -> per-seed metric dicts; key ``None`` is the real baseline."""
    columns = defaultdict(list)
    files = sorted(results_dir.glob("*_seed*.json"))
    if not files:
        raise click.UsageError(f"No *_seed*.json files in {results_dir}")
    for path in files:
        results = json.loads(path.read_text())["results"]
        columns[_noise_level(re.sub(r"_seed\d+$", "", path.stem))].append(results["generated"])
        # The real baseline depends only on the fixed split, so one copy is enough.
        columns.setdefault(None, [results["real (A)"]])
    return dict(sorted(columns.items(), key=lambda kv: -1.0 if kv[0] is None else kv[0]))


def _cell(entries: list[dict[str, float]], key: str) -> str:
    vals = np.array([e[key] for e in entries])
    if len(vals) > 1:
        return f"{vals.mean():.3f} ± {vals.std(ddof=1):.3f}"
    return f"{vals[0]:.3f}"


def build_table(datasets: dict[str, dict]) -> tuple[list[tuple[str, int]], list[str], list[list[str]]]:
    """(dataset groups with column counts, column labels, rows of cells incl. the metric label)."""
    groups = [(name, len(cols)) for name, cols in datasets.items()]
    labels = [_column_label(level) for cols in datasets.values() for level in cols]
    rows = []
    for key, label, direction in _METRICS:
        cells = [f"{label} {direction}".strip()]
        for cols in datasets.values():
            cells += [_cell(entries, key) for entries in cols.values()]
        rows.append(cells)
    return groups, labels, rows


def render_markdown(groups, labels, rows) -> str:
    # Markdown has no spanning header, so prefix each column with its dataset.
    header = ["Metric"]
    for name, n in groups:
        header += [name] + [""] * (n - 1)
    sub = [""] + labels
    lines = [header, sub, ["---"] * len(sub)] + rows
    return "\n".join("| " + " | ".join(r) + " |" for r in lines)


def render_latex(groups, labels, rows) -> str:
    spec = "l" + "".join("|" + "r" * n for _, n in groups)
    head = "Metric & " + " & ".join(f"\\multicolumn{{{n}}}{{c}}{{{name}}}" for name, n in groups) + " \\\\"
    sub = " & " + " & ".join(labels) + " \\\\"
    body = [" & ".join(c.replace("±", r"$\pm$").replace("↑", r"$\uparrow$").replace("↓", r"$\downarrow$")
                       .replace("‖", r"$\|$").replace("−", "-").replace("′", "'")
                       for c in r) + " \\\\" for r in rows]
    return "\n".join([f"\\begin{{tabular}}{{{spec}}}", "\\toprule", head, sub, "\\midrule", *body,
                      "\\bottomrule", "\\end{tabular}"])


def render_csv(groups, labels, rows) -> str:
    datasets = [name for name, n in groups for _ in range(n)]
    lines = [["metric"] + [f"{d} {c}" for d, c in zip(datasets, labels)]] + rows
    return "\n".join(",".join(c.replace(",", ";") for c in r) for r in lines)


@click.command()
@click.argument("results_dirs", nargs=-1, type=click.Path(exists=True, file_okay=False))
@click.option("--format", "fmt", default="markdown", show_default=True,
              type=click.Choice(["markdown", "latex", "csv"]))
@click.option("--output", default=None, type=click.Path(dir_okay=False), help="Write to a file instead of stdout.")
def main(results_dirs, fmt, output):
    """Joint table over RESULTS_DIRS (default: diversity_results/cifar10 and diversity_results/celeba_hq)."""
    dirs = [Path(d) for d in results_dirs] or [Path("diversity_results/cifar10"), Path("diversity_results/celeba_hq")]
    datasets = {_DATASET_LABELS.get(d.name, d.name): load_dataset(d) for d in dirs}

    text = {"markdown": render_markdown, "latex": render_latex, "csv": render_csv}[fmt](*build_table(datasets))
    if output:
        Path(output).write_text(text + "\n")
        print(f"Saved {output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
