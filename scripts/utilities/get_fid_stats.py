"""Aggregate FID results across runs of the same experiment.

Reads a TSV with columns ``run_name``, ``seed``, ``fid`` and reports the mean and
std of ``fid`` per experiment. If a ``fid_noisy`` column is present it is reported
alongside ``fid``. Runs are grouped by the run name with the trailing job index
stripped, e.g. ``cfm_celeba_hq_64_awgn_0_05_123456_0`` and ``..._123456_1``
collapse to the experiment ``cfm_celeba_hq_64_awgn_0_05_123456``.

``--group_by COL`` (repeatable) additionally splits each experiment by the value of
column ``COL`` and prints it next to the experiment name, e.g. ``--group_by arm``
for the baseline sweeps, whose post arms all share the generator's run name.

Usage:
    python scripts/utilities/get_fid_stats.py results.tsv
    python scripts/utilities/get_fid_stats.py results.tsv --best_per_run
    python scripts/utilities/get_fid_stats.py results.tsv --group_by arm
"""

import csv
import re
import statistics
from collections import defaultdict

import click

# Trailing "_<digits>" job index appended to each run name.
JOB_IDX_RE = re.compile(r"_\d+$")

# Values treated as missing data, in addition to an empty string.
NA_VALUES = {"n/a", "na", "nan", "none", "-"}


def experiment_name(run_name: str) -> str:
    """Strip the trailing job index to obtain the experiment key."""
    return JOB_IDX_RE.sub("", run_name)


@click.command()
@click.argument("tsv_path", type=click.Path(exists=True))
@click.option(
    "--best_per_run",
    is_flag=True,
    help="Use each run's best (lowest) FID across seeds before aggregating, "
    "instead of pooling every row.",
)
@click.option(
    "--group_by",
    multiple=True,
    help="Extra TSV column to group by alongside the experiment (repeatable).",
)
def main(tsv_path: str, best_per_run: bool, group_by: tuple[str, ...]):
    # metric -> (experiment, *group_by values) -> run_name -> list of values
    runs: dict[str, dict[tuple[str, ...], dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )

    with open(tsv_path, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        fieldnames = set(reader.fieldnames or [])
        required = {"run_name", "fid", *group_by}
        missing = required - fieldnames
        if missing:
            raise click.ClickException(
                f"TSV is missing required column(s): {', '.join(sorted(missing))}"
            )
        # "fid" always; "fid_noisy" only when present.
        metrics = [m for m in ("fid", "fid_noisy") if m in fieldnames]
        for row in reader:
            for metric in metrics:
                value = row.get(metric)
                if value is None or value.strip().lower() in NA_VALUES | {""}:
                    continue
                key = (experiment_name(row["run_name"]), *(row[c] for c in group_by))
                runs[metric][key][row["run_name"]].append(float(value))

    if not any(runs.values()):
        raise click.ClickException("No data rows found.")

    for metric in metrics:
        if not runs[metric]:
            continue
        # Size the group-by columns to their widest value.
        widths = [
            max(len(c), *(len(k[i + 1]) for k in runs[metric])) + 2
            for i, c in enumerate(group_by)
        ]
        groups = "".join(f"{c:<{w}}" for c, w in zip(group_by, widths))
        header = f"{'experiment':<45}{groups}{'n':>4}{f'{metric} mean':>16}{'std':>10}"
        print(header)
        print("-" * len(header))

        for key in sorted(runs[metric]):
            if best_per_run:
                values = [min(v) for v in runs[metric][key].values()]
            else:
                values = [v for run in runs[metric][key].values() for v in run]
            mean = statistics.mean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            exp, *vals = key
            groups = "".join(f"{v:<{w}}" for v, w in zip(vals, widths))
            print(f"{exp:<45}{groups}{len(values):>4}{mean:>16.4f}{std:>10.4f}")
        print()


if __name__ == "__main__":
    main()
