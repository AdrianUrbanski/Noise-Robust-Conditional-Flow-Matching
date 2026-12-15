"""Gaussian-to-eight-Gaussian toy: when does NR-CFM break, which step makes it work, and
why does it help most at high noise?  (Response document, Appendix D.)

No neural network and no data: the observed velocity v_t and the posterior mean m_t are
exact Gaussian-mixture expressions, and "estimation error" is injected deliberately.
Runs on a laptop in a few minutes:

    python scripts/toy/run_eight_gaussian.py --out_dir outputs/toy_eight_gaussian
    python scripts/toy/run_eight_gaussian.py --quick --no_plots      # smoke run

Experiments (each writes rows to ``results.json``; ``summary.md`` collects the tables):

  noise_sweep   Q1/Q3  sigma sweep: output vs noisy baseline (covariance, off-mode mass,
                       W2), the oracle MMSE tr R_t, and the sqrt(tr R_t) bound.
  phase         Q1     breakdown boundary: off-mode mass vs sigma/d_min over ring radii.
  ablation      Q2     which step: noisy law / ODE to t=1 / bridge extrapolation (no
                       correction) / full NR-CFM / oracle preprocess-then-flow.
  solver        Q2     Euler/Heun/RK4 x steps against an RK4-512 reference.
  cutoff        Q1/Q3  readout cutoff t_c sweep.
  misspec       Q1     assumed sigma != true sigma in the AWGN correction.
  field_error   Q1     smooth additive error eps in the observed velocity, swept over sigma and
                       t_c: the readout amplifies it by ~ t^2 sigma^2/(1-t) (readout_error_gain).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import click
import numpy as np

from scripts.toy.eight_gaussian import (
    RingMixture,
    bridge_extrapolation,
    integrate,
    mode_confidence,
    noisy_sample,
    nr_cfm_readout,
    observed_velocity,
    posterior_cov_trace,
    perturbed_velocity,
    posterior_mean,
    readout_error_gain,
    summarize,
    SmoothField,
)

SEED = 20261024
SIGMAS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
ABLATION_SIGMAS = (0.2, 1.0, 2.0)


class Toy:
    """Shared target, reference samples, and sample sizes for one run."""

    def __init__(self, quick: bool):
        self.mix = RingMixture()
        self.rng = np.random.default_rng(SEED)
        self.n_marg = 20_000 if quick else 100_000  # direct-marginal draws
        self.n_ode = 4_096 if quick else 16_384  # ODE draws from independent Gaussian starts
        self.n_ot = 1_024 if quick else 2_048  # samples entering the exact 2-D W2
        self.quick = quick
        self.ref = self.mix.sample(max(self.n_marg, self.n_ode), self.rng)
        floor_b = self.mix.sample(self.n_ot, self.rng)
        self.w2_floor = summarize(self.mix, floor_b, self.ref, self.n_ot)["w2"]

    def bridge_states(self, sigma: float, t: float, n: int):
        """Draws (Y, G, Y_t) from the observed bridge at time t."""
        y = noisy_sample(self.mix, sigma, n, self.rng)
        g = self.rng.standard_normal((n, 2))
        return y, g, (1.0 - t) * g + t * y

    def metrics(self, samples: np.ndarray) -> dict[str, float]:
        return summarize(self.mix, samples, self.ref, self.n_ot)

    def exact_readout(self, u: np.ndarray, t: float, sigma: float) -> np.ndarray:
        return posterior_mean(self.mix, u, t, sigma)

    def sample_ode(self, sigma: float, t_c: float, steps: int = 50, method: str = "heun", g0=None):
        """Integrate the exact observed ODE from independent Gaussian starts to t_c."""
        g0 = self.rng.standard_normal((self.n_ode, 2)) if g0 is None else g0
        vel = lambda u, t: observed_velocity(self.mix, u, t, sigma)  # noqa: E731
        return integrate(vel, g0, t_c, steps, method), vel


def _round(row: dict) -> dict:
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}


# ------------------------------------------------------------------------------ experiments


def noise_sweep(toy: Toy, t_cs=(0.95, 0.98, 1.0)) -> list[dict]:
    mix, rows = toy.mix, []
    for sigma in SIGMAS:
        y = noisy_sample(mix, sigma, toy.n_marg, toy.rng)
        g = toy.rng.standard_normal((toy.n_marg, 2))
        noisy = toy.metrics(y)
        for t_c in t_cs:
            u = (1.0 - t_c) * g + t_c * y
            out = toy.exact_readout(u, t_c, sigma)
            mmse = float(posterior_cov_trace(mix, u, t_c, sigma).mean())
            m = toy.metrics(out)
            rows.append(_round({
                "sigma": sigma, "t_c": t_c, **m,
                "noisy_w2": noisy["w2"], "noisy_cov_ratio": noisy["cov_ratio"], "noisy_off_mode": noisy["off_mode"],
                "noisy_d_center": noisy["d_center"],
                "mmse": mmse, "w2_bound": float(np.sqrt(mmse)),
                "noise_power": 2.0 * sigma**2, "denoise_gain": 2.0 * sigma**2 / mmse,
                "mode_conf": float(mode_confidence(mix, u, t_c, sigma).mean()),
                "cov_ratio_pred": 1.0 - mmse / mix.cov_trace,
            }))
    return rows


def phase(toy: Toy, t_c: float = 0.98) -> list[dict]:
    rows, sig_grid = [], np.geomspace(0.05, 4.0, 14)
    n = min(toy.n_marg, 20_000)
    for radius in (0.75, 1.0, 1.5, 2.0, 3.0, 4.0):
        mix = RingMixture(radius=radius)
        for sigma in sig_grid:
            y = noisy_sample(mix, sigma, n, toy.rng)
            u = (1.0 - t_c) * toy.rng.standard_normal((n, 2)) + t_c * y
            out = posterior_mean(mix, u, t_c, sigma)
            ref = mix.sample(n, toy.rng)
            m = summarize(mix, out, ref, 1024)
            m_noisy = summarize(mix, y, ref, 1024)
            rows.append(_round({
                "radius": radius, "d_min": mix.d_min, "sigma": float(sigma), "sigma_over_dmin": float(sigma / mix.d_min),
                "off_mode": m["off_mode"], "noisy_off_mode": m_noisy["off_mode"],
                "mode_conf": float(mode_confidence(mix, u, t_c, sigma).mean()),
                "w2": m["w2"], "noisy_w2": m_noisy["w2"], "nc_tv": m["nc_tv"],
            }))
    return rows


def ablation(toy: Toy, t_c: float = 0.98) -> tuple[list[dict], dict]:
    """Q2. Every variant sees the same sigma and the same exact observed field."""
    mix, rows, scatter = toy.mix, [], {}
    for sigma in ABLATION_SIGMAS:
        y = noisy_sample(mix, sigma, toy.n_ode, toy.rng)
        u_tc, vel = toy.sample_ode(sigma, t_c)
        v = vel(u_tc, t_c)
        u_one, _ = toy.sample_ode(sigma, 1.0)  # flow all the way: no readout
        # preprocess-then-flow oracle: exact posterior mean of *real* noisy points, re-bridged (A.4)
        g_fresh = toy.rng.standard_normal((toy.n_ode, 2))
        pre = posterior_mean(mix, (1.0 - t_c) * g_fresh + t_c * y, t_c, sigma)
        variants = {
            "noisy data Y": y,
            "ODE to t=1, no readout": u_one,
            "ODE to t_c, bridge extrapolation": bridge_extrapolation(u_tc, t_c, v),
            "ODE to t_c, NR-CFM readout": nr_cfm_readout(u_tc, t_c, v, sigma),
            "oracle preprocess m_t(Y)": pre,
        }
        for name, samples in variants.items():
            rows.append(_round({"sigma": sigma, "variant": name, **toy.metrics(samples)}))
        scatter[sigma] = {k: samples[:2000] for k, samples in variants.items()}
        rows.append(_round({
            "sigma": sigma, "variant": "constant mean (collapse)",
            "w2": float(np.sqrt(mix.cov_trace)), "cov_ratio": 0.0,
        }))
    return rows, scatter


def solver(toy: Toy, t_c: float = 0.98) -> list[dict]:
    rows = []
    for sigma in ABLATION_SIGMAS:
        g0 = toy.rng.standard_normal((toy.n_ode, 2))

        def readout(method: str, steps: int) -> np.ndarray:
            u, vel = toy.sample_ode(sigma, t_c, steps, method, g0)
            return nr_cfm_readout(u, t_c, vel(u, t_c), sigma)

        ref = readout("rk4", 512)
        for method, evals in (("euler", 1), ("heun", 2), ("rk4", 4)):
            for steps in (4, 8, 16, 32, 50):
                out = readout(method, steps)
                rows.append(_round({
                    "sigma": sigma, "method": method, "steps": steps, "nfe": steps * evals,
                    "rms_vs_ref": float(np.sqrt(((out - ref) ** 2).sum(1).mean())), **toy.metrics(out),
                }))
    return rows


def cutoff(toy: Toy) -> list[dict]:
    rows = []
    for sigma in ABLATION_SIGMAS:
        y = noisy_sample(toy.mix, sigma, toy.n_marg, toy.rng)
        g = toy.rng.standard_normal((toy.n_marg, 2))
        for t_c in (0.3, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.999, 1.0):
            out = toy.exact_readout((1.0 - t_c) * g + t_c * y, t_c, sigma)
            rows.append(_round({"sigma": sigma, "t_c": t_c, **toy.metrics(out)}))
    return rows


def misspec(toy: Toy, t_c: float = 0.98) -> list[dict]:
    """Correct velocity, wrong assumed sigma in t*sigma_hat^2*g_t (B.2)."""
    rows = []
    for sigma in ABLATION_SIGMAS:
        y = noisy_sample(toy.mix, sigma, toy.n_marg, toy.rng)
        u = (1.0 - t_c) * toy.rng.standard_normal((toy.n_marg, 2)) + t_c * y
        v = observed_velocity(toy.mix, u, t_c, sigma)
        for ratio in (0.0, 0.5, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0):
            out = nr_cfm_readout(u, t_c, v, ratio * sigma)
            rows.append(_round({"sigma": sigma, "sigma_ratio": ratio, **toy.metrics(out)}))
    return rows


def field_error(toy: Toy, steps: int = 50) -> list[dict]:
    """Smooth error eps*delta(u) added to the exact v_t; ODE and readout both use the bad field.

    ``rms_shift`` is the RMS distance to the output of the exact field from the same Gaussian
    starts; ``pred_shift`` = eps * readout_error_gain is the linearised prediction.
    """
    rows, field = [], SmoothField()
    for sigma in ABLATION_SIGMAS:
        exact = lambda u, t, s_=sigma: observed_velocity(toy.mix, u, t, s_)  # noqa: E731
        for t_c in (0.9, 0.95, 0.98, 0.995):
            g0 = toy.rng.standard_normal((toy.n_ode, 2))
            u0 = integrate(exact, g0, t_c, steps, "heun")
            out0 = nr_cfm_readout(u0, t_c, exact(u0, t_c), sigma)
            rms_v = float(np.sqrt((exact(u0, t_c) ** 2).sum(1).mean()))
            for eps in (0.0, 0.001, 0.003, 0.01, 0.03):
                vel = perturbed_velocity(exact, field, eps)
                u = integrate(vel, g0, t_c, steps, "heun")
                out = nr_cfm_readout(u, t_c, vel(u, t_c), sigma)
                gain = readout_error_gain(t_c, sigma)
                rows.append(_round({
                    "sigma": sigma, "t_c": t_c, "eps": eps, "rel_err": eps / rms_v, "gain": gain,
                    "pred_shift": eps * gain, "rms_shift": float(np.sqrt(((out - out0) ** 2).sum(1).mean())),
                    **toy.metrics(out),
                }))
    return rows


# ------------------------------------------------------------------------------ reporting


def md_table(rows: list[dict], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(f"{r[c]:g}" if isinstance(r.get(c), float) else str(r.get(c, "")) for c in cols) + " |\n" for r in rows)
    return head + body


def phase_threshold(rows: list[dict], level: float = 0.10) -> list[dict]:
    """sigma at which the off-mode mass first exceeds ``level``, per ring radius (log-interp)."""
    out = []
    for radius in sorted({r["radius"] for r in rows}):
        pts = sorted((r["sigma"], r["off_mode"], r["d_min"]) for r in rows if r["radius"] == radius)
        star = next((s for s, o, _ in pts if o > level), None)
        if star is not None:
            i = [s for s, _, _ in pts].index(star)
            if i > 0:
                (s0, o0, _), (s1, o1, _) = pts[i - 1], pts[i]
                star = float(np.exp(np.log(s0) + (level - o0) / (o1 - o0) * (np.log(s1) - np.log(s0))))
        out.append(_round({"radius": radius, "d_min": pts[0][2], "sigma_star": star,
                           "sigma_star_over_dmin": None if star is None else star / pts[0][2]}))
    return out


def write_summary(path: Path, res: dict) -> None:
    sw98 = [r for r in res["noise_sweep"] if r["t_c"] == 0.98]
    abl = res["ablation"]
    parts = [
        f"# Gaussian-to-eight-Gaussian toy\n\nW2 floor (mode-balanced target vs independent target, n_ot samples): {res['w2_floor']:.4f}. "
        "W2 values near this floor are not distinguishable from zero.\n",
        "## Noise sweep, t_c = 0.98\n" + md_table(sw98, [
            "sigma", "cov_ratio", "cov_ratio_pred", "off_mode", "noisy_off_mode", "d_center", "w2", "noisy_w2",
            "w2_bound", "mmse", "denoise_gain", "mode_conf"]),
        "## Breakdown threshold (off-mode mass > 10%)\n" + md_table(res["phase_threshold"], list(res["phase_threshold"][0])),
    ]
    for sigma in ABLATION_SIGMAS:
        parts.append(f"## Ablation, sigma = {sigma}\n" + md_table(
            [r for r in abl if r["sigma"] == sigma], ["variant", "cov_ratio", "off_mode", "d_center", "w2", "sliced_w2"]))
    parts.append("## Solver (rms vs RK4-512), sigma = 1\n" + md_table(
        [r for r in res["solver"] if r["sigma"] == 1.0], ["method", "steps", "nfe", "rms_vs_ref", "w2"]))
    parts.append("## Cutoff\n" + md_table(res["cutoff"], ["sigma", "t_c", "cov_ratio", "off_mode", "w2"]))
    parts.append("## Misspecified sigma\n" + md_table(res["misspec"], ["sigma", "sigma_ratio", "cov_ratio", "off_mode", "w2"]))
    parts.append("## Velocity-field error (smooth, eps in absolute velocity units)\n" + md_table(
        res["field_error"], ["sigma", "t_c", "eps", "rel_err", "gain", "pred_shift", "rms_shift", "cov_ratio", "off_mode", "w2"]))
    path.write_text("\n\n".join(parts) + "\n")


# ------------------------------------------------------------------------------ plots

COLORS = {"noisy": "#999999", "nr": "#0072B2", "bound": "#D55E00", "alt": "#009E73", "clean": "#000000"}


def make_plots(toy: Toy, res: dict, scatter: dict, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mix = toy.mix
    sw = [r for r in res["noise_sweep"] if r["t_c"] == 0.98]
    sig = [r["sigma"] for r in sw]

    # Fig 1: noise sweep (Q1 + Q3)
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    ax[0].plot(sig, [r["cov_ratio"] for r in sw], "o-", c=COLORS["nr"], label="NR-CFM output")
    ax[0].plot(sig, [r["noisy_cov_ratio"] for r in sw], "o-", c=COLORS["noisy"], label="noisy baseline")
    ax[0].axhline(1, c=COLORS["clean"], ls=":", lw=1)
    ax[0].set(title="covariance trace / clean", ylabel="ratio")
    ax[1].plot(sig, [r["off_mode"] for r in sw], "o-", c=COLORS["nr"], label="NR-CFM output")
    ax[1].plot(sig, [r["noisy_off_mode"] for r in sw], "o-", c=COLORS["noisy"], label="noisy baseline")
    ax[1].set(title="off-mode mass (> 3 tau from centers)", ylabel="fraction")
    ax[2].plot(sig, [r["noisy_w2"] for r in sw], "o-", c=COLORS["noisy"], label="noisy baseline")
    ax[2].plot(sig, [r["w2"] for r in sw], "o-", c=COLORS["nr"], label="NR-CFM output")
    ax[2].plot(sig, [r["w2_bound"] for r in sw], "s--", c=COLORS["bound"], label=r"$\sqrt{\mathrm{tr}\,R_t}$ bound")
    ax[2].axhline(np.sqrt(mix.cov_trace), c=COLORS["clean"], ls=":", lw=1, label="collapse to mean")
    ax[2].axhline(res["w2_floor"], c=COLORS["clean"], ls="--", lw=1, alpha=0.5, label="finite-sample floor")
    ax[2].set(title=r"$W_2$ to clean target", yscale="log")
    ax[3].plot(sig, [r["denoise_gain"] for r in sw], "o-", c=COLORS["alt"])
    ax[3].set(title=r"noise removed: $d\sigma^2/\mathrm{MMSE}$", yscale="log")
    for a in ax:
        a.set_xscale("log"); a.set_xlabel(r"observation noise $\sigma$"); a.grid(alpha=0.25)
    for a in (ax[0], ax[1], ax[2]):
        a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out_dir / "fig1_noise_sweep.png", dpi=160); plt.close(fig)

    # Fig 2: ablation scatter (Q2)
    names = list(next(iter(scatter.values())))
    fig, axes = plt.subplots(len(scatter), len(names), figsize=(3.0 * len(names), 3.0 * len(scatter)))
    for i, sigma in enumerate(scatter):
        for j, name in enumerate(names):
            a = axes[i, j]
            s = scatter[sigma][name]
            a.scatter(*s.T, s=1.5, alpha=0.4, c=COLORS["nr"] if "NR-CFM" in name or "oracle" in name else COLORS["noisy"])
            a.scatter(*mix.centers.T, marker="+", c="r", s=20)
            a.set(xlim=(-4, 4), ylim=(-4, 4), aspect="equal", xticks=[], yticks=[])
            if i == 0: a.set_title(name, fontsize=8)
            if j == 0: a.set_ylabel(rf"$\sigma$={sigma}")
    fig.tight_layout(); fig.savefig(out_dir / "fig2_ablation_scatter.png", dpi=140); plt.close(fig)

    # Fig 3: ablation W2 bars (Q2)
    abl = res["ablation"]
    variants = [v for v in dict.fromkeys(r["variant"] for r in abl)]
    fig, ax = plt.subplots(figsize=(9, 3.8)); width = 0.8 / len(ABLATION_SIGMAS)
    for i, sigma in enumerate(ABLATION_SIGMAS):
        vals = [next(r["w2"] for r in abl if r["sigma"] == sigma and r["variant"] == v) for v in variants]
        ax.bar(np.arange(len(variants)) + i * width, vals, width, label=rf"$\sigma$={sigma}")
    ax.set_xticks(np.arange(len(variants)) + width); ax.set_xticklabels(variants, rotation=20, ha="right", fontsize=7)
    ax.set(ylabel=r"$W_2$ to clean target", yscale="log"); ax.legend(); ax.grid(alpha=0.25, axis="y")
    fig.tight_layout(); fig.savefig(out_dir / "fig3_ablation_w2.png", dpi=160); plt.close(fig)

    # Fig 4: breakdown boundary collapse (Q1)
    ph = res["phase"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for radius in sorted({r["radius"] for r in ph}):
        pts = [r for r in ph if r["radius"] == radius]
        ax[0].plot([r["sigma_over_dmin"] for r in pts], [r["off_mode"] for r in pts], "o-", ms=3, label=f"radius {radius}")
        ax[1].plot([r["sigma_over_dmin"] for r in pts], [r["mode_conf"] for r in pts], "o-", ms=3)
    ax[0].set(ylabel="off-mode mass"); ax[1].set(ylabel=r"mean $\max_k P(k\mid Y_t)$")
    for a in ax:
        a.set_xscale("log"); a.set_xlabel(r"$\sigma / d_{\min}$"); a.grid(alpha=0.25)
    ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(out_dir / "fig4_breakdown_boundary.png", dpi=160); plt.close(fig)

    # Fig 5: estimation/specification failure modes (Q1)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for sigma in ABLATION_SIGMAS:
        c = [r for r in res["cutoff"] if r["sigma"] == sigma]
        ax[0].plot([r["t_c"] for r in c], [r["w2"] for r in c], "o-", ms=3, label=rf"$\sigma$={sigma}")
        m = [r for r in res["misspec"] if r["sigma"] == sigma]
        ax[1].plot([r["sigma_ratio"] for r in m], [r["w2"] for r in m], "o-", ms=3)
        for t_c, ls in ((0.98, "-"), (0.9, "--")):
            f = [r for r in res["field_error"] if r["sigma"] == sigma and r["t_c"] == t_c and r["eps"] > 0]
            ax[2].plot([r["eps"] for r in f], [r["rms_shift"] for r in f], ls, marker="o", ms=3, c=ax[0].lines[-1].get_color())
    ax[0].set(xlabel=r"cutoff $t_c$", title=r"$W_2$ vs cutoff"); ax[0].legend(fontsize=7)
    ax[1].set(xlabel=r"assumed / true $\sigma$", title=r"$W_2$ vs misspecified $\sigma$")
    ax[2].set(xlabel=r"velocity error $\epsilon$", title="output shift (solid $t_c$=0.98, dashed 0.9)", xscale="log")
    for a in ax:
        a.set_yscale("log"); a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(out_dir / "fig5_failure_modes.png", dpi=160); plt.close(fig)


@click.command()
@click.option("--out_dir", type=click.Path(path_type=Path), default=Path("outputs/toy_eight_gaussian"))
@click.option("--quick", is_flag=True, help="Smaller sample sizes (smoke test).")
@click.option("--no_plots", is_flag=True)
def main(out_dir: Path, quick: bool, no_plots: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    toy = Toy(quick)
    res: dict = {"seed": SEED, "w2_floor": toy.w2_floor}
    scatter: dict = {}
    steps = [
        ("noise_sweep", lambda: noise_sweep(toy)),
        ("phase", lambda: phase(toy)),
        ("solver", lambda: solver(toy)),
        ("cutoff", lambda: cutoff(toy)),
        ("misspec", lambda: misspec(toy)),
        ("field_error", lambda: field_error(toy)),
    ]
    res["ablation"], scatter = ablation(toy)
    for name, fn in steps:
        t0 = time.time()
        res[name] = fn()
        print(f"{name}: {len(res[name])} rows in {time.time() - t0:.1f}s")
    res["phase_threshold"] = phase_threshold(res["phase"])
    (out_dir / "results.json").write_text(json.dumps(res, indent=1))
    write_summary(out_dir / "summary.md", res)
    if not no_plots:
        try:
            make_plots(toy, res, scatter, out_dir)
        except ImportError:
            print("matplotlib not installed; skipped plots (results.json / summary.md were written)")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
