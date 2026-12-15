"""Sample-based fidelity/diversity metrics on feature embeddings.

Everything takes (N, D) feature matrices (here: clean-fid InceptionV3 pool3, the
same features the FID numbers use) and a reference set. Distances are Euclidean in
feature space and computed in chunks, so 25k x 25k x 2048 fits on one GPU.

Metrics:
    * improved precision/recall -- Kynkaanniemi et al. 2019
    * density/coverage          -- Naeem et al. 2020
    * energy score              -- Gneiting & Raftery 2007
    * SCRPS                     -- Bolin & Wallin 2023, with the Euclidean norm as
                                   in the energy score (multivariate extension)

Energy score and SCRPS are *per-observation* proper scores of the predictive
distribution F, represented by the sample set X, evaluated at each reference
point y and averaged. With beta = E||X - X'|| (the sample spread):

    ES(F, y)    = E||X - y|| - beta / 2
    SCRPS(F, y) = E||X - y|| / beta + log(beta) / 2

Both are negatively oriented (lower is better). ES rewards calibration but is
dominated by location error; SCRPS divides out the scale so it is sensitive to
over-/under-dispersion, which is what posterior-mean contraction would cause.
"""

import torch


def _cdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.cdist(a, b)


def kth_nn_radii(feats: torch.Tensor, k: int, chunk: int = 1024) -> torch.Tensor:
    """Distance from each row to its k-th nearest *other* row."""
    n = feats.shape[0]
    radii = torch.empty(n, device=feats.device)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        d = _cdist(feats[start:stop], feats)
        d[torch.arange(stop - start, device=d.device), torch.arange(start, stop, device=d.device)] = float("inf")
        radii[start:stop] = d.kthvalue(k, dim=1).values
    return radii


def prdc(fake: torch.Tensor, real: torch.Tensor, k: int, chunk: int = 1024) -> dict[str, float]:
    """Precision, recall, density, coverage of ``fake`` against ``real``.

    precision: fraction of fake inside the union of real k-NN balls.
    recall:    fraction of real inside the union of fake k-NN balls.
    density:   mean number of real balls containing a fake sample, / k (can exceed 1).
    coverage:  fraction of real balls containing at least one fake sample.
    """
    real_r = kth_nn_radii(real, k, chunk)
    fake_r = kth_nn_radii(fake, k, chunk)

    n_fake, n_real = fake.shape[0], real.shape[0]
    in_real = 0                                          # precision numerator
    density_sum = 0                                      # density numerator
    real_in_fake = torch.zeros(n_real, dtype=torch.bool, device=real.device)
    real_nearest_fake = torch.full((n_real,), float("inf"), device=real.device)

    # One pass over fake chunks: each (chunk, n_real) distance block feeds all four metrics.
    for start in range(0, n_fake, chunk):
        f = fake[start:start + chunk]
        d = _cdist(f, real)
        inside = d <= real_r.unsqueeze(0)
        in_real += int(inside.any(dim=1).sum())
        density_sum += int(inside.sum())
        real_in_fake |= (d <= fake_r[start:start + chunk].unsqueeze(1)).any(dim=0)
        real_nearest_fake = torch.minimum(real_nearest_fake, d.min(dim=0).values)

    return {
        "precision": in_real / n_fake,
        "recall": real_in_fake.float().mean().item(),
        "density": density_sum / (k * n_fake),
        "coverage": (real_nearest_fake <= real_r).float().mean().item(),
    }


def mean_pairwise_distance(x: torch.Tensor, chunk: int = 1024) -> float:
    """beta = E||X - X'|| over distinct pairs (diagonal excluded)."""
    n = x.shape[0]
    total = 0.0
    for start in range(0, n, chunk):
        d = _cdist(x[start:start + chunk], x)
        total += d.double().sum().item()  # self-distances are ~0, so the diagonal adds nothing
    return total / (n * (n - 1))


def energy_score_and_scrps(samples: torch.Tensor, obs: torch.Tensor, chunk: int = 1024) -> dict[str, float]:
    """Mean energy score and SCRPS of the sample set ``samples`` over observations ``obs``."""
    beta = mean_pairwise_distance(samples, chunk)
    cross = 0.0                                          # sum over y of E||X - y||
    for start in range(0, obs.shape[0], chunk):
        cross += _cdist(obs[start:start + chunk], samples).double().mean(dim=1).sum().item()
    cross /= obs.shape[0]                                # mean over y of E||X - y||

    return {
        "energy_score": cross - 0.5 * beta,
        "scrps": cross / beta + 0.5 * torch.log(torch.tensor(beta)).item(),
        "mean_cross_dist": cross,
        "mean_pairwise_dist": beta,
    }


def diversity_report(fake: torch.Tensor, real: torch.Tensor, k: int = 5, chunk: int = 1024) -> dict[str, float]:
    """All metrics for sample set ``fake`` against reference set ``real``."""
    return {**prdc(fake, real, k, chunk), **energy_score_and_scrps(fake, real, chunk)}
