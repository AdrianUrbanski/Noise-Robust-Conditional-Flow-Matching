# Noise-Robust Conditional Flow Matching

Code for **Noise-Robust Conditional Flow Matching: Posterior-Mean Generation from Noisy Datasets**
by Adrian Urbański\*, Gabriel della Maggiora\* and Artur Yakimovich (\*equal contribution).

[Project page](https://adrianurbanski.github.io/Noise-Robust-Conditional-Flow-Matching/) ·
[Generated samples](https://adrianurbanski.github.io/Noise-Robust-Conditional-Flow-Matching/samples.html) ·
[Preprint on arXiv](https://arxiv.org/abs/2608.00064)

![Noisy training images next to NR-CFM samples](docs/images/figures/main_figure.jpg)

NR-CFM is a generative model that learns from one corrupted observation per image, given the noise
model. It works in two steps:

1. **Stage 1** trains a conditional flow matching model on the noisy images.
2. At sampling time, the flow is followed up to a cutoff time, and a **correction** maps that state to
   the posterior mean of the clean image. For additive white Gaussian noise (AWGN) the correction has a
   closed form. For other Gaussian noise, **stage 2** learns it with the stage-1 network frozen.

## Installation

Requires Python 3.12 and NVIDIA GPUs. The paper's models were trained on 2–4 A100s.

```bash
git clone https://github.com/AdrianUrbanski/Noise-Robust-Conditional-Flow-Matching.git
cd Noise-Robust-Conditional-Flow-Matching
pip install -e .              # add extras with e.g. ".[mri,lsun]"
```

Use an editable install (`-e`) and run all commands from the repository root. If `fiddle` fails to
install because `libcst` needs a Rust compiler, run `conda install -c conda-forge libcst` first.

## Data

Images are read from zip files of PNG or JPEG images; the folder layout inside a zip does not matter.
All paths are relative to the repository root.

| Dataset | Training zip | Test zip (FID reference) |
|---|---|---|
| CIFAR-10 | `data/cifar_10/cifar10-32x32.zip` | raw `test_batch` file |
| LSUN Bedroom | `data/lsun_bedroom/lsun_bedroom_train.zip` | `data/lsun_bedroom/lsun_bedroom_test.zip` |
| FFHQ | `data/ffhq/train.zip` | `data/ffhq/test.zip` |
| CelebA-HQ | `data/celeba_hq/celeba_hq-64x64.zip`, `celeba_hq-32x32.zip` | – |
| fastMRI | see the [MRI guide](src/config/mri/README.md) | |

### CIFAR-10

The 50,000 training images at 32×32. torchvision also downloads the raw test batch used for the test
statistics, into `data/cifar_10/cifar-10-batches-py/`.

```python
import io, pathlib, zipfile
from torchvision.datasets import CIFAR10

pathlib.Path("data/cifar_10").mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile("data/cifar_10/cifar10-32x32.zip", "w") as zf:
    for i, (image, _) in enumerate(CIFAR10("data/cifar_10", train=True, download=True)):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        zf.writestr(f"{i:05d}.png", buffer.getvalue())
```

### LSUN Bedroom

```bash
pip install -e ".[lsun]"
python scripts/utilities/download_lsun.py
```

The script downloads the bedroom training set (about 3 million images at 256×256) as an LMDB from
Hugging Face, resizes the images to 128×128, and writes a random 99:1 split (seed 42) as
`lsun_bedroom_train.zip` and `lsun_bedroom_test.zip`.

### FFHQ

Following NR-GAN, the first 60,000 images are the training set and the last 10,000 the test set, at
128×128. Download `thumbnails128x128/` from the
[FFHQ repository](https://github.com/NVlabs/ffhq-dataset) (images `00000.png` to `69999.png`), then:

```python
import pathlib, zipfile

source = pathlib.Path("thumbnails128x128")  # adjust to where you downloaded it
images = sorted(source.rglob("*.png"), key=lambda path: int(path.stem))
assert len(images) == 70_000
pathlib.Path("data/ffhq").mkdir(parents=True, exist_ok=True)
for name, split in (("train", images[:60_000]), ("test", images[60_000:])):
    with zipfile.ZipFile(f"data/ffhq/{name}.zip", "w") as zf:
        for path in split:
            zf.write(path, path.name)
```

### CelebA-HQ

As in Ambient Diffusion, all 30,000 CelebA-HQ images, downsampled with `dataset_tool.py` from
[NVlabs/edm](https://github.com/NVlabs/edm) (not included here, because of its license). Get the
CelebA-HQ images at any resolution of at least 64×64 (for example the `CelebA-HQ-img/` folder of
[CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ)), then, in a clone of the EDM
repository:

```bash
python dataset_tool.py --source=<CelebA-HQ image folder> \
    --dest=<this repository>/data/celeba_hq/celeba_hq-64x64.zip --resolution=64x64
# Only for the perturbation-range ablation (Appendix D):
python dataset_tool.py --source=<CelebA-HQ image folder> \
    --dest=<this repository>/data/celeba_hq/celeba_hq-32x32.zip --resolution=32x32
```

The extra `dataset.json` that the tool writes into the zip is ignored.

### FID statistics

Training computes FID, so **register the reference statistics before you start**. They are stored in
clean-fid's package folder under the names below, which the configs refer to.

```bash
S=scripts/evaluation/compute_fid_stats.py

# CIFAR-10: clean training and test images, and the noisy training images of every setting
python $S cifar10 data/cifar_10/cifar10-32x32.zip
python $S cifar10_test data/cifar_10/cifar-10-batches-py/test_batch --cifar-batch
python scripts/evaluation/compute_fid_stats_from_configs.py src/config/cifar_10/stage1 cifar10

# LSUN Bedroom: 50,000 random images of the large training set suffice
python $S lsun_bedroom data/lsun_bedroom/lsun_bedroom_train.zip --max_samples 50000
python $S lsun_test data/lsun_bedroom/lsun_bedroom_test.zip
python $S lsun_bedroom_awgn --corruption_config src/config/lsun/awgn.py --max_samples 50000
for c in src/config/lsun/stage1/*.py; do
    python $S lsun_bedroom_$(basename $c .py) --corruption_config $c --max_samples 50000
done

# FFHQ
python $S ffhq data/ffhq/train.zip
python $S ffhq_test data/ffhq/test.zip
python $S ffhq_awgn --corruption_config src/config/ffhq/awgn.py
python scripts/evaluation/compute_fid_stats_from_configs.py src/config/ffhq/stage1 ffhq

# CelebA-HQ (the 32×32 statistics only for the perturbation-range ablation)
python $S celeba_hq_64 data/celeba_hq/celeba_hq-64x64.zip
python $S celeba_hq_32 data/celeba_hq/celeba_hq-32x32.zip
python $S celeba_hq_32_awgn_variable --corruption_config src/config/celeba_hq/stage1/awgn_variable.py
```

The reported results use the test statistics (`cifar10_test`, `lsun_test`, `ffhq_test`) for the
NR-GAN comparison and the training statistics (`cifar10`, `celeba_hq_64`) for the Ambient Diffusion
comparison. The other statistics are only used to monitor training.

## Quick start

**AWGN** needs only stage 1. For example, CIFAR-10 with σ = 0.2 (setting A):

```bash
python scripts/train_model.py src/config/cifar_10/awgn_analytic.py
python scripts/evaluation/compute_fid.py <run_name> cifar10_test --num_images 10000 --solver dopri5
```

**Other noise** needs both stages. For example, brown Gaussian noise (setting G):

```bash
python scripts/train_model.py src/config/cifar_10/stage1/brown.py
# Set _PRIMARY_RUN_NAME in src/config/cifar_10/stage2/brown.py to the stage-1 run name, then:
python scripts/train_model.py src/config/cifar_10/stage2/brown.py
python scripts/evaluation/compute_fid.py <stage2_run_name> cifar10_test --num_images 10000 --solver dopri5
```

Good to know:

- Each run saves its checkpoints and config to `logs/<run_name>/`. The run name is the config's name plus
  the Slurm job ID or a timestamp.
- Training uses all visible GPUs, and **batch sizes are per GPU**. To match our results, use the number of
  GPUs in the paper (four, or two for fastMRI).
- Keep the stage-1 run directory: stage 2 and its evaluation load from it.
- Resume a run with `python scripts/train_model.py --resume_run_name <run_name>`.
- Add `--wandb` to log to Weights & Biases. `WANDB_ENTITY` and `WANDB_PROJECT` set where.

## Reproducing the paper

We do not release trained checkpoints.

### NR-GAN comparison

Stage-1 and stage-2 configs share a file name, in `src/config/<dataset>/stage1/` and `stage2/`:

| Setting | Noise | Config file | Datasets |
|---|---|---|---|
| A | Additive, fixed σ | *see below* | CIFAR-10, LSUN, FFHQ |
| B | Additive, variable σ | `awgn_variable.py` | CIFAR-10, LSUN |
| C | Local, fixed patch | `local_gaussian.py` | CIFAR-10 |
| D | Local, variable patch | `local_gaussian_variable.py` | CIFAR-10 |
| G | Brown | `brown.py` | CIFAR-10, LSUN |
| H | Additive + brown | `additive_brown.py` | CIFAR-10 |
| I | Multiplicative, fixed σ | `multiplicative_gaussian.py` | CIFAR-10, LSUN, FFHQ |
| J | Multiplicative, variable σ | `multiplicative_gaussian_variable.py` | CIFAR-10 |
| K | Additive + multiplicative, low additive | `additive_multiplicative_gaussian_low_additive.py` | CIFAR-10 |
| L | Additive + multiplicative, high additive | `additive_multiplicative_gaussian_high_additive.py` (CIFAR-10), `additive_multiplicative_gaussian.py` (LSUN) | CIFAR-10, LSUN |

Setting A has no stage 2. On CIFAR-10, use `awgn_analytic.py` as in the quick start. On LSUN and FFHQ,
train with `awgn.py` and pass `awgn_analytic.py` to the evaluation, which adds the correction:

```bash
python scripts/train_model.py src/config/lsun/awgn.py
python scripts/evaluation/compute_fid.py <run_name> lsun_test --config_file src/config/lsun/awgn_analytic.py \
    --num_images 10000 --dataset_res 128 --solver dopri5
```

All settings use 10,000 samples, test-set statistics and a cutoff of 0.95 (the default). For LSUN and
FFHQ, add `--dataset_res 128`.

### Ambient Diffusion comparison

The configs are `src/config/{cifar_10,celeba_hq}/awgn/awgn_{0_05,0_1,0_2}.py`, and `clean_adm_small.py`
for clean data. FID uses 50,000 samples, training-set statistics and a cutoff of 0.98, and is averaged
over three seeds:

```bash
python scripts/train_model.py src/config/cifar_10/awgn/awgn_0_2.py
for seed in 0 50000 100000; do
    python scripts/evaluation/compute_fid.py <run_name> cifar10 --solver dopri5 --t_cutoff 0.98 --seed $seed
done
```

For CelebA-HQ, use `celeba_hq_64 --dataset_res 64`. Omit `--t_cutoff` for the clean models.

### fastMRI

See the [MRI guide](src/config/mri/README.md).

### Baselines and ablations

| Experiment | Where |
|---|---|
| Denoiser baselines (Noisier2Noise, Noise2Self, SCSI) | `src/config/cifar_10/baselines/` |
| Sampling cutoff and readout noise level σ′ (AWGN) | `scripts/sweeps/sigma_prime_sweep.py`, `scripts/sweeps/sigma_prime_report.py` |
| Sampling cutoff of the learned correction | `src/config/cifar_10/stage2_tcut/` |
| Diversity metrics | `scripts/evaluation/compute_diversity.py`, `scripts/evaluation/compile_diversity_table.py` |
| Solver and sampling cost | `scripts/evaluation/solver_ablation.py` |
| Perturbation range (δ, κ) | `src/config/celeba_hq/sweeps/awgn_variable_delta_kappa.py` |
| Direct regression objective | `src/config/cifar_10/stage2_direct/` |
| Signal-dependent covariance proxy | `src/config/lsun/stage2/ablations/` |
| Eight-Gaussians toy example (no GPU or data needed) | `scripts/toy/run_eight_gaussian.py` |

Run the δ/κ sweep with `scripts/sweeps/run_training_sweep.py`; it needs the stage-1 run of
`src/config/celeba_hq/stage1/awgn_variable.py`.

## Repository structure

```
src/config/     experiment configs, in Python (Fiddle)
src/models/     flow matching models, corrections, baselines and network architectures
src/datasets/   data loading and noise models (corruption_modes.py)
src/callbacks/  FID, image logging and other training callbacks
scripts/        training, evaluation, sampling and sweeps
docs/           project page
```

## Citation

```bibtex
@article{urbanski2026noiserobust,
  title   = {Noise-Robust Conditional Flow Matching: Generating Clean Samples from Noisy Datasets},
  author  = {Urba{\'n}ski, Adrian and della Maggiora, Gabriel and Yakimovich, Artur},
  journal = {arXiv preprint arXiv:2608.00064},
  year    = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE); see also the
[third-party notices](THIRD_PARTY_NOTICES.md). Sample images from the datasets, including those in
`docs/`, remain under their datasets' terms.
