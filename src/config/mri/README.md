# fastMRI single-coil knee reconstruction

This guide reproduces the fastMRI experiment of the paper (Section 6 and the appendix on implementation
details, subsection "fastMRI Single-Coil Knee Reconstruction"). It covers the data preparation,
the stage-1 velocity network, the offline covariance calibration, the stage-2 correction, model
selection and the evaluation on the official validation set. The reported model is the **stage-2
checkpoint at step 120k with EMA weights, sampled with dopri5 at tolerance $10^{-4}$**. Data,
fitted covariance files and trained weights are not included in this repository.

Notation follows the paper: $v_\theta$ is the velocity network, $g_\theta$ its score estimate,
$s_\phi=A_\phi\odot\operatorname{sg}[g_\theta]+r_\phi$ the learned correction, $c$ the zero-filled
condition and $t_{\rm cut}=0.95$ the sampling cutoff.

## 1. Measurements, masks and normalization

Let $K_i$ be the native fully sampled complex k-space of slice $i$, $F$ a centered orthonormal
two-dimensional Fourier transform, and $C$ a central $320\times320$ image crop. Form

$$
y_i^{\rm raw} = C F^{-1}K_i,\qquad z_{i,m}^{\rm raw}=F^{-1}\bigl(M_m F y_i^{\rm raw}\bigr).
$$

The crop is in **image space before retrospective masking**, so both the noisy target and the
zero-filled (ZF) condition are $320\times320$. Masks follow fastMRI's random column construction: with
$N=320$ columns and $n_c=\operatorname{round}(Nf_R)$ always-sampled center columns, every other column is
sampled with probability $(N/R-n_c)/(N-n_c)$, so the acceleration $R$ is an expectation. The
implementation uses NumPy `RandomState`; the fastMRI package is not needed.

| Acceleration | Center fraction | Used for |
| --- | --- | --- |
| 4x | 0.08 | training, model selection |
| 6x | 0.06 (assumed) | evaluation only (not seen in training) |
| 8x | 0.04 | training, model selection, evaluation |

During training every access draws $R\in\{4,8\}$ and a fresh mask; on held-out slices the masks are
deterministic. Target and condition share one scale:

$$
a_{i,m}=\max\left(\operatorname{pct}_{99}|z^{\rm raw}_{i,m}|,10^{-12}\right),\qquad
y_{i,m}=y^{\rm raw}_i/a_{i,m},\qquad c_{i,m}=z^{\rm raw}_{i,m}/a_{i,m}.
$$

Complex values become two real channels, $[\Re,\Im]$. There is no mean subtraction, clipping or
magnitude-only training. The fully sampled target $y$ **contains acquisition noise**; no clean
reference exists.

The 973 volumes of the fastMRI single-coil knee training set are split per volume into 918 training
volumes (32,766 slices) and 55 held-out volumes (1,976 slices), used only for model selection. The
reported metrics use the 199 volumes of the official validation set.

## 2. Stage 1: conditional velocity network

For $d=2\cdot320^2$, draw $x_0\sim\mathcal N(0,I_d)$ and $t\sim U[0,1]$, and form
$y_t=(1-t)x_0+ty$. The network receives the four channels $[y_t,c]$ and predicts the two velocity
channels $v_\theta(y_t,t,c)$. It is trained with the weighted objective of the paper,

$$
\mathcal L_{\rm obs}^{w}=\mathbb E\left[\frac{w(x_0,y)}{d}\bigl\|v_\theta(y_t,t,c)-(y-x_0)\bigr\|^2\right],
\qquad w(x_0,y)=\exp\left(-\frac{\|y-x_0\|}{\sqrt d}\right),
$$

implemented by `use_weight=True` in `src/config/mri/stage1.py` (the loss also adds a negligible
constant of $10^{-10}$ per component). The EMA weights at the final step (300k, decay 0.9999) are
frozen and used by everything downstream.

## 3. Offline covariance calibration

Training $s_\phi$ needs a noise covariance $S_i$ for every training slice. It is estimated once per
slice, from the fully sampled acquisition only, in the three steps of the paper's appendix. The
result is an **effective correction covariance**, not the physical scanner covariance.

**Step 1: noise model from the k-space corners.** The noise level and the autocorrelation of
neighboring k-space samples are estimated from the four $32\times32$ corner blocks of the acquired
k-space region (`src/datasets/mri_covariance.py`, `src/datasets/mri_noise.py`). This gives a noise
variance map of the native image.

**Step 2: denoised reference.** A noise-aware non-local means filter runs on the **native complex
image before cropping**, with the same real weights for both channels: patch size $5\times5$, search
window $11\times11$, filtering strength $0.5$. Patch distances are judged relative to the distance
expected from noise alone under the Step-1 variance map. The result is cropped to $320\times320$ and
serves as a surrogate $\widetilde x_1^{\rm raw}$ for the clean image
(`src/datasets/mri_full_reference_proxy.py`).

**Step 3: calibrated covariance.** For each slice, two masks per acceleration (seeded) and eight
prior draws per mask give 32 calibration states. Each state is built directly on the observed bridge
at $t_{\rm cut}$, so no ODE is integrated:

$$
y_{t,j}=(1-t_{\rm cut})x_{0,j}+t_{\rm cut}\,y_j,\qquad
\widehat y_{1,j}=y_{t,j}+(1-t_{\rm cut})v_\theta(y_{t,j},t_{\rm cut},c_j),\qquad
g_j=g_\theta(y_{t,j},t_{\rm cut},c_j).
$$

The covariance is modeled as stationary, $S_j=F^{-1}\operatorname{diag}(P)F/a_j^2$ (in real-channel
form), with one nonnegative spectrum $P$ per slice in raw units. Requiring the corrected endpoint
$\widehat y_{1,j}+t_{\rm cut}S_jg_j$ to match the surrogate decouples per frequency, with
$e_j=F(\widetilde x_1^{\rm raw}-a_j\widehat y_{1,j})$ and $d_j=\tfrac{t_{\rm cut}}{a_j}Fg_j$:

$$
P(\nu)=\left[\frac{\sum_{\nu'\in\mathcal N_5(\nu)}\sum_j\Re\bigl(\overline{d_j(\nu')}e_j(\nu')\bigr)}
{\sum_{\nu'\in\mathcal N_5(\nu)}\sum_j|d_j(\nu')|^2}\right]_+,
$$

pooled over a circular $5\times5$ frequency neighborhood, with $P=0$ where the denominator vanishes.
Sums are accumulated in float64; the stored spectrum is float32, 400 KiB per slice.

**Using the spectrum.** One spectrum is stored per slice and reused for every mask drawn during
training; only the scale $a$ changes. A matched noise draw is

$$
S^{1/2}\eta=\frac1a F^{-1}\left(\sqrt P\odot(\eta_R+\mathrm i\eta_I)\right),\qquad \eta_R,\eta_I\sim\mathcal N(0,I),
$$

stacked as real and imaginary channels, with no extra factor of 2. Every pixel then has variance
$\operatorname{mean}(P)/a^2$ per channel. Covariance fitting never runs inside training workers. Each
cache record stores the slice geometry, the source file, the stage-1 checkpoint and the calibration
settings, and training refuses records that do not match.

## 4. Stage 2: learned correction

A new auxiliary network is trained with the velocity network frozen, only at $t=t_{\rm cut}=0.95$,
since the correction is applied only there. With $\log\delta\sim U[\log0.01,\log0.1]$ and
$\kappa\sim U[0,1]$,

$$
\Delta=\sqrt\delta\,t\,S^{1/2}\eta,\qquad \widetilde y=y_t+\kappa\Delta,\qquad
\mathcal L_{\rm aux}=\mathbb E\left[\frac1d\bigl\|-\kappa\delta t^2 s_\phi(\widetilde y,t,c)-\Delta\bigr\|^2\right].
$$

The auxiliary network receives the six channels $[\widetilde y,\operatorname{sg}(g_\theta(\widetilde y,t,c)),c]$
and has two two-channel output heads, $A_\phi$ and $r_\phi$. Both networks receive the original ZF
condition. The spectrum is used only to draw $\Delta$; it is not a network input.

## 5. Sampling

From a Gaussian prior, integrate $\mathrm dy_t/\mathrm dt=v_\theta(y_t,t,c)$ to $t_{\rm cut}=0.95$ with
dopri5 (`sample_atol = sample_rtol = 1e-4`, about 58 velocity evaluations per slice). Both
reconstructions are read out from the same trajectory:

$$
\widehat y_1=y_{t}+(1-t)v_\theta(y_{t},t,c)\quad\text{(CFM)},\qquad
\widehat x_1=\widehat y_1+t\,s_\phi(y_{t},t,c)\quad\text{(NR-CFM)}.
$$

Their difference is due to the correction alone. Only the ZF image and its scale $a$ are needed at
test time; no covariance is fitted and no data consistency is enforced.

## 6. Training settings

Both networks are DDPM++ U-Nets with base width 128, channel multipliers `(1,2,2,2,2)`, two residual
blocks per resolution and attention at resolution 20.

| Setting | Stage 1 | Stage 2 |
| --- | --- | --- |
| Input / output channels | 4 / 2 | 6 / two 2-channel heads |
| Dropout | 0.1 | 0 (frozen velocity network in eval mode) |
| GPUs × batch per GPU | 2 × 5 | 2 × 4 |
| Precision | BF16 mixed | FP32 |
| Optimizer | AdamW | AdamW |
| Learning rate / weight decay | 3e-4 → 1e-4 / 0.01 | 2e-4 → 1e-6 / 0 |
| Warmup | 5,000 steps | 2,000 steps |
| Cosine schedule length | 300,000 | 300,000 |
| EMA decay / gradient clipping | 0.9999 / 1.0 | 0.9999 / 1.0 |
| Training steps | 300,000 | 300,000 schedule; the reported checkpoint is at 120,000 |

Learning rates are peak → minimum of a cosine schedule after linear warmup. Keep the 300k schedule
when training stage 2, even though the reported checkpoint is at 120k: shortening `max_steps` changes
the learning-rate schedule. Numerical safeguards reject nonfinite losses or gradients before an
optimizer update and save the offending batch for diagnosis.

## 7. Reproduction

Run all commands from the repository root. The original experiment used Python 3.13 and PyTorch
2.6.0+cu118. Install with `pip install -e ".[mri]"`; the extra adds scikit-image for SSIM.

Both stages are ordinary Fiddle experiments, `src/config/mri/stage1.py` and `stage2.py`, launched by
`scripts/train_model.py`. Paths shared by the stages are in `src/config/mri/base_config.py`:

```bash
export MRI_DATA=data/fastmri/singlecoil_train   # DATA_ROOT: the extracted training volumes
export MRI_OUT=data/fastmri                     # FASTMRI_DIR: manifest and covariance cache
```

If you keep the data elsewhere, change `DATA_ROOT`/`FASTMRI_DIR` in `base_config.py` and use the same
values below. Runs write to `logs/<run name>/`, with the Slurm job id (or a timestamp) appended to the
config's name.

### Step A: recover the volume split

```bash
python -m scripts.utilities.prepare_mri_manifest \
  --data-root "$MRI_DATA" --output-dir "$MRI_OUT"
```

`reference_split.json` lists the filenames and dimensions (no image data) of the 918 training and 55
held-out volumes. The utility checks the local volume headers and writes
`$MRI_OUT/data_manifest.json`. Without it, stage 1 creates a new seeded split, with different
membership.

### Step B: train stage 1

```bash
python scripts/train_model.py src/config/mri/stage1.py
export MRI_PRIMARY=logs/<stage1 run name>/milestones/stage1-step=00300000.ckpt
```

Keep this checkpoint at the same path after Step C: the covariance cache records its path, size and
modification time.

### Step C: calibrate the covariances

```bash
export MRI_CACHE="$MRI_OUT/oracle_covariance_cache/bridge_proxy_v1"
python -m scripts.utilities.run_mri_oracle_precompute \
  --data-root "$MRI_DATA" --manifest "$MRI_OUT/data_manifest.json" \
  --checkpoint "$MRI_PRIMARY" --output-dir "$MRI_CACHE" \
  --num-shards 16 --batch-size 16 \
  --prepare-workers 4 --prepare-prefetch 8 --fit-inflight 2 \
  --draws-per-mask 8 --masks-per-acceleration 2 --seed 44913 --smoothing-width 5
```

The launcher runs the shards on every visible GPU (restrict with `--devices 0`) and validates the
cache when all shards finish. Rerunning it reuses valid records. Lower `--batch-size` if memory is
short; batching changes throughput and roundoff, not the fit or the seeds. The output is one
`<volume>.h5/slice_XXXXX.pt` per slice and `validation_report.json`; the full training split gives
34,742 records. To validate an existing cache:

```bash
python -m scripts.utilities.validate_mri_oracle_cache \
  --data-root "$MRI_DATA" --manifest "$MRI_OUT/data_manifest.json" \
  --checkpoint "$MRI_PRIMARY" --cache-dir "$MRI_CACHE" \
  --output-report "$MRI_CACHE/validation_report.json" --workers 4
```

### Step D: train stage 2

Set `_PRIMARY_RUN_NAME` at the top of `src/config/mri/stage2.py` to the stage-1 run name (the cache
path `_ORACLE_CACHE` must equal `$MRI_CACHE`), then:

```bash
python scripts/train_model.py src/config/mri/stage2.py
```

Training fails before the first step unless the cache covers every training slice. Checkpoints are
kept every 10k steps in `milestones/`; the reported one is
`logs/<stage2 run>/milestones/stage2-step=00120000.ckpt`. To resume either stage, pass
`--resume_run_name <run>` or `--ckpt_path <checkpoint>`.

During training, both stages write montages of fixed held-out slices to `logs/<run>/montages/` for
monitoring, together with CSV metrics in `metrics/train/`.

### Step E: select the checkpoint and the solver

See section 8.

### Step F: evaluate on the official validation set

See section 9.

## 8. Model selection

All selection uses the 55 held-out training volumes with deterministic masks, every slice at 4x and
8x. The official validation volumes play no part.

### 8.1 Held-out k-space metric

No clean ground truth exists, and metrics on the full noisy target reward reproducing its noise. An
estimate $\widehat x$ is therefore scored only on the k-space coefficients $U_e$ in the columns
removed by the mask of example $e$. The model never sees these columns, so their noise is independent
of the estimate, and subtracting the expected noise power $N_e(\nu)=2P_e(\nu)/a_e^2$ gives an estimate
of the normalized error against the clean image:

$$
\widehat{\mathrm{NMSE}}_U=\frac{\sum_e\sum_{\nu\in U_e}\left(|Fy_e(\nu)-F\widehat x_e(\nu)|^2-N_e(\nu)\right)}
{\sum_e\sum_{\nu\in U_e}\left(|Fy_e(\nu)|^2-N_e(\nu)\right)} .
$$

Sums are pooled over examples before dividing, for stability, and 95% bootstrap intervals resample
whole volumes (1000 draws). The zero-filled input scores exactly 1. An error in $N_e$ shifts all
candidates in the same way, so it changes the values but not the ranking. The metric is implemented
in `src/utils/mri_metrics.py`.

### 8.2 Checkpoint

```bash
python scripts/evaluation/mri_stage2_checkpoint_sweep.py logs/<stage2 run>
```

The sweep scores every saved stage-2 checkpoint (30, every 10k steps), with current and EMA weights,
on every second held-out slice, with Heun at 50 time points and fixed seeds. The velocity network is
frozen, so each trajectory is integrated once and shared by all checkpoints. The checkpoint is
selected among the EMA weights: the best is **step 120k**, with $\widehat{\mathrm{NMSE}}_U=0.884$.

### 8.3 Solver

```bash
python scripts/evaluation/mri_stage2_solver_sweep.py --weights ema \
  logs/<stage2 run>/milestones/stage2-step=00120000.ckpt
```

The solver sweep evaluates the selected checkpoint with Heun 50/100 and dopri5 at tolerances
$10^{-3}$, $10^{-4}$ and $10^{-5}$, on the same slices and seeds (every 10th slice by default). Our
results, pooled over all groups:

| Setting | Velocity evaluations | s / slice | Held-out NMSE | Magnitude NMSE vs $y$ | SSIM |
| --- | --- | --- | --- | --- | --- |
| Heun 50 | 99 | 2.18 | 1.01409 | 0.067194 | 0.62922 |
| Heun 100 | 199 | 4.21 | 1.01407 | 0.067185 | 0.62933 |
| dopri5, tol $10^{-3}$ | 72.7 | 1.57 | 1.01661 | 0.067212 | 0.62927 |
| **dopri5, tol $10^{-4}$** | **57.7** | **1.25** | **1.01420** | **0.067180** | **0.62931** |
| dopri5, tol $10^{-5}$ | 75.0 | 1.61 | 1.01410 | 0.067182 | 0.62936 |

All settings except tolerance $10^{-3}$ agree to about $10^{-4}$, far below the differences between
checkpoints, so the Heun-50 checkpoint selection carries over. dopri5 at $10^{-4}$ is the cheapest
converged setting and is the configured sampler. These values come from a subset of slices and are
comparable only between rows.

Both sweeps run `scripts/evaluation/evaluate_mri_stage2.py`, which can also be used on its own (see
section 11).

## 9. Evaluation on the official validation set

The paper's table uses all 199 volumes of the official validation set and follows the evaluation
protocol of DiffuseRecon (Peng et al., 2022). NR-CFM is not compared with DiffuseRecon or other
MRI-specific methods.

```bash
python scripts/evaluation/compare_diffuserecon.py \
  logs/<stage2 run>/milestones/stage2-step=00120000.ckpt --data-root data/fastmri/singlecoil_val
```

- **Data:** each slice is cropped to $320\times320$ before masking and normalized as in section 1; the
  first five slices of each volume are excluded, leaving 6140 slices.
- **Masks:** one fastMRI random column mask per volume and acceleration, seeded by the filename, at
  6x (center fraction 0.06, assumed, not used in training) and 8x (0.04).
- **Estimates:** one prior sample per slice, base seed 42 (the defaults); `stage1` is CFM ($\widehat y_1$)
  and `stage2` is NR-CFM ($\widehat x_1$), from the same trajectory, with no refinement.
- **Scoring:** the magnitudes of each estimate and of the noisy fully sampled target are standardized
  to zero mean and unit variance per slice. PSNR is computed per volume with the data range of the
  standardized target volume, SSIM with the same range and a $7\times7$ window, and the table reports
  the mean and standard deviation over volumes. Because of the standardization, the values are not
  comparable with the fastMRI leaderboard.
- **Sharding:** `--shard i/n` evaluates every n-th volume. Run the shards as separate 1-GPU jobs and
  merge them with `python scripts/evaluation/merge_diffuserecon_shards.py <checkpoint>`, which refuses
  missing or overlapping shards.
- **Outputs** in `<run dir>/eval/`: a per-volume CSV, the masks, and a JSON with the summary and timing.

The figure of the paper shows a PD and a PD-FS slice of the held-out training volumes at 6x and 8x:

```bash
python scripts/sampling/plot_mri_stage2_diffuserecon.py \
  logs/<stage2 run>/milestones/stage2-step=00120000.ckpt \
  --weights ema --pdfs file1001342.h5:16 --panels
```

The PD slice is the saved montage slice (`file1000089.h5:19`).

## 10. Calibration of the noise term

The noise power $N_e$ of section 8.1 comes from the calibrated spectrum, which is an effective
correction covariance, not a measurement of scanner noise.
`mri_noise_calibration_check.py` compares it with the acquisition noise estimated independently from
the k-space corners:

```bash
python scripts/evaluation/mri_noise_calibration_check.py \
  logs/<stage2 run>/eval/checkpoint_sweep_stride2.json --rows 120000:ema
```

On the held-out columns, the corner-based estimate is about **1.5 times** larger than $2P/a^2$.
Absolute values of the held-out metric therefore depend on the noise estimate, while rankings of
candidates do not, and the metric is not used to compare CFM with NR-CFM, since a CFM sample contains
generated noise of unknown power. Instead, their raw squared errors against the noisy target on the
held-out columns show that NR-CFM lowers the error by about **0.65 times** the corner-estimated noise
power in every group of slices by acceleration and acquisition type.

## 11. Additional diagnostics

`scripts/evaluation/evaluate_mri_stage2.py` evaluates one checkpoint on every held-out slice at 4x and
8x and reports, per group (`all`, `4x`, `8x`, `PD`, `PD-FS` and their combinations):

- the held-out k-space metric of section 8.1, for stage 2 and, indicatively, for stage 1;
- fastMRI-style NMSE, PSNR and SSIM of the ZF input, $\widehat y_1$ and $\widehat x_1$ against the noisy
  target, and paired per-slice differences between stage 1 and stage 2 with volume-bootstrap
  intervals;
- `residual_over_sigma` (RMS of $y-\widehat x_1$ over the calibrated $\sigma$) and `correction_rms`, as
  sanity checks;
- the cost of the sampler.

```bash
python scripts/evaluation/evaluate_mri_stage2.py \
  logs/<stage2 run>/milestones/stage2-step=00120000.ckpt --weights ema
```

These outputs are not reported in the paper. All of them are scored against the noisy target, so
they measure agreement with the acquisition rather than with a clean image. `--num-average K`
additionally scores the mean of K samples per slice, which approximates a posterior mean and is a
different estimate from the single sample of the paper.

## 12. Code map

| Component | Source |
| --- | --- |
| Crop, masks, normalization, slice loading | `src/datasets/mri_dataset.py` |
| Volume split | `scripts/utilities/prepare_mri_manifest.py` |
| Stage 1 and stage 2 configurations | `src/config/mri/stage1.py`, `stage2.py`, `base_config.py` |
| Models | `src/models/mri_cfm.py`, `mri_aux_cfm.py` |
| Corner noise model and denoised reference | `src/datasets/mri_covariance.py`, `mri_noise.py`, `mri_full_reference_proxy.py` |
| Spectrum fit, sampler and cache | `src/datasets/mri_oracle_covariance*.py` |
| Covariance calibration | `scripts/utilities/run_mri_oracle_precompute.py`, `precompute_mri_oracle_covariance_fast.py`, `validate_mri_oracle_cache.py` |
| Training callbacks | `src/callbacks/mri_*.py`, `preserve_checkpoints.py` |
| Metrics | `src/utils/mri_metrics.py` |
| Model selection | `scripts/evaluation/mri_stage2_checkpoint_sweep.py`, `mri_stage2_solver_sweep.py`, `evaluate_mri_stage2.py` |
| Evaluation and figure | `scripts/evaluation/compare_diffuserecon.py`, `merge_diffuserecon_shards.py`, `scripts/sampling/plot_mri_stage2_diffuserecon.py` |
| Noise calibration check | `scripts/evaluation/mri_noise_calibration_check.py` |
