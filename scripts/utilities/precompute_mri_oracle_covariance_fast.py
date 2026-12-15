"""Pipelined, reproducible bridge-proxy MRI covariance precomputation.

CPU workers prepare the exact native NLM proxy, masks, normalization and seeded
priors used by the reference implementation. A single GPU owner batches model
forwards, while a bounded CPU thread fits/saves previous slices. The numerical
recipe is unchanged; execution settings are recorded separately so batch size,
GPU and worker-count changes do not invalidate scientific cache compatibility.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import time

import h5py
import numpy as np
import torch

from scripts.utilities.precompute_mri_oracle_covariance import (
    ACCELERATIONS, CROP_SIZE, TCUT, load_primary, prepare_condition,
    record_provenance, select_slices, source_identity, stable_seed, tensor_hash,
)
from src.datasets.mri_dataset import complex_center_crop, ifft2c
from src.datasets.mri_oracle_covariance import (
    load_oracle_covariance_metadata, make_oracle_covariance_metadata,
    save_oracle_covariance_metadata,
)
from src.datasets.mri_full_reference_proxy import (
    FULL_REFERENCE_PROXY_VERSION, estimate_full_reference_proxy,
)
from src.datasets.mri_covariance import MRI_COVARIANCE_VERSION
from src.datasets.mri_noise import acquired_column_bounds

LEGACY_SCRIPT_SHA256 = "04dadfb2eb32eb523864adc2dc22a037afdb0438331918bf1fc716d77bb8009e"
LEGACY_FITTER_SHA256 = "904b73c262f00ccc1141bdae4681c3ad2c27b1efcc6b91bb27e71f4d77d3d6c1"
VALIDATED_PROXY_SHA256 = "9478678e91e02a445a2e1207ba56a8cb26668e2434a0852becc560f711f3eec3"
PIPELINE_VERSION = "pipelined_bridge_proxy_v1"
FITTER_CONTRACT = "legacy_float64_pooled_statistics_v1"


def scientific_settings(args: argparse.Namespace) -> dict:
    proxy_hash = hashlib.sha256(Path(inspect.getsourcefile(estimate_full_reference_proxy)).read_bytes()).hexdigest()
    if proxy_hash != VALIDATED_PROXY_SHA256:
        raise ValueError("Native NLM proxy differs from the validated calibration recipe")
    return {
        "version": "offline_oracle_calibration_v1", "crop_size": CROP_SIZE,
        "calibration_method": "bridge-proxy",
        "proxy": {"version": FULL_REFERENCE_PROXY_VERSION, "native_before_crop": True,
                  "h": .5, "patch_size": 5, "search_radius": 5,
                  "noise_patch_size": 32, "noise_weighting_estimator": MRI_COVARIANCE_VERSION,
                  "helper_sha256": proxy_hash},
        "accelerations": [[a, f] for a, f in ACCELERATIONS],
        "normalization": "NumPy magnitude percentile 99 of zero-filled image; minimum scale 1e-12",
        "draws_per_mask": args.draws_per_mask, "masks_per_acceleration": args.masks_per_acceleration,
        "seed": args.seed, "seed_scheme": "SHA256 tuple to 63-bit seed; mask seed modulo 2**32",
        "sampler": "direct bridge to noisy acquired Y1 at .95; one primary evaluation; separate native NLM proxy target",
        "cutoff": TCUT, "time_points": 1, "weights": "stage-one 300k EMA",
        "smoothing_width": args.smoothing_width, "precision": "float32",
    }


def execution_provenance(args: argparse.Namespace) -> dict:
    from src.datasets.mri_oracle_covariance_fit import fit_raw_covariance_and_scalar
    return {
        "pipeline_version": PIPELINE_VERSION, "fitter_contract": FITTER_CONTRACT,
        "fitter_reference_sha256": LEGACY_FITTER_SHA256,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fitter_sha256": hashlib.sha256(Path(inspect.getsourcefile(inspect.unwrap(fit_raw_covariance_and_scalar))).read_bytes()).hexdigest(),
        "batch_size": args.batch_size, "prepare_workers": args.prepare_workers,
        "prepare_prefetch": args.prepare_prefetch, "fit_inflight": args.fit_inflight,
        "cpu_threads": args.cpu_threads, "device": args.device,
        "memory_fraction": args.memory_fraction, "torch_version": str(torch.__version__),
        "cpu_preparation_threads": 1, "fitting_precision": "float64",
    }


def cache_is_compatible(path: Path, expected: dict) -> bool:
    """Accept exact scientific settings or an explicitly validated legacy writer.

    Legacy batch size may vary, but no scientific field or unrecognized legacy
    key is ignored. Existing valid records are never rewritten by this script.
    """
    if not path.exists():
        return False
    record = load_oracle_covariance_metadata(path)
    if record["spatial_shape"] != [CROP_SIZE, CROP_SIZE]:
        raise ValueError(f"Existing metadata has wrong crop size: {path}")
    provenance = record["provenance"]
    for key, value in expected.items():
        if key != "precompute_settings" and provenance.get(key) != value:
            raise ValueError(f"MRI oracle covariance provenance mismatch: {key}: {path}")
    settings = provenance.get("precompute_settings")
    if not isinstance(settings, dict):
        raise ValueError(f"Missing scientific settings: {path}")
    desired = expected["precompute_settings"]
    execution = provenance.get("execution_provenance")
    if execution is not None:
        if (settings != desired or execution.get("pipeline_version") != PIPELINE_VERSION
                or execution.get("fitter_contract") != FITTER_CONTRACT
                or execution.get("fitter_reference_sha256") != LEGACY_FITTER_SHA256):
            raise ValueError(f"Incompatible pipelined scientific contract: {path}")
    else:
        runtime_keys = {"batch_size", "script_sha256", "fitter_sha256"}
        if (set(settings) != set(desired) | runtime_keys
                or {k: v for k, v in settings.items() if k not in runtime_keys} != desired
                or settings.get("script_sha256") != LEGACY_SCRIPT_SHA256
                or settings.get("fitter_sha256") != LEGACY_FITTER_SHA256
                or type(settings.get("batch_size")) is not int or settings["batch_size"] < 1):
            raise ValueError(f"Unvalidated legacy calibration settings: {path}")
    expected_count = len(ACCELERATIONS) * desired["masks_per_acceleration"] * desired["draws_per_mask"]
    if provenance.get("calibration_count") != expected_count or len(provenance.get("calibration", [])) != expected_count:
        raise ValueError(f"Wrong calibration state count: {path}")
    return True


def worker_init() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def prepare_slice(task: dict) -> dict:
    """CPU-only deterministic preparation; return NumPy to avoid shared-memory IPC."""
    started = time.monotonic()
    source = task["source"]
    source_path = Path(source["path"])
    filename, slice_index = source_path.name, task["slice_index"]
    if source_identity(source_path) != source:
        raise ValueError(f"Source changed before preparation: {source_path}")
    with h5py.File(source_path, "r") as handle:
        dataset = handle["kspace"]
        if dataset.ndim != 3 or dataset.dtype.kind != "c":
            raise ValueError(f"Expected native complex single-coil k-space in {source_path}")
        native = torch.from_numpy(np.asarray(dataset[slice_index], dtype=np.complex64))
        acquired_columns = acquired_column_bounds(handle)
    if native.ndim != 2 or not bool(torch.isfinite(native).all()):
        raise ValueError(f"Invalid native k-space at {filename}:{slice_index}")
    image = complex_center_crop(ifft2c(native), CROP_SIZE)
    noisy_raw = torch.stack((image.real, image.imag))
    read_done = time.monotonic()
    proxy_record = estimate_full_reference_proxy(
        native.numpy(), acquired_columns=acquired_columns, crop_size=CROP_SIZE,
        noise_patch_size=32, h=.5, patch_size=5, search_radius=5,
    )
    target_raw = proxy_record["denoised_proxy"]
    proxy_done = time.monotonic()
    conditions, priors, scales, calibration = [], [], [], []
    for acceleration, center_fraction in ACCELERATIONS:
        for mask_index in range(task["masks_per_acceleration"]):
            mask_seed = stable_seed(task["seed"], filename, slice_index, "mask", acceleration, mask_index) % 2**32
            condition, scale, mask = prepare_condition(image, acceleration, center_fraction, mask_seed)
            mask_hash, condition_hash = tensor_hash(mask), tensor_hash(condition)
            for draw_index in range(task["draws_per_mask"]):
                prior_seed = stable_seed(task["seed"], filename, slice_index, "prior", acceleration, mask_index, draw_index)
                prior = torch.randn(condition.shape, generator=torch.Generator(device="cpu").manual_seed(prior_seed))
                conditions.append(condition)
                priors.append(prior)
                scales.append(scale)
                calibration.append({"acceleration": acceleration, "center_fraction": center_fraction,
                                    "mask_index": mask_index, "draw_index": draw_index,
                                    "mask_seed": mask_seed, "prior_seed": prior_seed,
                                    "mask_sha256": mask_hash, "condition_sha256": condition_hash,
                                    "scale": scale})
    if source_identity(source_path) != source:
        raise ValueError(f"Source changed during preparation: {source_path}")
    done = time.monotonic()
    return {"task": task, "conditions": torch.stack(conditions).numpy(),
            "priors": torch.stack(priors).numpy(), "scales": np.asarray(scales, dtype=np.float64),
            "target_raw": target_raw.numpy(), "noisy_raw": noisy_raw.numpy(), "calibration": calibration,
            "proxy": {k: v for k, v in proxy_record.items() if k != "denoised_proxy"},
            "timings": {"read_crop_seconds": read_done - started,
                        "proxy_seconds": proxy_done - read_done,
                        "masks_priors_seconds": done - proxy_done,
                        "prepare_seconds": done - started}}


def bounded_preparations(executor, tasks, window: int):
    """Yield ordered results with at most ``window`` submitted tasks at once."""
    if window < 1:
        raise ValueError("Preparation window must be positive")
    iterator, pending = iter(tasks), deque()
    try:
        for _ in range(window):
            task = next(iterator, None)
            if task is None:
                break
            pending.append(executor.submit(prepare_slice, task))
        while pending:
            result = pending.popleft().result()  # Propagate failures; never skip a bad slice.
            task = next(iterator, None)
            if task is not None:
                pending.append(executor.submit(prepare_slice, task))
            yield result
    finally:
        for future in pending:
            future.cancel()


@torch.inference_mode()
def infer_slice(primary, prepared: dict, device: torch.device, batch_size: int) -> torch.Tensor:
    """Keep all outputs on device; one packed D2H transfer after the 32 states."""
    condition = torch.from_numpy(prepared["conditions"])
    prior = torch.from_numpy(prepared["priors"])
    noisy = torch.from_numpy(prepared["noisy_raw"])
    # The legacy pipeline rounds scale to float32 before endpoint division.
    scales = torch.from_numpy(prepared["scales"]).float()
    endpoints = noisy[None] / scales[:, None, None, None]
    if device.type == "cuda":
        condition, prior, endpoints = (value.pin_memory() for value in (condition, prior, endpoints))
    outputs = []
    for begin in range(0, len(condition), batch_size):
        end = min(begin + batch_size, len(condition))
        c, z, y1 = (value[begin:end].to(device, non_blocking=device.type == "cuda")
                    for value in (condition, prior, endpoints))
        t = torch.full((end - begin,), TCUT, device=device, dtype=z.dtype)
        tb = t[:, None, None, None]
        y = (1 - tb) * z + tb * y1
        velocity = primary._predict(y, t, c)
        base = y + (1 - tb) * velocity
        score = (tb * velocity - y) / (1 - tb)
        outputs.append(torch.stack((base, score), dim=0))
    packed = torch.cat(outputs, dim=1).cpu()
    # Validation occurs on the same packed transfer, with no per-batch GPU sync.
    if not bool(torch.isfinite(packed).all()):
        task = prepared["task"]
        raise ValueError(f"Nonfinite stage-one bridge calibration: {task['source']['path']}:{task['slice_index']}")
    return packed


def fit_and_save(prepared: dict, packed: torch.Tensor, context: dict) -> dict:
    from src.datasets.mri_oracle_covariance_fit import fit_raw_covariance_and_scalar
    started = time.monotonic()
    task = prepared["task"]
    base, score = packed.unbind(0)
    scales = torch.from_numpy(prepared["scales"])
    target_raw, noisy_raw = (torch.from_numpy(prepared[k]) for k in ("target_raw", "noisy_raw"))
    power, scalar = fit_raw_covariance_and_scalar(
        base, score, TCUT, scales, target_raw, context["settings"]["smoothing_width"],
    )
    fit_done = time.monotonic()
    provenance = {
        **task["expected"], "execution_provenance": context["execution"],
        "calibration": prepared["calibration"], "calibration_count": len(prepared["calibration"]),
        "target_raw_sha256": tensor_hash(target_raw), "noisy_raw_sha256": tensor_hash(noisy_raw),
        "target": "privileged native complex NLM proxy before crop; not independently clean ground truth",
        "proxy": prepared["proxy"], "estimator": "nonnegative pooled smoothed spectral least squares",
        "loss_units": "raw cropped complex image squared error",
        "oracle_scalar_variance_raw": float(scalar), "sigma_is_physical_acquisition_estimate": False,
        "device": context["execution"]["device"], "torch_version": str(torch.__version__),
    }
    if source_identity(Path(task["source"]["path"])) != task["source"]:
        raise ValueError(f"Source changed during calibration: {task['source']['path']}")
    if source_identity(Path(context["checkpoint"]["path"])) != context["checkpoint"]:
        raise ValueError("Primary checkpoint changed during calibration")
    output = Path(task["output"])
    save_oracle_covariance_metadata(output, make_oracle_covariance_metadata(power, provenance=provenance))
    done = time.monotonic()
    return {"filename": Path(task["source"]["path"]).name, "slice_index": task["slice_index"],
            "output": str(output.resolve()), "timings": {**prepared["timings"],
            "fit_seconds": fit_done - started, "save_seconds": done - fit_done,
            "fit_save_seconds": done - started}}


def parse_only_slices(values: list[str] | None) -> set[tuple[str, int]] | None:
    if values is None:
        return None
    selected = set()
    for value in values:
        try:
            filename, index = value.rsplit(":", 1)
            index = int(index)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Expected --only-slices filename:nonnegative_index; got {value!r}") from exc
        if Path(filename).name != filename or index < 0:
            raise ValueError(f"Invalid slice selector: {value!r}")
        selected.add((filename, index))
    return selected


def precompute(args: argparse.Namespace) -> dict:
    if min(args.batch_size, args.draws_per_mask, args.masks_per_acceleration,
           args.cpu_threads, args.prepare_workers, args.prepare_prefetch, args.fit_inflight) < 1:
        raise ValueError("Batch, draw, mask, worker, thread and queue counts must be positive")
    if not 0 < args.memory_fraction <= 1:
        raise ValueError("memory_fraction must lie in (0,1]")
    if args.smoothing_width < 1 or args.smoothing_width % 2 != 1 or args.smoothing_width > CROP_SIZE:
        raise ValueError("smoothing_width must be positive, odd, and no larger than 320")
    torch.set_num_threads(args.cpu_threads)
    settings, execution = scientific_settings(args), execution_provenance(args)
    manifest = json.loads(args.manifest.read_text())
    manifest_id = source_identity(args.manifest)
    data_root = args.data_root.expanduser().resolve()
    if manifest.get("root") and Path(manifest["root"]).resolve() != data_root:
        raise ValueError("Manifest root differs from requested data-root")
    selected = select_slices(manifest, args.shard_index, args.num_shards)
    only = parse_only_slices(args.only_slices)
    if only is not None:
        # Reject typos and out-of-shard selectors instead of silently doing no work.
        missing = only - set(selected)
        if missing:
            raise ValueError(f"Requested slices absent from selected shard: {sorted(missing)}")
        selected = [identity for identity in selected if identity in only]
    if args.limit_slices is not None:
        if args.limit_slices < 1:
            raise ValueError("limit-slices must be positive")
        selected = selected[:args.limit_slices]
    checkpoint = source_identity(args.checkpoint)
    tasks, skipped = [], 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for filename, slice_index in selected:
        source = source_identity(data_root / filename)
        expected = {**record_provenance(source, slice_index, checkpoint, settings), "manifest": manifest_id}
        output = args.output_dir / filename / f"slice_{slice_index:05d}.pt"
        if cache_is_compatible(output, expected):
            skipped += 1
            continue
        tasks.append({"source": source, "slice_index": slice_index, "output": str(output),
                      "expected": expected, "seed": args.seed, "draws_per_mask": args.draws_per_mask,
                      "masks_per_acceleration": args.masks_per_acceleration})
    context = {"settings": settings, "execution": execution, "checkpoint": checkpoint}
    print(json.dumps({"event": "start", "selected": len(selected), "pending": len(tasks), "skipped": skipped,
                      "settings": settings, "execution": execution}), flush=True)
    device = torch.device(args.device)
    computed, first_written, recent, stage_totals = 0, None, deque(maxlen=100), {}
    primary = None

    def report(future):
        nonlocal computed, first_written
        result = future.result()
        now = time.monotonic()
        computed += 1
        if first_written is None:
            first_written = now
        recent.append(now)
        for name, duration in result["timings"].items():
            stage_totals[name] = stage_totals.get(name, 0.0) + duration
        rate = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 and recent[-1] > recent[0] else None
        print(json.dumps({**result, "event": "written", "computed": computed, "skipped": skipped,
                          "selected": len(selected), "elapsed_seconds": now - started,
                          "steady_slices_per_second": rate,
                          "remaining_seconds_at_steady_rate": (len(tasks) - computed) / rate if rate else None}), flush=True)

    if tasks:
        with ExitStack() as stack:
            preparation_pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=args.prepare_workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=worker_init,
            ))
            fitting_pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="oracle-fit"))
            prepared_iter = bounded_preparations(preparation_pool, tasks, args.prepare_prefetch)
            pending_fits = deque()
            try:
                # Priming preparation before model load hides CPU startup/proxy latency.
                prepared = next(prepared_iter)
                primary = load_primary(args.checkpoint, device, args.memory_fraction)
                while prepared is not None:
                    while pending_fits and (pending_fits[0].done() or len(pending_fits) >= args.fit_inflight):
                        report(pending_fits.popleft())
                    gpu_started = time.monotonic()
                    packed = infer_slice(primary, prepared, device, args.batch_size)
                    prepared["timings"]["gpu_inference_transfer_seconds"] = time.monotonic() - gpu_started
                    # Release input stacks before fitting: each pending fit retains only
                    # two output stacks, raw targets and small calibration provenance.
                    prepared.pop("conditions")
                    prepared.pop("priors")
                    pending_fits.append(fitting_pool.submit(fit_and_save, prepared, packed, context))
                    wait_started = time.monotonic()
                    prepared = next(prepared_iter, None)
                    if prepared is not None:
                        prepared["timings"]["prepare_wait_seconds"] = time.monotonic() - wait_started
                while pending_fits:
                    report(pending_fits.popleft())
            except BaseException:
                prepared_iter.close()
                for future in pending_fits:
                    future.cancel()
                raise
    summary = {"event": "complete", "selected": len(selected), "computed": computed, "skipped": skipped,
               "shard_index": args.shard_index, "num_shards": args.num_shards,
               "elapsed_seconds": time.monotonic() - started, "settings": settings,
               "execution": execution, "checkpoint": checkpoint,
               "mean_stage_seconds": {key: value / computed for key, value in stage_totals.items()} if computed else {},
               "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30
               if primary is not None and device.type == "cuda" else None}
    summary_path = args.output_dir / f"precompute_fast_shard_{args.shard_index:05d}_of_{args.num_shards:05d}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--memory-fraction", type=float, default=.90)
    parser.add_argument("--draws-per-mask", type=int, default=8)
    parser.add_argument("--masks-per-acceleration", type=int, default=2)
    parser.add_argument("--seed", type=int, default=44913)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit-slices", type=int)
    parser.add_argument("--only-slices", nargs="+", help="Explicit filename:slice_index selectors within this shard")
    parser.add_argument("--smoothing-width", type=int, default=5)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--prepare-workers", type=int, default=4)
    parser.add_argument("--prepare-prefetch", type=int, default=8)
    parser.add_argument("--fit-inflight", type=int, default=2)
    return parser


def main() -> None:
    precompute(build_parser().parse_args())


if __name__ == "__main__":
    main()
