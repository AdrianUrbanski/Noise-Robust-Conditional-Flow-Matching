"""Run disjoint oracle-metadata shards on selected GPUs, then validate the cache.

This launcher manages only its own metadata workers. Every slice has a stable
shard assignment and CPU-seeded preparation, so rerunning resumes validated
records regardless of which GPU finishes first. Logs stay in the output folder.
"""

from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def build_commands(args):
    """Return worker/validator commands without launching or inspecting GPUs."""
    if not args.devices or len(set(args.devices)) != len(args.devices):
        raise ValueError("Provide distinct CUDA device indices or UUIDs")
    shards = args.num_shards if args.num_shards is not None else len(args.devices)
    if shards < len(args.devices):
        raise ValueError("num-shards must be at least the number of devices")
    if min(args.batch_size, args.prepare_workers, args.prepare_prefetch,
           args.fit_inflight, args.cpu_threads, args.validation_workers,
           args.draws_per_mask, args.masks_per_acceleration) < 1:
        raise ValueError("Worker, draw, batch and queue sizes must be positive")
    common = ["--manifest", str(args.manifest.resolve()),
              "--data-root", str(args.data_root.resolve()),
              "--checkpoint", str(args.checkpoint.resolve()),
              "--draws-per-mask", str(args.draws_per_mask),
              "--masks-per-acceleration", str(args.masks_per_acceleration),
              "--seed", str(args.seed), "--smoothing-width", str(args.smoothing_width)]
    worker = [sys.executable, "-m", "scripts.utilities.precompute_mri_oracle_covariance_fast",
              *common, "--output-dir", str(args.output_dir.resolve()), "--device", "cuda:0",
              "--batch-size", str(args.batch_size), "--memory-fraction", str(args.memory_fraction),
              "--cpu-threads", str(args.cpu_threads), "--prepare-workers", str(args.prepare_workers),
              "--prepare-prefetch", str(args.prepare_prefetch), "--fit-inflight", str(args.fit_inflight),
              "--num-shards", str(shards)]
    workers = [worker + ["--shard-index", str(index)] for index in range(shards)]
    validation = [sys.executable, "-m", "scripts.utilities.validate_mri_oracle_cache", *common,
                  "--cache-dir", str(args.output_dir.resolve()),
                  "--workers", str(args.validation_workers),
                  "--output-report", str((args.output_dir / "validation_report.json").resolve())]
    return workers, validation


def _stop_owned_process(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)
    except ProcessLookupError:
        pass


def visible_devices():
    """Every GPU this process may use, as ids a worker can put in CUDA_VISIBLE_DEVICES."""
    listed = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    if listed:
        return listed
    import torch  # deferred: only needed to count GPUs
    return [str(index) for index in range(torch.cuda.device_count())]


def run(args):
    if args.devices is None:
        args.devices = visible_devices()
        print(f"Using all visible devices: {' '.join(args.devices) or 'none'}", flush=True)
    workers, validation = build_commands(args)
    root = Path(__file__).resolve().parents[2]
    log_dir = args.output_dir / "precompute_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    pending, active = deque(enumerate(workers)), {}

    def interrupted(signum, frame):
        raise InterruptedError(f"Metadata launcher interrupted by signal {signum}")

    previous_term = signal.signal(signal.SIGTERM, interrupted)
    try:
        while pending or active:
            for device in args.devices:
                if device in active or not pending:
                    continue
                shard, command = pending.popleft()
                log_path = log_dir / f"shard_{shard:05d}.log"
                environment = {**os.environ, "CUDA_VISIBLE_DEVICES": device,
                               "OMP_NUM_THREADS": str(args.cpu_threads),
                               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": str(args.cpu_threads),
                               "PYTHONUNBUFFERED": "1"}
                with log_path.open("a", buffering=1) as output:
                    process = subprocess.Popen(command, cwd=root, env=environment,
                                               stdout=output, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                active[device] = (process, shard, log_path)
                print(f"Started metadata shard {shard} on device {device}: {log_path}", flush=True)
            for device, (process, shard, log_path) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                if code:
                    raise RuntimeError(f"Metadata shard {shard} failed with exit code {code}; see {log_path}")
                print(f"Completed metadata shard {shard}", flush=True)
                del active[device]
            if pending or active:
                time.sleep(.25)
        subprocess.run(validation, cwd=root, check=True)
    finally:
        for process, _, _ in active.values():
            _stop_owned_process(process)
        signal.signal(signal.SIGTERM, previous_term)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", default=None,
                        help="CUDA indices or GPU UUIDs (default: every GPU visible to this process)")
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--memory-fraction", type=float, default=.90)
    parser.add_argument("--draws-per-mask", type=int, default=8)
    parser.add_argument("--masks-per-acceleration", type=int, default=2)
    parser.add_argument("--seed", type=int, default=44913)
    parser.add_argument("--smoothing-width", type=int, default=5)
    parser.add_argument("--prepare-workers", type=int, default=4)
    parser.add_argument("--prepare-prefetch", type=int, default=8)
    parser.add_argument("--fit-inflight", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--validation-workers", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
