from pathlib import Path


def find_latest_ckpt(run_name: str | None) -> str | None:
    """Return the best available checkpoint path for a run, or None.

    Picks the freshest (by mtime) of last.ckpt and any hpc_ckpt_*.ckpt saved
    by Lightning's SLURM auto-requeue handler, so a requeued job does not
    silently rewind to a stale last.ckpt. Falls back to the most recently
    modified .ckpt file.
    """
    if run_name is None:
        return None
    log_dir = Path("logs") / run_name
    candidates = [p for p in [log_dir / "last.ckpt", *log_dir.glob("hpc_ckpt_*.ckpt")] if p.exists()]
    if not candidates:
        candidates = list(log_dir.glob("*.ckpt"))
    if not candidates:
        return None
    return str(max(candidates, key=lambda p: p.stat().st_mtime))


def require_run_name(run_name: str | None, setting: str) -> str:
    """``run_name``, or an error telling the user to fill in the config's ``setting``."""
    if run_name is None:
        raise ValueError(f"Set {setting} to the name of your run (its directory under logs/).")
    return run_name


def primary_checkpoint(run_name: str | None, setting: str) -> str:
    """Latest checkpoint of the stage-1 run a stage-2 config names in ``setting``."""
    run_name = require_run_name(run_name, setting)
    ckpt_path = find_latest_ckpt(run_name)
    if ckpt_path is None:
        raise FileNotFoundError(f"{setting}: no checkpoint found in logs/{run_name}.")
    return ckpt_path


def run_dir_of(ckpt_path: str | Path) -> Path:
    """Run directory holding a checkpoint: rotating checkpoints sit in the run directory itself,
    permanent milestones in ``milestones/`` (legacy MRI runs used ``checkpoints/``)."""
    parent = Path(ckpt_path).parent
    return parent.parent if parent.name in ("milestones", "checkpoints") else parent


def load_velocity_weights(net, ckpt_path: str | Path, ema: bool = True, prefix: str = "model.") -> dict:
    """Load a stage-1 velocity net's weights from a Lightning checkpoint into ``net``.

    ``ema`` selects the EMA weights (stored unprefixed by ``CFMModel.on_save_checkpoint``)
    over the raw ones (``state_dict`` entries under ``prefix``). Returns the loaded state.
    """
    import torch

    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ema and "ema_weights" in ckpt:
        state = ckpt["ema_weights"]
    else:
        full = ckpt.get("state_dict", ckpt)
        state = {
            k[len(prefix):]: v
            for k, v in full.items()
            if k.startswith(prefix) and not k.startswith(prefix + "_")
        }
    if not state:
        raise KeyError(f"No usable weights in {ckpt_path} (ema={ema}, prefix={prefix!r}).")
    net.load_state_dict(state, strict=True)
    return state
