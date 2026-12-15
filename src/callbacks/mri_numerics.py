"""Monitor the internal MRI failure mode before an optimizer update."""

from pathlib import Path
import math

import lightning as L
import torch


def _cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu_copy(item) for item in value)
    return value


class MRINumericsCallback(L.Callback):
    """Record hidden/gradient norms and stop on unsafe values across all ranks.

    Preserve the actual offending batch and its pre-forward RNG state if the
    guard fires. This includes the sampled masks, unlike sparse scalar logs.
    """

    run_dir_relative = True  # `output_dir` is a sub-directory of the run (see src.utils.trainer.bind_run_dir)

    def __init__(self, output_dir, max_hidden_rms=1000.0, model_attribute="model"):
        self.output_dir = Path(output_dir)
        self.model_attribute = model_attribute
        self.max_hidden_rms = float(max_hidden_rms)
        if not math.isfinite(self.max_hidden_rms) or self.max_hidden_rms <= 0:
            raise ValueError("max_hidden_rms must be finite and positive")
        self._handle = None
        self._activation_rms = None
        self._batch = None
        self._rng = None

    def on_fit_start(self, trainer, pl_module):
        def capture(module, args):
            if pl_module.training:
                hidden = args[0].detach()
                self._activation_rms = torch.linalg.vector_norm(
                    hidden, dim=(1, 2, 3), dtype=torch.float32,
                ) / math.sqrt(hidden[0].numel())
        network = getattr(pl_module, self.model_attribute)
        self._handle = network.out_norm.register_forward_pre_hook(capture)
        pl_module._mri_numerics = {}

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._batch = batch
        self._activation_rms = None
        self._rng = {"cpu": torch.get_rng_state()}
        if pl_module.device.type == "cuda":
            self._rng["cuda"] = torch.cuda.get_rng_state(pl_module.device)

    @staticmethod
    def _all_ranks_valid(flags):
        flags = torch.stack(flags).to(dtype=torch.int32)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MIN)
        return flags.bool().tolist()

    def _fail(self, trainer, pl_module, reason, loss=None):
        directory = self.output_dir / "anomalies"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"step_{trainer.global_step:09d}_rank_{trainer.global_rank}.pt"
        torch.save({
            "reason": reason, "global_step": trainer.global_step,
            "rank": trainer.global_rank, "loss": _cpu_copy(loss),
            "monitored_network": self.model_attribute,
            "hidden_rms": _cpu_copy(self._activation_rms),
            "batch": _cpu_copy(self._batch), "pre_forward_rng": self._rng,
        }, path)
        raise RuntimeError(f"MRI numerical guard: {reason}; saved batch/RNG to {path}")

    def on_before_backward(self, trainer, pl_module, loss):
        if self._activation_rms is None:
            raise RuntimeError("MRI hidden-activation monitor did not receive a forward pass")
        rms = self._activation_rms
        valid_loss, valid_hidden = self._all_ranks_valid([
            torch.isfinite(loss.detach()).all(),
            torch.isfinite(rms).all() & (rms <= self.max_hidden_rms).all(),
        ])
        if not valid_loss or not valid_hidden:
            self._fail(trainer, pl_module,
                       "nonfinite loss" if not valid_loss else "nonfinite or excessive hidden RMS",
                       loss)
        pl_module._mri_numerics["hidden_rms_max"] = rms.max().detach()

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        grads = [parameter.grad.detach() for parameter in pl_module.parameters()
                 if parameter.grad is not None]
        norms = torch._foreach_norm(grads, 2)
        total = torch.linalg.vector_norm(torch.stack(norms))
        if not self._all_ranks_valid([torch.isfinite(total)])[0]:
            self._fail(trainer, pl_module, "nonfinite gradients")
        network = getattr(pl_module, self.model_attribute)
        residual = network.ups[-1][0].conv2.weight.grad
        if residual is None:
            raise RuntimeError(f"No gradient in monitored {self.model_attribute} residual branch")
        residual = residual.detach()
        residual_rms = torch.linalg.vector_norm(residual.float()) / math.sqrt(residual.numel())
        values = {"gradient_norm_before_clip": total.detach(),
                  "final_residual_gradient_rms": residual_rms.detach()}
        pl_module._mri_numerics.update(values)
        pl_module.log_dict(pl_module._mri_numerics, on_step=True, on_epoch=False,
                           sync_dist=False)

    def on_fit_end(self, trainer, pl_module):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
