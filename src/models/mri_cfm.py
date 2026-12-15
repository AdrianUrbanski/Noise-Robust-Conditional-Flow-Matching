"""Stage-one CFM conditioned on a complex zero-filled MRI reconstruction."""

from collections.abc import Iterable
from contextlib import nullcontext
from itertools import pairwise
from typing import Literal

import torch

from src.models.cfm import CFMModel


class MRICFMModel(CFMModel):
    """Learn ``Y1 | ZF`` using the existing stage-one flow-matching objective.

    ``noisy`` and ``condition`` are real tensors with channels [real, imaginary].
    The backbone receives [state.real, state.imag, ZF.real, ZF.imag] and returns
    two velocity channels. Configure it with ``in_channels=4`` and
    ``vel_out_channels=2``, and configure this model with
    ``image_shape=(2, 320, 320)``. The prior remains standard Gaussian in the
    two state channels. The condition stays fixed throughout each trajectory.

    The training objective, optimizer, schedule, and EMA implementation are
    inherited unchanged from :class:`CFMModel`.
    """

    _condition: torch.Tensor | None = None

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        # Architecture settings are not parameters. Keep them with each
        # checkpoint so old and stabilized weights use the correct forward pass.
        checkpoint["mri_model_config"] = {
            "version": 2,
            "max_resample_gain": getattr(self.model, "max_resample_gain", None),
        }

    def _predict(
        self,
        xt: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if condition is None:
            condition = self._condition
        if condition is None:
            raise ValueError("MRI prediction requires a zero-filled condition.")
        if condition.shape != xt.shape:
            raise ValueError(
                f"Condition and state must have identical shapes; got "
                f"{tuple(condition.shape)} and {tuple(xt.shape)}."
            )
        out = self.model(torch.cat((xt, condition), dim=1), t)
        velocity = out["velocity"] if isinstance(out, dict) else out
        if velocity.shape != xt.shape:
            raise ValueError(
                f"MRI velocity must have shape {tuple(xt.shape)}; got "
                f"{tuple(velocity.shape)}. Set the backbone's vel_out_channels=2."
            )
        return velocity

    def training_step(self, batch, batch_idx):
        previous_condition = self._condition
        self._condition = batch["condition"]
        try:
            return super().training_step(batch, batch_idx)
        finally:
            self._condition = previous_condition

    @torch.no_grad()
    def generate(
        self,
        condition: torch.Tensor,
        timesteps: Iterable[float] | None = None,
        solver: Literal["euler", "heun"] = "euler",
        *,
        n_steps: int = 50,
        generator: torch.Generator | None = None,
        seed: int | None = None,
        use_ema: bool = True,
    ) -> torch.Tensor:
        """Integrate a standard Gaussian prior with a fixed zero-filled image.

        Uses the existing CFM Euler/Heun updates and default terminal time
        0.9999. ``seed`` creates a local generator, so periodic reconstructions
        can use the same prior without disturbing the training random stream.
        A supplied ``generator`` must belong to this model's device. Explicit
        ``timesteps`` override ``n_steps``.
        """
        if condition.ndim != 4 or tuple(condition.shape[1:]) != tuple(self.image_shape):
            raise ValueError(
                f"Expected condition shape [B, {', '.join(map(str, self.image_shape))}], "
                f"got {tuple(condition.shape)}."
            )
        if not condition.is_floating_point():
            raise ValueError("Represent complex conditions as real and imaginary float channels.")
        if solver not in ("euler", "heun"):
            raise ValueError("MRI sampling supports solver='euler' or solver='heun'.")
        if generator is not None and seed is not None:
            raise ValueError("Pass either generator or seed, not both.")
        if timesteps is None:
            if not isinstance(n_steps, int) or n_steps < 1:
                raise ValueError("n_steps must be a positive integer.")
            times = [0.9999 * i / n_steps for i in range(n_steps + 1)]
        else:
            times = [float(t) for t in timesteps]
        if (
            len(times) < 2
            or times[0] != 0.0
            or not all(0.0 <= t <= 1.0 for t in times)
            or not all(a < b for a, b in pairwise(times))
        ):
            raise ValueError("timesteps must start at 0 and increase strictly within [0, 1].")

        parameter = next(self.model.parameters(), None)
        dtype = parameter.dtype if parameter is not None else condition.dtype
        condition = condition.to(device=self.device, dtype=dtype)
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        x = torch.randn(
            condition.shape, device=self.device, dtype=dtype, generator=generator
        )
        was_training = self.training
        self.eval()
        try:
            with self._use_ema_weights() if use_ema else nullcontext():
                for i, (t_val, t_next_val) in enumerate(pairwise(times)):
                    dt = t_next_val - t_val
                    t = torch.full((x.shape[0],), t_val, device=x.device, dtype=x.dtype)
                    velocity = self._predict(x, t, condition)
                    # Match CFMModel: use the Euler update for the final step.
                    if solver == "heun" and i < len(times) - 2:
                        t_next = torch.full_like(t, t_next_val)
                        next_velocity = self._predict(x + dt * velocity, t_next, condition)
                        velocity = (velocity + next_velocity) / 2
                    x = x + dt * velocity
            return x
        finally:
            self.train(was_training)
