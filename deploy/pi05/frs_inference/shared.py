"""Deployment adapter for the shared 20D, four-token tactile flow decoder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial

import jax
import jax.numpy as jnp
from flax import nnx

from utils.tr_decoder import TactileConditionedFlowDecoder

from .integration import euler_integrate_velocity, fireflow_integrate_velocity


def decode_shared(
    model: TactileConditionedFlowDecoder,
    batch: Mapping[str, jax.Array],
    *,
    num_steps: int,
    solver: str = "fireflow",
) -> jax.Array:
    """Mask inactive wrists at every flow evaluation and tactile attention step."""
    if model.config.state_conditioning:
        raise ValueError("Shared tactile FRS uses no state token.")
    if solver not in ("euler", "fireflow"):
        raise ValueError(f"Unsupported shared decoder solver: {solver}")
    token_mask = jnp.asarray(batch["token_mask"], dtype=bool)
    tactile = jnp.where(token_mask[:, None, :, None], batch["tactile"], 0)
    condition = model.encode_condition(tactile)
    action_mask = jnp.asarray(batch["action_mask"])[:, None, :]

    def velocity(x, t):
        return model.velocity_from_condition(x * action_mask, t, condition, token_mask) * action_mask

    integrate = fireflow_integrate_velocity if solver == "fireflow" else euler_integrate_velocity
    return integrate(velocity, batch["x_base"] * action_mask, num_steps=num_steps)


def repair_native_actions(
    model: TactileConditionedFlowDecoder,
    x_base: jax.Array,
    tactile: jax.Array,
    *,
    active_wrists: Sequence[str],
    predicted_action: jax.Array | None = None,
    num_steps: int = 10,
    solver: str = "fireflow",
) -> jax.Array:
    """Map native 10/20/32D latents through shared FRS and restore native width.

    ``x_base`` is the source VLA's reverse-integrated latent in normalized space.
    Two tactile streams are the right wrist's two faces; four streams are ordered
    left-wrist faces then right-wrist faces, matching the training checkpoints.
    Inactive and padded coordinates come from the frozen ``predicted_action``.
    Keep ``active_wrists`` (as a tuple), ``num_steps`` and ``solver`` static when
    wrapping this function with ``nnx.jit``. Tensor operations stay on device.
    """
    wrists = tuple(active_wrists)
    if not wrists or len(set(wrists)) != len(wrists) or any(wrist not in ("left", "right") for wrist in wrists):
        raise ValueError(f"Invalid active_wrists: {wrists}")
    x_base = jnp.asarray(x_base, dtype=jnp.float32)
    tactile = jnp.asarray(tactile, dtype=jnp.float32)
    if x_base.ndim != 3 or x_base.shape[-1] not in (10, 20, 32):
        raise ValueError(f"Expected native action latents [B, T, 10/20/32], got {x_base.shape}.")
    if tactile.ndim != 4 or tactile.shape[0] != x_base.shape[0] or tactile.shape[-2] not in (2, 4):
        raise ValueError(f"Expected tactile features [B, T, 2/4, D], got {tactile.shape}.")
    native_width = x_base.shape[-1]
    if native_width == 10 and wrists != ("right",):
        raise ValueError("Native 10D actions can only supply the physical right wrist.")
    if tactile.shape[-2] == 2 and "left" in wrists:
        raise ValueError("Two tactile streams only supply the physical right wrist.")
    if predicted_action is None and (native_width == 32 or (native_width == 20 and len(wrists) != 2)):
        raise ValueError("The frozen VLA predicted_action endpoint is required to restore idle/padded coordinates.")
    if predicted_action is not None:
        predicted_action = jnp.asarray(predicted_action, dtype=jnp.float32)
        if predicted_action.shape != x_base.shape:
            raise ValueError(f"Expected predicted_action shape {x_base.shape}, got {predicted_action.shape}.")

    active = jnp.asarray(["left" in wrists, "right" in wrists])
    action_mask = jnp.broadcast_to(jnp.repeat(active, 10), (x_base.shape[0], 20))
    token_mask = jnp.broadcast_to(jnp.repeat(active, 2), (x_base.shape[0], 4))
    canonical_x = jnp.concatenate((jnp.zeros_like(x_base), x_base), axis=-1) if native_width == 10 else x_base[..., :20]
    canonical_tactile = (
        jnp.concatenate((jnp.zeros_like(tactile), tactile), axis=-2) if tactile.shape[-2] == 2 else tactile
    )
    batch = {
        "x_base": jnp.where(action_mask[:, None, :], canonical_x, 0),
        "tactile": jnp.where(token_mask[:, None, :, None], canonical_tactile, 0),
        "action_mask": action_mask,
        "token_mask": token_mask,
    }
    repaired = decode_shared(model, batch, num_steps=num_steps, solver=solver)
    if native_width == 10:
        return repaired[..., 10:20]
    native = x_base if predicted_action is None else predicted_action
    physical = jnp.where(action_mask[:, None, :], repaired, native[..., :20])
    return jnp.concatenate((physical, native[..., 20:]), axis=-1)


@partial(nnx.jit, static_argnames=("active_wrists", "num_steps", "solver"))
def infer_shared_actions(
    model: TactileConditionedFlowDecoder,
    x_base: jax.Array,
    tactile: jax.Array,
    *,
    active_wrists: tuple[str, ...],
    predicted_action: jax.Array | None = None,
    num_steps: int = 10,
    solver: str = "fireflow",
) -> jax.Array:
    """Reuse a compiled shared decoder across online inference calls."""
    return repair_native_actions(
        model,
        x_base,
        tactile,
        active_wrists=active_wrists,
        predicted_action=predicted_action,
        num_steps=num_steps,
        solver=solver,
    )
