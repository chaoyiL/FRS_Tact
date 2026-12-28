"""Flow integration for the shared TacFRS decoder."""

from __future__ import annotations

from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx

from utils.tr_decoder import TactileConditionedFlowDecoder

from .integration import fireflow_integrate_velocity

Array = jax.Array
FlowSolver = Literal["euler", "fireflow"]


@partial(nnx.jit, static_argnames=("num_steps",))
def decode_euler(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    tactile_seq: Array,
    *,
    num_steps: int,
    state: Array | None = None,
    state_keep_mask: Array | None = None,
    plan: Array | None = None,
) -> Array:
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}.")
    batch_size = x_base.shape[0]
    dt = jnp.asarray(1.0 / num_steps, dtype=jnp.float32)
    condition = model.encode_condition(tactile_seq, state, state_keep_mask, plan=plan)

    def body(step: int, x_t: Array) -> Array:
        t = jnp.full((batch_size,), step * dt, dtype=jnp.float32)
        return x_t + dt * model.velocity_from_condition(x_t, t, condition)

    return jax.lax.fori_loop(0, num_steps, body, jnp.asarray(x_base, dtype=jnp.float32))


@partial(nnx.jit, static_argnames=("num_steps",))
def decode_fireflow(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    tactile_seq: Array,
    *,
    num_steps: int,
    state: Array | None = None,
    state_keep_mask: Array | None = None,
    plan: Array | None = None,
) -> Array:
    condition = model.encode_condition(tactile_seq, state, state_keep_mask, plan=plan)
    return fireflow_integrate_velocity(
        lambda x, t: model.velocity_from_condition(x, t, condition),
        x_base,
        num_steps=num_steps,
    )


def decode_actions(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    tactile_seq: Array,
    *,
    num_steps: int,
    solver: FlowSolver = "euler",
    state: Array | None = None,
    state_keep_mask: Array | None = None,
    plan: Array | None = None,
) -> Array:
    """Decode a compact action whose width matches the TacFRS model."""
    if solver == "euler":
        return decode_euler(
            model, x_base, tactile_seq, num_steps=num_steps,
            state=state, state_keep_mask=state_keep_mask, plan=plan,
        )
    if solver == "fireflow":
        return decode_fireflow(
            model, x_base, tactile_seq, num_steps=num_steps,
            state=state, state_keep_mask=state_keep_mask, plan=plan,
        )
    raise ValueError(f"solver must be 'euler' or 'fireflow', got {solver!r}.")
