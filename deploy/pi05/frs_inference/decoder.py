"""单任务与共享 TacFRS 的冻结解码器及流积分。"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx

from utils.tacfrs import TRSpec
from utils.tr_decoder import TactileConditionedFlowDecoder

from ..frs_spec import SharedFRSSpec
from .integration import euler_integrate_velocity, fireflow_integrate_velocity
from .shared import repair_native_actions

Array = jax.Array
FlowSolver = Literal["euler", "fireflow"]


def _decode_actions_unjitted(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    tactile_seq: Array | None,
    *,
    num_steps: int,
    solver: FlowSolver = "euler",
    state: Array | None = None,
    state_keep_mask: Array | None = None,
    plan: Array | None = None,
) -> Array:
    """Decode a compact action whose width matches the TacFRS model."""
    if solver not in ("euler", "fireflow"):
        raise ValueError(f"solver must be 'euler' or 'fireflow', got {solver!r}.")
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}.")
    condition = model.encode_condition(tactile_seq, state, state_keep_mask, plan=plan)
    integrate = euler_integrate_velocity if solver == "euler" else fireflow_integrate_velocity
    return integrate(
        lambda x, t: model.velocity_from_condition(x, t, condition),
        x_base,
        num_steps=num_steps,
    )


decode_actions = nnx.jit(_decode_actions_unjitted, static_argnames=("num_steps", "solver"))
decode_euler = partial(decode_actions, solver="euler")
decode_fireflow = partial(decode_actions, solver="fireflow")


def infer_single_actions(
    model: TactileConditionedFlowDecoder,
    spec: TRSpec,
    x_base: Array,
    tactile: Array | None,
    *,
    frozen_endpoint: Array,
    state: Array | None,
    num_steps: int,
    solver: FlowSolver,
) -> Array:
    """Decode one task and write compact predictions into the native VLA action."""
    endpoint = jnp.asarray(frozen_endpoint, dtype=jnp.float32)
    if endpoint.ndim != 3 or endpoint.shape[-1] <= max(spec.indices):
        raise ValueError(f"TacFRS endpoint cannot supply action indices {spec.indices}: {endpoint.shape}")
    indices = jnp.asarray(spec.indices, dtype=jnp.int32)
    compact_endpoint = jnp.take(endpoint, indices, axis=-1)
    if not spec.uses_tactile:
        tactile = None
    if not spec.uses_flow:
        executed = model.predict_direct_residual(compact_endpoint, tactile, state, None)
    else:
        base = jnp.asarray(x_base, dtype=jnp.float32)
        if base.ndim != 3 or base.shape[-1] <= max(spec.indices):
            raise ValueError(f"TacFRS base cannot supply action indices {spec.indices}: {base.shape}")
        compact_base = jnp.take(base, indices, axis=-1)
        kwargs = {"state": state}
        if spec.uses_plan_condition:
            kwargs["plan"] = compact_endpoint
        executed = _decode_actions_unjitted(
            model, compact_base, tactile, num_steps=num_steps, solver=solver, **kwargs,
        )
    if executed.shape != compact_endpoint.shape:
        raise ValueError(
            f"TacFRS compact output must have shape {compact_endpoint.shape}, got {executed.shape}"
        )
    if spec.predicts_delta:
        executed = compact_endpoint + executed
    return endpoint.at[..., indices].set(executed)


def make_frozen_decoder(
    model: TactileConditionedFlowDecoder,
    spec: TRSpec,
    *,
    num_steps: int,
    solver: FlowSolver,
    active_wrists: tuple[str, ...] = (),
) -> Callable[..., Array]:
    """Snapshot the model and compile the complete per-step decode once.

    The returned function accepts ``(x_base, tactile, *, frozen_endpoint, state)``.
    Model parameters are captured at construction and passed to the compiled
    function as arrays, so subsequent model mutations do not change inference.
    """
    graphdef, weights = nnx.split(model)

    @jax.jit
    def run(weights, x_base, tactile, frozen_endpoint, state):
        model = nnx.merge(graphdef, weights)
        if isinstance(spec, SharedFRSSpec):
            return repair_native_actions(
                model, x_base, tactile, active_wrists=active_wrists,
                predicted_action=frozen_endpoint, num_steps=num_steps, solver=solver,
            )
        return infer_single_actions(
            model, spec, x_base, tactile,
            frozen_endpoint=frozen_endpoint, state=state, num_steps=num_steps, solver=solver,
        )

    def decode(x_base, tactile, *, frozen_endpoint, state):
        return run(weights, x_base, tactile, frozen_endpoint, state)

    return decode
