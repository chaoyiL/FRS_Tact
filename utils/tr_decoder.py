"""π0.5 TacFRS 训练和部署共用的动作解码器与残差推理。"""

from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
from flax import nnx

Array = jax.Array
DEFAULT_GRU_HIDDEN_DIM = 256
DEFAULT_RESNET_EMBEDDING_DIM = 512
DECODER_INPUT_VERSION = 2


@dataclasses.dataclass(frozen=True)
class DecoderConfig:
    action_dim: int
    action_horizon: int
    tactile_window: int
    gru_hidden_dim: int = DEFAULT_GRU_HIDDEN_DIM
    resnet_embedding_dim: int = DEFAULT_RESNET_EMBEDDING_DIM
    model_dim: int = 128
    depth: int = 4
    num_heads: int = 4
    mlp_ratio: int = 4
    num_tactile_tokens: int = 4
    state_conditioning: bool = False
    state_dim: int = 0
    decoder_input_version: int = DECODER_INPUT_VERSION
    output_mode: str = "flow"
    condition_mode: str = "tactile_state"
    residual_bound: float = 0.5
    tactile_token_identity: bool = False

    def __post_init__(self) -> None:
        if min(
            self.action_dim,
            self.action_horizon,
            self.tactile_window,
            self.gru_hidden_dim,
            self.resnet_embedding_dim,
            self.model_dim,
            self.depth,
            self.num_heads,
            self.mlp_ratio,
            self.num_tactile_tokens,
        ) <= 0:
            raise ValueError("All decoder dimensions must be positive.")
        if self.model_dim % self.num_heads:
            raise ValueError(
                f"model_dim ({self.model_dim}) must be divisible by num_heads ({self.num_heads})."
            )
        if self.state_conditioning and self.state_dim <= 0:
            raise ValueError("state_dim must be positive when state_conditioning is enabled.")
        if self.decoder_input_version != DECODER_INPUT_VERSION:
            raise ValueError(
                f"decoder_input_version must be {DECODER_INPUT_VERSION}, "
                f"got {self.decoder_input_version}."
            )
        if self.output_mode not in ("flow", "learned_residual_gate", "direct_residual"):
            raise ValueError(f"unsupported decoder output_mode: {self.output_mode!r}")
        if self.condition_mode not in ("tactile_state", "state_only", "tactile_state_plan"):
            raise ValueError(f"unsupported decoder condition_mode: {self.condition_mode!r}")
        if self.condition_mode != "tactile_state" and not self.state_conditioning:
            raise ValueError("state_only and tactile_state_plan require state conditioning")
        if self.output_mode != "flow" and self.condition_mode != "tactile_state":
            raise ValueError("non-flow outputs require tactile_state conditioning")
        if not math.isfinite(self.residual_bound) or self.residual_bound <= 0.0:
            raise ValueError(
                f"residual_bound must be finite and positive, got {self.residual_bound}"
            )
        if self.output_mode == "learned_residual_gate" and self.action_dim not in (9, 10, 18, 20):
            raise ValueError("learned_residual_gate requires action_dim=9, 10, 18 or 20")

    @property
    def tactile_token_dim(self) -> int:
        """Cross-attn token feature size (== GRU hidden dim)."""

        return self.gru_hidden_dim


def sinusoidal_embedding(x: Array, dim: int, max_period: float = 10_000.0) -> Array:
    half = dim // 2
    frequencies = jnp.exp(-math.log(max_period) * jnp.arange(half) / max(half - 1, 1))
    arguments = x[..., None] * frequencies
    embedding = jnp.concatenate([jnp.sin(arguments), jnp.cos(arguments)], axis=-1)
    if dim % 2:
        embedding = jnp.pad(embedding, [(0, 0)] * x.ndim + [(0, 1)])
    return embedding


def sequence_position_embedding(length: int, dim: int) -> Array:
    return sinusoidal_embedding(jnp.arange(length, dtype=jnp.float32), dim)


class TimeMLP(nnx.Module):
    def __init__(self, dim: int, *, rngs: nnx.Rngs):
        self.dim = dim
        self.fc1 = nnx.Linear(dim, 4 * dim, rngs=rngs)
        self.fc2 = nnx.Linear(4 * dim, dim, rngs=rngs)

    def __call__(self, t: Array) -> Array:
        hidden = nnx.silu(self.fc1(sinusoidal_embedding(t, self.dim)))
        return self.fc2(hidden)


class SharedTactileGRU(nnx.Module):
    """Shared single-layer GRU: ``[B, T, D] → [B, H]`` final hidden."""

    def __init__(self, input_dim: int, hidden_dim: int, *, rngs: nnx.Rngs):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.cell = nnx.GRUCell(input_dim, hidden_dim, rngs=rngs)

    def __call__(self, xs: Array) -> Array:
        if xs.ndim != 3:
            raise ValueError(f"Expected GRU inputs [B, T, D], got {xs.shape}.")
        if xs.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected input_dim={self.input_dim}, got {xs.shape[-1]}."
            )
        batch_size = xs.shape[0]
        carry = jnp.zeros((batch_size, self.hidden_dim), dtype=xs.dtype)
        xs_time_major = jnp.swapaxes(xs, 0, 1)  # [T, B, D]

        def step(carry_t: Array, x_t: Array) -> tuple[Array, Array]:
            new_carry, output = self.cell(carry_t, x_t)
            return new_carry, output

        final_carry, _ = jax.lax.scan(step, carry, xs_time_major)
        return final_carry


class ConditionedTransformerBlock(nnx.Module):
    """Self-attn on action tokens, then cross-attn to tactile tokens, then MLP."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: int, *, rngs: nnx.Rngs):
        self.norm_self = nnx.LayerNorm(dim, rngs=rngs)
        self.self_attention = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=dim,
            qkv_features=dim,
            out_features=dim,
            dropout_rate=0.0,
            decode=False,
            rngs=rngs,
        )
        self.norm_cross_q = nnx.LayerNorm(dim, rngs=rngs)
        self.norm_cross_kv = nnx.LayerNorm(dim, rngs=rngs)
        self.cross_attention = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=dim,
            qkv_features=dim,
            out_features=dim,
            dropout_rate=0.0,
            decode=False,
            rngs=rngs,
        )
        self.norm_mlp = nnx.LayerNorm(dim, rngs=rngs)
        hidden_dim = mlp_ratio * dim
        self.fc1 = nnx.Linear(dim, hidden_dim, rngs=rngs)
        self.fc2 = nnx.Linear(hidden_dim, dim, rngs=rngs)

    def __call__(self, x: Array, tactile_tokens: Array, condition_mask: Array | None = None) -> Array:
        self_normalized = self.norm_self(x)
        x = x + self.self_attention(self_normalized, deterministic=True)
        q = self.norm_cross_q(x)
        kv = self.norm_cross_kv(tactile_tokens)
        attention_mask = None if condition_mask is None else condition_mask[:, None, None, :].astype(bool)
        x = x + self.cross_attention(q, kv, kv, mask=attention_mask, deterministic=True)
        mlp_normalized = self.norm_mlp(x)
        return x + self.fc2(nnx.gelu(self.fc1(mlp_normalized)))


class TactileConditionedFlowDecoder(nnx.Module):
    """v_theta(x_t, t, tactile_seq) with shared GRU + per-block tactile cross-attention."""

    def __init__(self, config: DecoderConfig, *, rngs: nnx.Rngs):
        self.config = config
        self.action_in = nnx.Linear(config.action_dim, config.model_dim, rngs=rngs)
        if config.output_mode != "direct_residual":
            self.time_mlp = TimeMLP(config.model_dim, rngs=rngs)
        if config.condition_mode != "state_only":
            self.tactile_gru = SharedTactileGRU(
                config.resnet_embedding_dim,
                config.gru_hidden_dim,
                rngs=rngs,
            )
            self.tactile_proj = nnx.Linear(config.gru_hidden_dim, config.model_dim, rngs=rngs)
        if config.tactile_token_identity and config.condition_mode != "state_only":
            self.tactile_identity = nnx.Param(0.02 * jax.random.normal(rngs.params(), (config.num_tactile_tokens, config.model_dim)))
        if config.state_conditioning:
            self.state_norm = nnx.LayerNorm(config.state_dim, rngs=rngs)
            self.state_fc1 = nnx.Linear(config.state_dim, config.model_dim, rngs=rngs)
            self.state_fc2 = nnx.Linear(config.model_dim, config.model_dim, rngs=rngs)
        if config.condition_mode == "tactile_state_plan":
            self.plan_proj = nnx.Linear(config.action_dim, config.model_dim, rngs=rngs)
        blocks = [
            ConditionedTransformerBlock(
                config.model_dim, config.num_heads, config.mlp_ratio, rngs=rngs
            )
            for _ in range(config.depth)
        ]
        self.blocks = nnx.List(blocks) if hasattr(nnx, "List") else blocks
        self.out_norm = nnx.LayerNorm(config.model_dim, rngs=rngs)
        self.action_out = nnx.Linear(config.model_dim, config.action_dim, rngs=rngs)
        if config.output_mode == "learned_residual_gate":
            self.baseline_proj = nnx.Linear(
                config.resnet_embedding_dim, config.model_dim, rngs=rngs
            )
            self.gate_out = nnx.Linear(config.model_dim, 1, rngs=rngs)

    def encode_tactile_tokens(self, tactile_seq: Array) -> Array:
        """``[B, T, N, D] → [B, N, H]`` via shared GRU over each sensor stream."""

        if tactile_seq.ndim != 4:
            raise ValueError(
                f"Expected tactile_seq with shape [B, T, N, D], got {tactile_seq.shape}."
            )
        batch_size, time_steps, num_streams, embedding_dim = tactile_seq.shape
        if time_steps != self.config.tactile_window:
            raise ValueError(
                f"Expected tactile_window={self.config.tactile_window}, got T={time_steps}."
            )
        if num_streams != self.config.num_tactile_tokens:
            raise ValueError(
                f"Expected {self.config.num_tactile_tokens} tactile streams, got {num_streams}."
            )
        if embedding_dim != self.config.resnet_embedding_dim:
            raise ValueError(
                f"Expected resnet_embedding_dim={self.config.resnet_embedding_dim}, "
                f"got {embedding_dim}."
            )
        # [B, T, N, D] -> [B, N, T, D] -> [B * N, T, D]
        sequences = jnp.transpose(tactile_seq, (0, 2, 1, 3)).reshape(
            batch_size * num_streams, time_steps, embedding_dim
        )
        hidden = self.tactile_gru(sequences)
        return hidden.reshape(batch_size, num_streams, self.config.gru_hidden_dim)

    def encode_state_token(self, state: Array, state_keep_mask: Array | None = None) -> Array:
        if state is None:
            raise ValueError("state is required by this state-conditioned decoder.")
        state = jnp.asarray(state, dtype=jnp.float32)
        if state.ndim != 2 or state.shape[1] != self.config.state_dim:
            raise ValueError(f"Expected state shape [B, {self.config.state_dim}], got {state.shape}.")
        state_token = self.state_fc2(nnx.silu(self.state_fc1(self.state_norm(state))))
        if state_keep_mask is not None:
            state_keep_mask = jnp.asarray(state_keep_mask, dtype=state_token.dtype)
            if state_keep_mask.shape != (state.shape[0],):
                raise ValueError(f"Expected state_keep_mask shape {(state.shape[0],)}, got {state_keep_mask.shape}.")
            state_token = state_token * state_keep_mask[:, None]
        return state_token[:, None, :]

    def encode_condition(
        self,
        tactile_seq: Array | None,
        state: Array | None = None,
        state_keep_mask: Array | None = None,
        *,
        plan: Array | None = None,
    ) -> Array:
        mode = self.config.condition_mode
        if mode != "tactile_state_plan" and plan is not None:
            raise ValueError("plan is only accepted for tactile_state_plan conditioning")
        if mode == "state_only":
            if tactile_seq is not None:
                raise ValueError("state_only requires tactile_seq=None")
            return self.encode_state_token(state, state_keep_mask)
        if tactile_seq is None:
            raise ValueError("tactile_seq is required for tactile conditioning")
        tactile = self.tactile_proj(self.encode_tactile_tokens(tactile_seq))
        if self.config.tactile_token_identity:
            tactile = tactile + self.tactile_identity[...][None, :, :]
        if not self.config.state_conditioning:
            return tactile
        state_token = self.encode_state_token(state, state_keep_mask)
        if state_token.shape[0] != tactile.shape[0]:
            raise ValueError("state and tactile batch sizes differ")
        condition = jnp.concatenate((state_token, tactile), axis=1)
        if mode == "tactile_state_plan":
            expected = (tactile.shape[0], self.config.action_horizon, self.config.action_dim)
            if plan is None or plan.shape != expected:
                raise ValueError(f"Expected plan shape {expected}, got {None if plan is None else plan.shape}.")
            plan_tokens = self.plan_proj(plan) + sequence_position_embedding(self.config.action_horizon, self.config.model_dim)[None, :, :]
            condition = jnp.concatenate((condition, plan_tokens), axis=1)
        return condition

    def __call__(
        self,
        x_t: Array,
        t: Array,
        tactile_seq: Array | None,
        *,
        state: Array | None = None,
        state_keep_mask: Array | None = None,
        plan: Array | None = None,
    ) -> Array:
        if self.config.output_mode == "direct_residual":
            raise ValueError("direct_residual does not provide a velocity head")
        condition = self.encode_condition(tactile_seq, state, state_keep_mask, plan=plan)
        return self.velocity_from_condition(x_t, t, condition)

    def predict_direct_residual(
        self,
        vla_action: Array,
        tactile_seq: Array,
        state: Array | None = None,
        state_keep_mask: Array | None = None,
    ) -> Array:
        """Predict an unbounded residual from the frozen plan and current conditions."""
        if self.config.output_mode != "direct_residual":
            raise ValueError("predict_direct_residual requires output_mode='direct_residual'")
        expected = (tactile_seq.shape[0], self.config.action_horizon, self.config.action_dim)
        if vla_action.shape != expected:
            raise ValueError(f"Expected VLA action shape {expected}, got {vla_action.shape}.")
        condition = self.encode_condition(tactile_seq, state, state_keep_mask)
        hidden = self.action_in(vla_action)
        hidden = hidden + sequence_position_embedding(hidden.shape[1], self.config.model_dim)[None, :, :]
        for block in self.blocks:
            hidden = block(hidden, condition)
        return self.action_out(self.out_norm(hidden))

    def velocity_from_condition(
        self,
        x_t: Array,
        t: Array,
        condition: Array,
        condition_mask: Array | None = None,
    ) -> Array:
        """Predict velocity while reusing already encoded tactile/state tokens."""
        if x_t.ndim != 3:
            raise ValueError(f"Expected x_t with shape [B, T, A], got {x_t.shape}.")
        x = self.action_in(x_t)
        x = x + sequence_position_embedding(x.shape[1], self.config.model_dim)[None, :, :]
        x = x + self.time_mlp(t)[:, None, :]
        for block in self.blocks:
            x = block(x, condition) if condition_mask is None else block(x, condition, condition_mask)
        return self.action_out(self.out_norm(x))

    def predict_residual_gate(
        self,
        vla_action: Array,
        tactile_seq: Array,
        episode_baseline: Array,
        *,
        state: Array | None = None,
        state_keep_mask: Array | None = None,
    ) -> tuple[Array, Array]:
        """Predict a bounded residual and one learned Gate logit per chunk."""

        if self.config.output_mode != "learned_residual_gate":
            raise ValueError(
                "predict_residual_gate requires output_mode='learned_residual_gate'"
            )
        expected_action = (
            tactile_seq.shape[0],
            self.config.action_horizon,
            self.config.action_dim,
        )
        if vla_action.shape != expected_action:
            raise ValueError(
                f"Expected VLA action shape {expected_action}, got {vla_action.shape}."
            )
        expected_baseline = (
            tactile_seq.shape[0],
            self.config.num_tactile_tokens,
            self.config.resnet_embedding_dim,
        )
        if episode_baseline.shape != expected_baseline:
            raise ValueError(
                f"Expected episode baseline shape {expected_baseline}, "
                f"got {episode_baseline.shape}."
            )
        condition = self.encode_condition(tactile_seq, state, state_keep_mask)
        baseline_tokens = self.baseline_proj(episode_baseline)
        condition = jnp.concatenate((condition, baseline_tokens), axis=1)
        hidden = self.action_in(vla_action)
        hidden = hidden + sequence_position_embedding(
            hidden.shape[1], self.config.model_dim
        )[None, :, :]
        for block in self.blocks:
            hidden = block(hidden, condition)
        hidden = self.out_norm(hidden)
        residual = float(self.config.residual_bound) * jnp.tanh(
            self.action_out(hidden)
        )
        gate_logits = self.gate_out(jnp.mean(hidden, axis=1))
        return residual, gate_logits


def apply_learned_residual_gate(
    vla_action: Array,
    residual: Array,
    gate_logits: Array,
) -> Array:
    """Apply one chunk Gate to the selected coordinates of all active wrists."""

    if vla_action.ndim != 3 or vla_action.shape[-1] not in (9, 10, 18, 20):
        raise ValueError("learned residual Gate inference requires VLA actions [B, T, D]")
    expected_residual = vla_action.shape
    if residual.shape != expected_residual:
        raise ValueError(
            f"Expected residual shape {expected_residual}, got {residual.shape}."
        )
    expected_gate = (vla_action.shape[0], 1)
    if gate_logits.shape != expected_gate:
        raise ValueError(
            f"Expected chunk gate logits shape {expected_gate}, got {gate_logits.shape}."
        )
    gate = jax.nn.sigmoid(gate_logits)[:, None, :]
    return vla_action + gate * residual


def infer_learned_residual_gate(
    model: "TactileConditionedFlowDecoder",
    vla_action: Array,
    tactile_seq: Array,
    episode_baseline: Array,
    *,
    state: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Predict and apply a gated residual on compact action coordinates."""

    residual, gate_logits = model.predict_residual_gate(
        vla_action,
        tactile_seq,
        episode_baseline,
        state=state,
    )
    executed = apply_learned_residual_gate(vla_action, residual, gate_logits)
    return executed, residual, gate_logits
