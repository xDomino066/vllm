# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2024 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Transformers modeling backend mixin for Mamba (v1) models.

The Transformers `MambaMixer` keeps its convolution and SSM states in a
`cache_params` object for a single batch. vLLM instead keeps one state slot per
request in its KV cache. Each mixer gets a `TransformersMambaState` layer that
owns the slots: it splits the flattened batch into decode and prefill requests,
hands the mixer a `cache_params` holding the requests' states, and writes the
updated states back to their slots.

Eager mode, TP=1 and PP=1 only (see `TransformersMambaForCausalLMConfig`).
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    get_conv_copy_spec,
    get_temporal_copy_spec,
    is_conv_state_dim_first,
)
from vllm.model_executor.models.transformers.base import Base
from vllm.model_executor.models.utils import maybe_prefix
from vllm.v1.attention.backends.mamba_attn import BaseMambaAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

if TYPE_CHECKING:
    from vllm.config import CacheConfig, ModelConfig
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFunc

logger = init_logger(__name__)

VLLM_STATE_ATTR = "vllm_state"


class _SlotStateCache:
    """Stand-in for the `Cache` methods `MambaMixer.forward` calls, for the
    requests of one call.

    `conv_state` is `(batch, dim, conv_kernel - 1)` and `recurrent_state` is
    `(batch, dim, state_size)`, or `None` when the requests have no prior state.
    The mixer updates them in place when decoding and through the `update_*`
    methods when prefilling.
    """

    def __init__(
        self,
        conv_state: torch.Tensor | None,
        recurrent_state: torch.Tensor | None,
        conv_state_len: int,
    ):
        self.conv_state = conv_state
        self.recurrent_state = recurrent_state
        self.conv_state_len = conv_state_len

    def get_conv_state(self, layer_idx: int, state_idx: int = 0):
        return self.conv_state

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0):
        return self.recurrent_state

    def is_recording_past(self, layer_idx: int) -> bool:
        return False

    def update_conv_state(
        self, conv_states: torch.Tensor, layer_idx: int, state_idx: int = 0, **kwargs
    ) -> torch.Tensor:
        # Return the left context and the new inputs, keep the last inputs
        if self.conv_state is not None:
            conv_states = torch.cat(
                [self.conv_state.to(conv_states.dtype), conv_states], dim=-1
            )
        tail = conv_states[..., -self.conv_state_len :]
        if (missing := self.conv_state_len - tail.shape[-1]) > 0:
            tail = F.pad(tail, (missing, 0))
        self.conv_state = tail
        return conv_states

    def update_recurrent_state(
        self,
        recurrent_states: torch.Tensor,
        layer_idx: int,
        state_idx: int = 0,
        **kwargs,
    ) -> torch.Tensor:
        self.recurrent_state = recurrent_states
        return recurrent_states


class TransformersMambaState(MambaBase, nn.Module):
    """Per-request conv and SSM state slots for one Transformers `MambaMixer`."""

    def __init__(
        self,
        mixer: nn.Module,
        model_config: "ModelConfig",
        cache_config: "CacheConfig",
        static_forward_context: dict[str, nn.Module],
        prefix: str,
    ):
        nn.Module.__init__(self)
        self.intermediate_size: int = mixer.intermediate_size
        self.conv_kernel_size: int = mixer.conv_kernel_size
        self.ssm_state_size: int = mixer.ssm_state_size
        self.model_config = model_config
        self.cache_config = cache_config
        self.prefix = prefix
        self.kv_cache = (torch.tensor([]),)
        if prefix in static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_forward_context[prefix] = self

    def get_state_shape(self) -> tuple[tuple[int, int], tuple[int, int]]:
        (conv_state_shape,) = MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=self.intermediate_size,
            conv_kernel=self.conv_kernel_size,
        )
        return conv_state_shape, (self.intermediate_size, self.ssm_state_size)

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.mamba2_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        # Its builder gives the per-request slots and the decode/prefill split this
        # layer needs, without the chunk metadata of the Mamba2 builder
        return MambaAttentionBackendEnum.SHORT_CONV

    def _states(self) -> tuple[torch.Tensor, torch.Tensor]:
        """`(num_blocks, dim, conv_kernel - 1)` and `(num_blocks, dim, state)`."""
        conv_state, ssm_state = self.kv_cache[:2]
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        return conv_state, ssm_state

    def _load(self, slots: torch.Tensor, dtype: torch.dtype) -> _SlotStateCache:
        conv_state, ssm_state = self._states()
        return _SlotStateCache(
            conv_state[slots].to(dtype), ssm_state[slots], self.conv_kernel_size - 1
        )

    def _store(self, slots: torch.Tensor, cache: _SlotStateCache) -> None:
        conv_state, ssm_state = self._states()
        assert cache.conv_state is not None and cache.recurrent_state is not None
        conv_state[slots] = cache.conv_state.to(conv_state.dtype)
        ssm_state[slots] = cache.recurrent_state.to(ssm_state.dtype)

    def forward(
        self, mixer_forward: Callable[..., torch.Tensor], hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """Run `mixer_forward` on `hidden_states` `[1, num_tokens, hidden_size]`,
        the batch the backend flattens with decode tokens before prefill tokens."""
        attn_metadata = get_forward_context().attn_metadata
        metadata = None
        if attn_metadata is not None:
            assert isinstance(attn_metadata, dict)
            metadata = attn_metadata.get(self.prefix)
        if metadata is None:
            # Profile run: no state, only the output shape matters
            return mixer_forward(hidden_states)
        assert isinstance(metadata, BaseMambaAttentionMetadata)
        assert metadata.num_accepted_tokens is None, "no speculative decoding"
        assert hidden_states.shape[0] == 1

        x = hidden_states[0]
        out = torch.zeros_like(hidden_states)
        num_decodes = metadata.num_decode_tokens
        assert num_decodes == metadata.num_decodes

        if num_decodes > 0:
            # One token per request: batch them, the mixer updates states in place
            assert metadata.state_indices_tensor_d is not None
            slots = metadata.state_indices_tensor_d[:, 0]
            cache = self._load(slots, x.dtype)
            y = mixer_forward(x[:num_decodes, None], cache_params=cache)
            out[0, :num_decodes] = y[:, 0]
            self._store(slots, cache)

        if metadata.num_prefills > 0:
            assert metadata.query_start_loc_p is not None
            assert metadata.state_indices_tensor_p is not None
            assert metadata.has_initial_states_p is not None
            starts = (metadata.query_start_loc_p + num_decodes).tolist()
            has_initial_states = metadata.has_initial_states_p.tolist()
            for i, has_initial_state in enumerate(has_initial_states):
                start, end = starts[i], starts[i + 1]
                slot = metadata.state_indices_tensor_p[i : i + 1]
                if not has_initial_state:
                    # First chunk of a prompt: the mixer starts from zero states
                    cache = _SlotStateCache(None, None, self.conv_kernel_size - 1)
                    y = mixer_forward(x[None, start:end], cache_params=cache)
                    out[0, start:end] = y[0]
                else:
                    # A later chunk: the Transformers scan cannot start from a
                    # state, so feed it one token at a time like a decode
                    logger.warning_once(
                        "Continuing a chunked prefill of a Mamba model token by "
                        "token in the Transformers modeling backend; this is slow."
                    )
                    cache = self._load(slot, x.dtype)
                    for t in range(start, end):
                        y = mixer_forward(x[None, t : t + 1], cache_params=cache)
                        out[0, t] = y[0, 0]
                self._store(slot, cache)
        return out


class MambaMixin(Base):
    """Run Transformers Mamba (v1) models with per-request state slots."""

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple["MambaStateCopyFunc", ...]:
        return get_conv_copy_spec, get_temporal_copy_spec

    @classmethod
    def get_mamba_state_copy_funcs(
        cls, mamba_types: set[MambaAttentionBackendEnum]
    ) -> dict[MambaAttentionBackendEnum, tuple["MambaStateCopyFunc", ...]]:
        return {
            mamba_type: cls.get_mamba_state_copy_func() for mamba_type in mamba_types
        }

    def _decorate_for_torch_compile(self):
        # Eager only: the per-request loop in `TransformersMambaState` is not
        # traceable, and `MambaModel.forward` takes no `position_ids`
        pass

    def _create_attention_instances(self, prefix: str = ""):
        """Create a `TransformersMambaState` for each mixer, instead of `Attention`
        instances, to inform state cache allocation."""
        from transformers.models.mamba.modeling_mamba import MambaMixer

        mixers = [
            (name, module)
            for name, module in self.model.named_modules()
            if isinstance(module, MambaMixer)
        ]
        if len(mixers) != self.text_config.num_hidden_layers:
            raise ValueError(
                f"Found {len(mixers)} Mamba mixers for "
                f"{self.text_config.num_hidden_layers} layers."
            )
        static_forward_context = self.compilation_config.static_forward_context
        for name, mixer in mixers:
            state = TransformersMambaState(
                mixer,
                self.model_config,
                self.cache_config,
                static_forward_context,
                prefix=maybe_prefix(prefix, f"model.{name}.{VLLM_STATE_ATTR}"),
            )
            # In the module tree, like the `Attention` instances of other models
            setattr(mixer, VLLM_STATE_ATTR, state)
            mixer_forward = mixer.forward

            def forward(
                hidden_states,
                cache_params=None,
                attention_mask=None,
                *,
                _state=state,
                _mixer_forward=mixer_forward,
                **kwargs,
            ):
                return _state(_mixer_forward, hidden_states)

            mixer.forward = forward
