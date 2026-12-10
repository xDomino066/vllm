# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The input mutation probe must feed one position channel per M-RoPE section."""

import pytest
from torch import nn

from vllm.model_executor.models.transformers.utils import decoder_mutates_inputs_embeds


class _Decoder(nn.Module):
    """Pre-layer code that, like HunYuan XD-RoPE, indexes every position channel."""

    def __init__(self, num_dims: int, mutate: bool):
        super().__init__()
        self.num_dims, self.mutate = num_dims, mutate
        self.layer = nn.Identity()

    def forward(self, inputs_embeds, position_ids, **kwargs):
        if position_ids.shape[0] != self.num_dims:
            raise RuntimeError(
                f"want {self.num_dims} channels, got {position_ids.shape[0]}"
            )
        if self.mutate:
            inputs_embeds.mul_(1)
        return self.layer(inputs_embeds)


@pytest.mark.parametrize("num_dims", [3, 4])
@pytest.mark.parametrize("mutate", [False, True])
def test_probe_uses_mrope_num_dims(num_dims: int, mutate: bool):
    model = _Decoder(num_dims, mutate)
    assert decoder_mutates_inputs_embeds(model, model.layer, 8, num_dims) is mutate
