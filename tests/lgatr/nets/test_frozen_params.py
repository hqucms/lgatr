import pytest
import torch

from lgatr.layers.attention.config import SelfAttentionConfig
from lgatr.layers.mlp.config import MLPConfig
from lgatr.nets.conditional_slim import ConditionalLGATrSlim
from lgatr.nets.lgatr import LGATr
from lgatr.nets.slim import LGATrSlim


def assert_all_trainable_params_get_grads(net, *inputs):
    outputs = net(*inputs)
    loss = sum(out.float().pow(2).sum() for out in outputs if out is not None and out.numel() > 0)
    loss.backward()
    missing = [name for name, p in net.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing


def assert_frozen_params_are_dead(net, *inputs):
    frozen = [p for p in net.parameters() if not p.requires_grad]
    for p in frozen:
        p.requires_grad_(True)
    outputs = net(*inputs)
    loss = sum(out.float().pow(2).sum() for out in outputs if out is not None and out.numel() > 0)
    loss.backward()
    assert all(p.grad is None or not p.grad.any() for p in frozen)


def test_LGATrSlim_frozen_params() -> None:
    # With out_v_channels=0, exactly the zero-size linear_out.weight_v and the dead vector
    # params of the LAST block (norm2 affine, attention output, MLP) are frozen; the attention
    # vector output only reaches the scalars through norm2, whose scalar outputs ignore vectors.
    # Earlier blocks, the rest of the last block's attention, and all scalar params stay
    # trainable and receive grads.
    net = LGATrSlim(
        in_v_channels=1,
        in_s_channels=5,
        out_v_channels=0,
        out_s_channels=3,
        hidden_v_channels=4,
        hidden_s_channels=8,
        num_blocks=3,
        num_heads=2,
    )
    frozen = {name for name, p in net.named_parameters() if not p.requires_grad}
    assert frozen == {
        "linear_out.weight_v",
        "blocks.2.norm2.weight_v",
        "blocks.2.attention.linear_out.weight_v",
        "blocks.2.mlp.layers.0.linear.weight_v",
        "blocks.2.mlp.layers.1.weight_v",
    }
    inputs = torch.randn(2, 6, 1, 4), torch.randn(2, 6, 5)
    assert_all_trainable_params_get_grads(net, *inputs)
    assert_frozen_params_are_dead(net, *inputs)


def test_ConditionalLGATrSlim_frozen_params() -> None:
    # Same as above, but the pre-MLP norm of the conditional block is norm3, so the dead
    # attention output is the cross-attention one; the self-attention vector output stays
    # alive through the cross-attention logits.
    net = ConditionalLGATrSlim(
        in_v_channels=1,
        v_channels_cond=1,
        out_v_channels=0,
        hidden_v_channels=4,
        in_s_channels=5,
        s_channels_cond=4,
        out_s_channels=3,
        hidden_s_channels=8,
        num_blocks=2,
        num_heads=2,
    )
    frozen = {name for name, p in net.named_parameters() if not p.requires_grad}
    assert frozen == {
        "linear_out.weight_v",
        "blocks.1.norm3.weight_v",
        "blocks.1.crossattention.linear_out.weight_v",
        "blocks.1.mlp.layers.0.linear.weight_v",
        "blocks.1.mlp.layers.1.weight_v",
    }
    inputs = (
        torch.randn(2, 6, 1, 4),
        torch.randn(2, 5, 1, 4),
        torch.randn(2, 6, 5),
        torch.randn(2, 5, 4),
    )
    assert_all_trainable_params_get_grads(net, *inputs)
    assert_frozen_params_are_dead(net, *inputs)


@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize("out_v_channels,out_s_channels", [(0, 3), (2, 0)])
def test_mix_streams_frozen_params(
    conditional: bool, out_v_channels: int, out_s_channels: int
) -> None:
    # With mix_streams, the last norm and attention stay trainable even if one output is empty.
    channels = dict(
        in_v_channels=1,
        in_s_channels=5,
        out_v_channels=out_v_channels,
        out_s_channels=out_s_channels,
        hidden_v_channels=4,
        hidden_s_channels=8,
        num_blocks=2,
        num_heads=2,
        mix_streams=True,
    )
    v, s = torch.randn(2, 6, 1, 4), torch.randn(2, 6, 5)
    if conditional:
        net = ConditionalLGATrSlim(v_channels_cond=1, s_channels_cond=5, **channels)
        inputs = v, v, s, s
    else:
        net = LGATrSlim(**channels)
        inputs = v, s
    assert_all_trainable_params_get_grads(net, *inputs)
    assert_frozen_params_are_dead(net, *inputs)


def test_LGATr_frozen_params() -> None:
    # Full LGATr has no dead tail (every EquiLinear mixes mv and s);
    # only the zero-size params of linear_out are frozen.
    net = LGATr(
        num_blocks=2,
        in_mv_channels=1,
        out_mv_channels=0,
        hidden_mv_channels=4,
        in_s_channels=5,
        out_s_channels=3,
        hidden_s_channels=8,
        attention=SelfAttentionConfig(num_heads=2),
        mlp=MLPConfig(),
    )
    frozen = {name for name, p in net.named_parameters() if not p.requires_grad}
    assert frozen == {
        "linear_out.weight",
        "linear_out.s2mvs.weight",
        "linear_out.s2mvs.bias",
    }
    assert_all_trainable_params_get_grads(net, torch.randn(2, 6, 1, 16), torch.randn(2, 6, 5))
