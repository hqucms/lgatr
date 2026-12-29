import pytest
import torch

from lgatr.interface import from_lightcone, get_lightcone_frame, to_lightcone
from lgatr.layers.slim_layers import (
    SlimBlock,
    SlimDropout,
    SlimGLU,
    SlimLinear,
    SlimMix,
    SlimMLP,
    SlimRMSNorm,
    SlimSelfAttention,
)
from lgatr.nets.slim import LGATrSlim
from tests.helpers import BATCH_DIMS, STRICT_TOLERANCES, TOLERANCES, check_equivariance

# (in_v, out_v, in_s, out_s), covering the zero-channel edges on every slot.
CHANNELS = [
    (5, 1, 4, 2),
    (1, 4, 0, 2),
    (9, 3, 4, 0),
    (2, 7, 0, 0),
    (0, 1, 2, 3),
    (3, 0, 2, 3),
    (0, 0, 2, 3),
]
NONLINEARITIES = ["relu", "sigmoid", "tanh", "gelu", "silu"]

# Channels and nonlinearity cannot interact, so sweep them as a union rather than a product.
GLU_CASES = [(*channels, "sigmoid") for channels in CHANNELS]
GLU_CASES += [
    (*CHANNELS[0], nonlinearity) for nonlinearity in NONLINEARITIES if nonlinearity != "sigmoid"
]

LINEAR_CASES = [(*channels, "default") for channels in CHANNELS] + [(*CHANNELS[0], "small")]


@pytest.mark.parametrize("dropout_prob", [0.1, 0.5])
def test_SlimDropout_equivariance(dropout_prob: float) -> None:
    # SlimDropout preserves shapes and is SO(1, 3)-equivariant at eval time.
    layer = SlimDropout(dropout_prob)

    v = torch.randn(*BATCH_DIMS[:-1], 4, BATCH_DIMS[-1])
    s = torch.randn(*BATCH_DIMS)

    # shape and determinism in train mode (same seed -> same output; exercises the actual
    # dropout path, which is skipped in eval mode)
    layer.train()
    torch.manual_seed(0)
    train_v1, train_s1 = layer(v, scalars=s)
    torch.manual_seed(0)
    train_v2, train_s2 = layer(v, scalars=s)
    assert train_v1.shape == v.shape
    assert train_s1.shape == s.shape
    torch.testing.assert_close(train_v1, train_v2, **TOLERANCES)
    torch.testing.assert_close(train_s1, train_s2, **TOLERANCES)

    # shape at eval time
    layer.eval()
    outputs_v, outputs_s = layer(v, scalars=s)
    assert outputs_v.shape == v.shape
    assert outputs_s.shape == s.shape

    check_equivariance(
        layer, batch_dims=BATCH_DIMS, fn_kwargs=dict(scalars=s), vector_dim=-2, **TOLERANCES
    )


@pytest.mark.parametrize("zero_channels", [None, "v", "s"])
def test_SlimRMSNorm_equivariance(zero_channels: str | None) -> None:
    # SlimRMSNorm preserves shapes and is SO(1, 3)-equivariant, including the zero-channel edge
    # cases where the affine weight is frozen (weight.numel() == 0).
    v_channels = 0 if zero_channels == "v" else BATCH_DIMS[-1]
    s_channels = 0 if zero_channels == "s" else BATCH_DIMS[-1]
    layer = SlimRMSNorm(v_channels, s_channels)
    if zero_channels == "v":
        assert not layer.weight_v.requires_grad
    if zero_channels == "s":
        assert not layer.weight_s.requires_grad

    v = torch.randn(*BATCH_DIMS[:-1], 4, v_channels)
    s = torch.randn(*BATCH_DIMS[:-1], s_channels)
    outputs_v, outputs_s = layer(v, scalars=s)
    assert outputs_v.shape == v.shape
    assert outputs_s.shape == s.shape

    check_equivariance(
        layer,
        batch_dims=(*BATCH_DIMS[:-1], v_channels),
        fn_kwargs=dict(scalars=s),
        vector_dim=-2,
        **TOLERANCES,
    )


def test_SlimRMSNorm_values() -> None:
    # Vectors are normalized by the joint RMS over vectors and scalars, scalars by their own RMS,
    # so rescaling the vectors leaves the scalar outputs unchanged.
    v_channels, s_channels = 8, 6
    layer = SlimRMSNorm(v_channels, s_channels, elementwise_affine=False).double()
    v = torch.randn(*BATCH_DIMS[:-1], 4, v_channels, dtype=torch.float64)
    s = torch.randn(*BATCH_DIMS[:-1], s_channels, dtype=torch.float64)
    metric = torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=torch.float64)

    outputs_v, outputs_s = layer(v, s)
    v_squared_norm = (metric[:, None] * v.square()).sum(-2).abs()
    joint = (v_squared_norm.sum(-1) + s.square().sum(-1)) / (v_channels + s_channels)
    expected_v = v / (joint + layer.epsilon).sqrt()[..., None, None]
    expected_s = s / (s.square().mean(-1, keepdim=True) + layer.epsilon).sqrt()
    torch.testing.assert_close(outputs_v, expected_v, **STRICT_TOLERANCES)
    torch.testing.assert_close(outputs_s, expected_s, **STRICT_TOLERANCES)
    torch.testing.assert_close(layer(1e3 * v, s)[1], outputs_s, **STRICT_TOLERANCES)


@pytest.mark.parametrize("lightcone", [False, True])
def test_SlimRMSNorm_float16(lightcone: bool) -> None:
    # The norm is correct in float16 even if terms of the Minkowski product exceed its range.
    layer = SlimRMSNorm(8, 6, elementwise_affine=False, lightcone=lightcone)
    v = (1e3 * torch.randn(*BATCH_DIMS[:-1], 4, 8)).half()
    s = torch.randn(*BATCH_DIMS[:-1], 6).half()
    outputs_v, _ = layer(v, s)
    torch.testing.assert_close(outputs_v, layer(v.float(), s.float())[0].half())


@pytest.mark.parametrize("v_channels,s_channels", [(4, 9), (9, 4)])
def test_SlimMix(v_channels: int, s_channels: int) -> None:
    # SlimMix adds <v, v> and s * v on the shared channels and leaves the others unchanged.
    v = torch.randn(*BATCH_DIMS, 4, v_channels)
    s = torch.randn(*BATCH_DIMS, s_channels)
    outputs_v, outputs_s = SlimMix()(v, s)

    shared = min(v_channels, s_channels)
    metric = torch.tensor([1.0, -1.0, -1.0, -1.0])
    expected_v, expected_s = v.clone(), s.clone()
    expected_v[..., :shared] += s[..., None, :shared] * v[..., :shared]
    expected_s[..., :shared] += (metric[:, None] * v.square()).sum(-2)[..., :shared]
    torch.testing.assert_close(outputs_v, expected_v, **TOLERANCES)
    torch.testing.assert_close(outputs_s, expected_s, **TOLERANCES)


@pytest.mark.parametrize("in_v,out_v,in_s,out_s,nonlinearity", GLU_CASES)
def test_SlimGLU_equivariance(
    in_v: int, out_v: int, in_s: int, out_s: int, nonlinearity: str
) -> None:
    # SlimGLU produces the right output shapes and is SO(1, 3)-equivariant.
    layer = SlimGLU(
        in_v_channels=in_v,
        out_v_channels=out_v,
        in_s_channels=in_s,
        out_s_channels=out_s,
        nonlinearity=nonlinearity,
    )
    s = torch.randn(*BATCH_DIMS, in_s)
    v = torch.randn(*BATCH_DIMS, 4, in_v)
    outputs_v, outputs_s = layer(v, s)
    assert outputs_v.shape == (*BATCH_DIMS, 4, out_v)
    assert outputs_s.shape == (*BATCH_DIMS, out_s)

    check_equivariance(
        layer,
        batch_dims=(*BATCH_DIMS, in_v),
        fn_kwargs=dict(scalars=s),
        vector_dim=-2,
        **TOLERANCES,
    )


@pytest.mark.parametrize("in_v,out_v,in_s,out_s,initialization", LINEAR_CASES)
def test_SlimLinear_equivariance(
    in_v: int, out_v: int, in_s: int, out_s: int, initialization: str
) -> None:
    # SlimLinear produces the right output shapes and is SO(1, 3)-equivariant.
    layer = SlimLinear(
        in_v_channels=in_v,
        out_v_channels=out_v,
        in_s_channels=in_s,
        out_s_channels=out_s,
        initialization=initialization,
    )
    s = torch.randn(*BATCH_DIMS, in_s)
    v = torch.randn(*BATCH_DIMS, 4, in_v)
    outputs_v, outputs_s = layer(v, s)
    assert outputs_v.shape == (*BATCH_DIMS, 4, out_v)
    assert outputs_s.shape == (*BATCH_DIMS, out_s)

    check_equivariance(
        layer,
        batch_dims=(*BATCH_DIMS, in_v),
        fn_kwargs=dict(scalars=s),
        vector_dim=-2,
        **TOLERANCES,
    )


@pytest.mark.parametrize("in_v,out_v,in_s,out_s", CHANNELS[:4])
def test_SlimLinear_initialization(
    in_v: int, out_v: int, in_s: int, out_s: int, var_tolerance: float = 10.0
) -> None:
    # SlimLinear maps unit-variance inputs to roughly unit-variance outputs.
    layer = SlimLinear(
        in_v_channels=in_v, out_v_channels=out_v, in_s_channels=in_s, out_s_channels=out_s
    )

    inputs_v = torch.randn(100, 4, in_v)
    inputs_s = torch.randn(100, in_s)
    outputs_v, outputs_s = layer(inputs_v, inputs_s)

    v_mean = outputs_v.detach().to(torch.float64).mean(dim=(0, -1))
    v_var = outputs_v.detach().to(torch.float64).var(dim=(0, -1))
    target_mean = torch.zeros_like(v_mean)
    target_var = torch.ones_like(v_var) / 3.0
    assert torch.all(v_mean > target_mean - 0.3)
    assert torch.all(v_mean < target_mean + 0.3)
    assert torch.all(v_var > target_var / var_tolerance)
    assert torch.all(v_var < target_var * var_tolerance)

    if out_s > 0 and in_s > 0:
        s_mean = outputs_s.detach().to(torch.float64).mean().item()
        s_var = outputs_s.detach().to(torch.float64).var().item()

        assert -1.0 < s_mean < 1.0
        assert 1.0 / var_tolerance < s_var < 1.0 * var_tolerance


@pytest.mark.parametrize("num_heads,attn_ratio", [(2, 1), (1, 2)])
def test_SlimSelfAttention_equivariance(num_heads: int, attn_ratio: int) -> None:
    # SlimSelfAttention preserves shapes and is SO(1, 3)-equivariant.
    v_channels, s_channels = 24, 14
    layer = SlimSelfAttention(
        v_channels=v_channels,
        s_channels=s_channels,
        num_heads=num_heads,
        attn_ratio=attn_ratio,
    )
    s = torch.randn(*BATCH_DIMS, s_channels)
    v = torch.randn(*BATCH_DIMS, 4, v_channels)
    outputs_v, outputs_s = layer(v, s)
    assert outputs_v.shape == v.shape
    assert outputs_s.shape == s.shape

    check_equivariance(
        layer,
        batch_dims=(*BATCH_DIMS, v_channels),
        fn_kwargs=dict(scalars=s),
        vector_dim=-2,
        **TOLERANCES,
    )


@pytest.mark.parametrize("v_channels,s_channels", [(32, 4), (16, 8)])
@pytest.mark.parametrize("mlp_ratio,num_layers", [(1, 2), (2, 2), (1, 3)])
def test_SlimMLP_equivariance(
    v_channels: int, s_channels: int, mlp_ratio: int, num_layers: int
) -> None:
    # SlimMLP is SO(1, 3)-equivariant.
    layer = SlimMLP(
        v_channels=v_channels,
        s_channels=s_channels,
        mlp_ratio=mlp_ratio,
        num_layers=num_layers,
    )
    s = torch.randn(*BATCH_DIMS, s_channels)

    check_equivariance(
        layer,
        batch_dims=(*BATCH_DIMS, v_channels),
        fn_kwargs=dict(scalars=s),
        vector_dim=-2,
        **TOLERANCES,
    )


@pytest.mark.parametrize("v_channels,s_channels,num_heads", [(32, 4, 1), (16, 8, 4)])
@pytest.mark.parametrize("dropout_prob", [None, 0.5])
@pytest.mark.parametrize("norm_elementwise_affine", [False, True])
@pytest.mark.parametrize("mix_streams", [False, True])
def test_SlimBlock_equivariance(
    v_channels: int,
    s_channels: int,
    num_heads: int,
    dropout_prob: float | None,
    norm_elementwise_affine: bool,
    mix_streams: bool,
) -> None:
    # SlimBlock is SO(1, 3)-equivariant at eval time.
    layer = SlimBlock(
        v_channels=v_channels,
        s_channels=s_channels,
        num_heads=num_heads,
        dropout_prob=dropout_prob,
        norm_elementwise_affine=norm_elementwise_affine,
        mix_streams=mix_streams,
    )
    layer.eval()
    s = torch.randn(*BATCH_DIMS, s_channels)

    check_equivariance(
        layer,
        batch_dims=(*BATCH_DIMS, v_channels),
        fn_kwargs=dict(scalars=s),
        vector_dim=-2,
        **TOLERANCES,
    )


@pytest.mark.parametrize(
    "in_v_channels,in_s_channels,out_v_channels,out_s_channels",
    [
        (4, 3, 9, 2),
        (2, 9, 0, 3),
        (3, 5, 7, 0),
        (8, 3, 0, 0),
    ],
)
@pytest.mark.parametrize("hidden_v_channels,hidden_s_channels,num_heads", [(32, 4, 1), (16, 8, 4)])
@pytest.mark.parametrize("num_blocks,checkpoint_blocks", [(1, False), (2, True)])
@pytest.mark.parametrize("norm_elementwise_affine", [False, True])
def test_LGATrSlim_equivariance(
    in_v_channels: int,
    in_s_channels: int,
    out_v_channels: int,
    out_s_channels: int,
    hidden_v_channels: int,
    hidden_s_channels: int,
    num_heads: int,
    num_blocks: int,
    checkpoint_blocks: bool,
    norm_elementwise_affine: bool,
) -> None:
    # LGATrSlim (full network) preserves shapes and is SO(1, 3)-equivariant at eval time. The
    # layer is in eval mode, so dropout_prob would not change anything and is fixed here.
    layer = LGATrSlim(
        in_v_channels=in_v_channels,
        out_v_channels=out_v_channels,
        hidden_v_channels=hidden_v_channels,
        in_s_channels=in_s_channels,
        out_s_channels=out_s_channels,
        hidden_s_channels=hidden_s_channels,
        num_blocks=num_blocks,
        num_heads=num_heads,
        dropout_prob=0.5,
        checkpoint_blocks=checkpoint_blocks,
        norm_elementwise_affine=norm_elementwise_affine,
    )
    layer.eval()
    s = torch.randn(*BATCH_DIMS, in_s_channels)
    v = torch.randn(*BATCH_DIMS, in_v_channels, 4)
    outputs_v, outputs_s = layer(v, s)
    assert outputs_v.shape == (*BATCH_DIMS, out_v_channels, 4)
    assert outputs_s.shape == (*BATCH_DIMS, out_s_channels)

    check_equivariance(
        layer, batch_dims=(*BATCH_DIMS, in_v_channels), fn_kwargs=dict(scalars=s), **TOLERANCES
    )


def _outputs_and_grads(model, *inputs):
    outputs_v, outputs_s = model(*inputs)
    (outputs_v.square().sum() + outputs_s.square().sum()).backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    return outputs_v.detach(), outputs_s.detach(), grads


@pytest.mark.parametrize("mix_streams", [False, True])
def test_LGATrSlim_lightcone_matches_cartesian(mix_streams: bool) -> None:
    # The light-cone coordinates are an exact change of basis: with the same weights, a network
    # fed the mapped vectors computes the same function and gradients, up to rounding.
    channels = dict(
        in_v_channels=2,
        out_v_channels=2,
        hidden_v_channels=8,
        in_s_channels=3,
        out_s_channels=3,
        hidden_s_channels=8,
        num_blocks=2,
        num_heads=2,
        mix_streams=mix_streams,
    )
    cartesian = LGATrSlim(**channels).double().eval()
    for block in cartesian.blocks:
        # the "small" init of the qkv projection hides most of the attention
        block.attention.linear_in.reset_parameters("default")
    lightcone = LGATrSlim(**channels, lightcone=True).double().eval()
    lightcone.load_state_dict(cartesian.state_dict())

    s = torch.randn(*BATCH_DIMS, channels["in_s_channels"], dtype=torch.float64)
    v = torch.randn(*BATCH_DIMS, channels["in_v_channels"], 4, dtype=torch.float64)
    frame = get_lightcone_frame(v.sum(dim=(-3, -2)))[..., None, None, :, :]

    # the frame is orthogonal, so the loss is the same in both coordinates
    outputs_v, outputs_s, grads = _outputs_and_grads(cartesian, v, s)
    outputs_v_lc, outputs_s_lc, grads_lc = _outputs_and_grads(lightcone, to_lightcone(v, frame), s)
    torch.testing.assert_close(from_lightcone(outputs_v_lc, frame), outputs_v, **STRICT_TOLERANCES)
    torch.testing.assert_close(outputs_s_lc, outputs_s, **STRICT_TOLERANCES)
    torch.testing.assert_close(grads_lc, grads, **STRICT_TOLERANCES)


def test_SlimLinear_float16() -> None:
    # Inputs pushed to inf by dropout or fake quantization are saturated.
    layer = SlimLinear(8, 8, 8, 8).half()
    v = torch.full((*BATCH_DIMS, 4, 8), torch.inf).half()
    s = torch.full((*BATCH_DIMS, 8), torch.inf).half()
    outputs_v, outputs_s = layer(v, s)
    assert outputs_v.isfinite().all() and outputs_s.isfinite().all()


@pytest.mark.parametrize("lightcone", [False, True])
@pytest.mark.parametrize("mix_streams", [False, True])
@pytest.mark.parametrize("autocast", [False, True])
def test_SlimBlock_float16(autocast: bool, mix_streams: bool, lightcone: bool) -> None:
    # Large massless vectors, which the norm does not shrink, saturate instead of turning into NaN.
    layer = SlimBlock(8, 8, num_heads=2, mix_streams=mix_streams, lightcone=lightcone)
    if not autocast:
        layer = layer.half()
    v = torch.zeros(*BATCH_DIMS, 4, 8)
    v[..., [0] if lightcone else [0, 3], :] = 4e4
    s = torch.randn(*BATCH_DIMS, 8)
    with torch.autocast("cpu", torch.float16, enabled=autocast):
        outputs_v, outputs_s = layer(v.half(), s.half())
    assert outputs_v.isfinite().all() and outputs_s.isfinite().all()
