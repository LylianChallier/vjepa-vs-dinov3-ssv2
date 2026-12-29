import pytest
import torch

from src.encoders import ENCODERS
from src.heads import (
    BUDGETS,
    HEADS,
    LINEAR_HEADS,
    FixedLengthError,
    build_head,
    count_params,
    sinusoidal_encoding,
)

DIM, CLASSES = 32, 10
ORDER_FREE = ("mean", "attn_nopos", "attentive")
FIXED_LENGTH = ("concat", "mlp")
EXTENSION_1 = ("mlp", "conv1d", "attn_pos", "attn_nopos", "attentive")
TIMES = ENCODERS["dinov3"].times("orig")

# (tête, T) -> paramètres pour D = 768 et D = 1024, 174 classes : tableau de plan.md, étape 4.
EXPECTED_PARAMS = {
    ("mean", 16): (133_806, 178_350),
    ("halves", 16): (267_438, 356_526),
    ("concat", 16): (2_138_286, 2_850_990),
    ("concat", 8): (1_069_230, 1_425_582),
    ("mlp", 16): (995_014, 1_066_694),
    ("mlp", 8): (605_254, 676_934),
    ("conv1d", 16): (1_035_270, 1_123_334),
    ("gru", 16): (1_032_558, 1_266_030),
    ("attn_nopos", 16): (1_032_110, 1_097_646),
    ("attn_pos", 16): (1_032_110, 1_097_646),
    ("attentive", 16): (1_032_110, 1_097_646),
}


def _head(name: str, tokens: int = 16) -> torch.nn.Module:
    torch.manual_seed(0)
    return build_head(name, DIM, tokens, CLASSES).eval()


@pytest.mark.parametrize(("name", "tokens"), list(EXPECTED_PARAMS))
def test_parameter_counts(name: str, tokens: int) -> None:
    counts = tuple(
        count_params(build_head(name, dim, tokens, 174)) for dim in (768, 1024)
    )
    assert counts == EXPECTED_PARAMS[name, tokens]


def test_every_head_has_an_expected_count() -> None:
    assert {name for name, _ in EXPECTED_PARAMS} == set(HEADS)


@pytest.mark.parametrize("name", list(HEADS))
@torch.no_grad()
def test_order_sensitivity(name: str) -> None:
    x = torch.randn(6, 16, DIM, generator=torch.Generator().manual_seed(1))
    head = _head(name)
    reference = head(x, TIMES)
    assert reference.shape == (6, CLASSES)
    shuffle = torch.randperm(16, generator=torch.Generator().manual_seed(2))
    for permuted in (x.flip(1), x[:, shuffle]):
        gap = (head(permuted, TIMES) - reference).abs().max().item()
        if name in ORDER_FREE:
            assert gap < 1e-5
        else:
            assert gap > 1e-3


@pytest.mark.parametrize("name", list(HEADS))
@pytest.mark.parametrize("encoder", ["dinov3", "vjepa"])
@torch.no_grad()
def test_stride_input(name: str, encoder: str) -> None:
    """T est divisé par 2 : concat et mlp, qui ont un poids par position, doivent refuser."""
    spec = ENCODERS[encoder]
    head = _head(name, tokens=len(spec.times("orig")))
    times = spec.times("stride")
    x = torch.randn(2, len(times), DIM)
    if name in FIXED_LENGTH:
        with pytest.raises(FixedLengthError, match=name):
            head(x, times)
    else:
        assert head(x, times).shape == (2, CLASSES)


@pytest.mark.parametrize("name", list(HEADS))
def test_gradients_reach_every_parameter(name: str) -> None:
    head = _head(name).train()
    head(torch.randn(4, 16, DIM), TIMES).square().sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())


def test_encoding_depends_on_time_not_index() -> None:
    """La frame 4 reçoit le même code dans orig (index 4) et dans stride (index 2)."""
    spec = ENCODERS["dinov3"]
    full = sinusoidal_encoding(spec.times("orig"), 8)
    strided = sinusoidal_encoding(spec.times("stride"), 8)
    assert torch.equal(strided, full[::2])
    assert torch.pdist(full).min() > 1e-2


def test_build_head_errors_and_overrides() -> None:
    with pytest.raises(ValueError, match="inconnue"):
        build_head("lstm", DIM, 16, CLASSES)
    small = build_head("gru", DIM, 16, CLASSES, hidden=8)
    assert count_params(small) < count_params(build_head("gru", DIM, 16, CLASSES))


@pytest.mark.parametrize("name", EXTENSION_1)
@pytest.mark.parametrize(("dim", "tokens"), [(768, 16), (768, 8), (1024, 16)])
def test_sizes_match_their_budget(name: str, dim: int, tokens: int) -> None:
    """DINOv3 (T = 16) et V-JEPA (T = 8) reçoivent des têtes de même capacité."""
    for size, budget in BUDGETS.items():
        count = count_params(build_head(name, dim, tokens, 174, size=size))
        assert abs(count - budget) < 0.1 * budget


def test_position_is_the_only_difference_between_transformers() -> None:
    for size in BUDGETS:
        with_pos, without = (
            build_head(name, 768, 16, 174, size=size)
            for name in ("attn_pos", "attn_nopos")
        )
        assert count_params(with_pos) == count_params(without)


@pytest.mark.parametrize("name", LINEAR_HEADS)
def test_linear_heads_have_no_size(name: str) -> None:
    with pytest.raises(ValueError, match="linéaire"):
        build_head(name, DIM, 16, CLASSES, size="small")
