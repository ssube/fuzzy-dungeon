import pytest
import torch

from dungeon.cli import _parse_args
from dungeon.rl.env import DungeonEnv, simple_arena
from dungeon.rl.policy import build_policy_net, policy_net_choices
from dungeon.rl.reinforce import train
from dungeon.rl.trust_policy import build_multimodal_policy_net, multimodal_policy_net_choices


def test_phase1_policy_net_registry_builds_all_variants() -> None:
    assert policy_net_choices() == ("mlp", "deep", "residual")

    for name in policy_net_choices():
        policy = build_policy_net(name, input_dim=12, n_actions=5)
        logits = policy(torch.randn(12))
        assert logits.shape == (5,)


def test_multimodal_policy_net_registry_builds_all_variants() -> None:
    assert multimodal_policy_net_choices() == ("mlp", "deep", "residual")

    text = torch.randn(2, 12)
    images = {"vision": torch.randn(3, 6, 6)}
    for name in multimodal_policy_net_choices():
        policy = build_multimodal_policy_net(
            name,
            dim=12,
            n_text=2,
            image_specs={"vision": 3},
            n_actions=5,
        )
        logits = policy(text, images)
        trust = policy.trust_weights
        assert logits.shape == (5,)
        assert trust.shape == (3,)
        assert torch.isclose(trust.sum(), torch.tensor(1.0))


def test_policy_net_selection_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match="unknown policy net"):
        build_policy_net("missing", input_dim=12, n_actions=5)

    with pytest.raises(ValueError, match="unknown policy net"):
        build_multimodal_policy_net("missing", 12, 1, {}, 5)


def test_cli_accepts_policy_net_aliases() -> None:
    train = _parse_args(["train", "--network", "deep", "--no-viewer"])
    evolve = _parse_args(["evolve", "--policy-net", "residual", "--no-viewer"])

    assert train.policy_net == "deep"
    assert evolve.policy_net == "residual"


def test_phase1_trainer_uses_selected_policy_net() -> None:
    result = train(
        DungeonEnv(simple_arena(), max_steps=5),
        dim=16,
        updates=1,
        episodes_per_update=1,
        policy_net="residual",
    )

    assert result.policy.__class__.__name__ == "ResidualPolicyNet"
    assert len(result.returns) == 1
