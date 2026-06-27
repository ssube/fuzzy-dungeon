"""The flat trust softmax over all channels — text *and* image lenses — tracks usefulness.

The second test generalizes the Phase-2 mechanism check to a *cross-modality* stack: one constant
text channel and one informative image channel. A few gradient steps move trust onto the image
channel — the precondition for ``F_j = Σ_i w_ij·R_i`` to reward whichever lens actually helped,
whether it is prose or pixels. (A mechanism check, not a superstition claim.)
"""

import torch

from dungeon.rl.trust_policy import MultiModalTrustPolicy


def test_trust_is_a_distribution_over_all_channels() -> None:
    policy = MultiModalTrustPolicy(dim=8, n_text=2, image_specs={"a": 3, "b": 1}, n_actions=4)
    w = policy.trust_weights
    assert w.shape == (4,)  # 2 text + 2 image
    assert torch.isclose(w.sum(), torch.tensor(1.0))
    assert torch.all(w >= 0.0)
    out = policy(torch.randn(2, 8), {"a": torch.randn(3, 5, 5), "b": torch.randn(1, 5, 5)})
    assert out.shape == (4,)


def test_trust_shifts_toward_the_informative_image_channel() -> None:
    torch.manual_seed(0)
    dim, n_actions = 6, 2
    policy = MultiModalTrustPolicy(dim, n_text=1, image_specs={"img": 1}, n_actions=n_actions)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.05)

    const_text = torch.full((1, dim), 0.3)  # text channel: same regardless of label

    def image(label: int) -> torch.Tensor:
        return torch.full((1, 4, 4), float(label))  # image channel: encodes the label

    for _ in range(400):
        loss = torch.zeros(())
        for label in (0, 1):
            logits = policy(const_text, {"img": image(label)}).unsqueeze(0)
            loss = loss + torch.nn.functional.cross_entropy(logits, torch.tensor([label]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    w = policy.trust_weights  # [text, image]
    assert w[1] > w[0] + 0.1
