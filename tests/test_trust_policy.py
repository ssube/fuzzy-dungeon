"""The trust head: weights are a convex distribution, and they flow to the channel that helps.

The second test is the load-bearing one for Phase 2: it shows the convex-sum design gives
trust a *meaning*. With one channel whose features tell you the right action and one constant
channel that doesn't, a few gradient steps move trust onto the informative channel — the
precondition for ``F_j = Σ_i w_ij·R_i`` to reward conveyors that actually helped. (This is a
mechanism check, not a claim about superstition.)
"""

import torch

from dungeon.rl.trust_policy import TrustPolicyNet


def test_trust_weights_form_a_distribution() -> None:
    policy = TrustPolicyNet(dim=8, n_conveyors=3, n_actions=4)
    w = policy.trust_weights
    assert w.shape == (3,)
    assert torch.isclose(w.sum(), torch.tensor(1.0))
    assert torch.all(w >= 0.0)


def test_trust_shifts_toward_the_informative_channel() -> None:
    torch.manual_seed(0)
    dim, n_actions = 6, 2
    policy = TrustPolicyNet(dim, n_conveyors=2, n_actions=n_actions)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.05)

    # Channel 0 encodes the label (informative); channel 1 is the same constant regardless.
    const = torch.full((dim,), 0.3)

    def features(label: int) -> torch.Tensor:
        informative = torch.zeros(dim)
        informative[label] = 1.0
        return torch.stack([informative, const])  # [n_conveyors, dim]

    for _ in range(400):
        loss = torch.zeros(())
        for label in (0, 1):
            logits = policy(features(label)).unsqueeze(0)
            loss = loss + torch.nn.functional.cross_entropy(logits, torch.tensor([label]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    w = policy.trust_weights
    assert w[0] > w[1] + 0.1
