"""Densification keeps the triangle binding and the optimizer state consistent.

    uv run python tests/test_densify.py
"""

import torch

from likeness_splat.densify import densify_and_prune
from likeness_splat.train import Avatar

torch.manual_seed(0)
failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(f"{'ok  ' if ok else 'FAIL'} {name}{f' ({detail})' if detail else ''}")
    failures += not ok


n = 200
tri = torch.arange(n) % 50
scale = torch.full((n, 3), 0.2)
scale[:20] = 0.6  # large: candidates among these are split
avatar = Avatar(tri, torch.randn(n, 3) * 0.1, scale, torch.full((n, 3), 0.5))
avatar.opacity_raw.data[190:] = -10  # nearly transparent: pruned
opt = torch.optim.Adam([p for p in avatar.parameters()], lr=1e-3)
(avatar.mean.sum() + avatar.log_scale.sum() + avatar.color_raw.sum() + avatar.opacity_raw.sum()
 + avatar.quat.sum() + avatar.sh1.sum()).backward()
opt.step()

grad = torch.zeros(n)
grad[:10] = 1.0   # large -> split
grad[100:110] = 1.0  # small -> clone
visible = torch.ones(n, dtype=torch.bool)
parents_split = tri[:10].clone()
st = densify_and_prune(avatar, opt, grad, visible, top_fraction=0.1, split_scale=0.35, max_gaussians=10_000)

m = avatar.tri.shape[0]
check("counts", st.split == 10 and st.cloned == 10 and st.pruned == 10 and m == n + 10 + 10 - 10,
      f"{st} -> {m}")
check("every parameter has one row per Gaussian",
      all(getattr(avatar, p).shape[0] == m for p in ["mean", "log_scale", "quat", "color_raw", "opacity_raw", "sh1"]))
children = avatar.tri[-20:]
check("split children stay on their parent's triangle", sorted(children.tolist()) == sorted(parents_split.tolist() * 2))
check("split children are smaller", bool((avatar.log_scale[-20:].exp().max(dim=-1).values < 0.6 / 1.5).all()))
ok_state = all(
    v.shape[0] == m
    for p in avatar.parameters()
    for k, v in opt.state[p].items()
    if torch.is_tensor(v) and v.dim() > 0
)
check("Adam state migrated to the new rows", ok_state and all(p in opt.state for p in avatar.parameters()))
check("new rows start with zero Adam moments", bool((opt.state[avatar.mean]["exp_avg"][-20:] == 0).all()))
raise SystemExit(1 if failures else 0)
