"""Joint local segmentation, global adaptation and reliability-aware severity fusion."""

import torch
from torch import nn
from torch.nn import functional as F

from modules.diabetic_retinopathy.training import explicit_model

ARMS = ("equal", "gate", "equal_cf", "joint")
CONFIG = {
    "arms": list(ARMS),
    "steps": 48,
    "batch": 48,
    "lr": 0.003,
    "local_lr": 0.0003,
    "branch": 0.5,
    "mask": 0.5,
    "gate": 0.25,
    "occupancy": 4.0,
    "embedding": 0.25,
    "patient": 4.0,
}


class Fusion(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown fusion policy")
        self.dynamic = arm in ("gate", "joint")
        self.paired = arm in ("equal_cf", "joint")
        self.segment = explicit_model.RegionalUNet()
        self.register_buffer("center", torch.zeros(384))
        self.register_buffer("scale", torch.ones(384))
        self.local = nn.Sequential(nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 1))
        self.adapter = nn.Sequential(nn.Linear(384, 32), nn.LayerNorm(32), nn.SiLU())
        self.global_head = nn.Linear(32, 1)
        self.gate = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 1))

    @torch.no_grad()
    def normalize(self, emb):
        z = emb.mean(1)
        self.center.copy_(z.mean(0))
        self.scale.copy_(z.std(0, unbiased=False).clamp_min(1e-5))

    def forward(self, tiles, emb):
        if tiles.shape != (len(emb), 2, 64, 25) or emb.shape[1:] != (2, 384):
            raise ValueError("Expected paired eyes and aligned image features")
        eye = tiles.flatten(0, 1)
        occupancy = self.segment(eye).sigmoid().reshape(len(tiles), 2, 64, 4)
        valid = tiles[..., 24:] > 0.25
        p = occupancy * valid
        burden = torch.cat(
            [
                p.sum(2) / valid.sum(2).clamp_min(1),
                p.amax(2),
                p.topk(5, dim=2).values.mean(2),
            ],
            2,
        )
        features = torch.cat([burden.mean(1), burden.amax(1)], 1)
        local = self.local(4 * features).squeeze(1)
        z = ((emb.mean(1) - self.center) / self.scale).clamp(-5, 5)
        adapted = self.adapter(z)
        glob = self.global_head(adapted).squeeze(1)
        if self.dynamic:
            a, b = local.detach().sigmoid(), glob.detach().sigmoid()
            quality = torch.stack(
                [
                    a,
                    b,
                    (a - b).abs(),
                    (a - 0.5).abs(),
                    (b - 0.5).abs(),
                    tiles[..., 24].mean((1, 2)),
                    tiles[..., 1].mean((1, 2)) / 128,
                    tiles[..., 5].mean((1, 2)) / 32,
                ],
                1,
            )
            share = self.gate(quality).squeeze(1).sigmoid()
        else:
            share = torch.full_like(glob, 0.5)
        return {
            "logit": torch.lerp(local, glob, share),
            "share": share,
            "local": local,
            "global": glob,
            "occupancy": occupancy,
            "embedding": adapted,
        }


def penalties(out):
    if len(out["logit"]) % 2:
        raise ValueError("Missing paired view")
    a, b = out["occupancy"].chunk(2)
    x, y = out["embedding"].chunk(2)
    p, q = out["logit"].sigmoid().chunk(2)
    return {
        "occupancy": (a - b).square().mean(),
        "embedding": (1 - F.cosine_similarity(x, y)).mean(),
        "patient": (p - q).square().mean(),
    }


def objective(net, out, target):
    y = target.float().repeat(2)
    loss = F.binary_cross_entropy_with_logits(out["logit"], y)
    a, b = [
        F.binary_cross_entropy_with_logits(out[k], y, reduction="none")
        for k in ("local", "global")
    ]
    loss = loss + CONFIG["branch"] * (a + b).mean() / 2
    if net.dynamic:
        # Soft target favors the branch with lower true-label loss during training.
        reliability = ((a - b).detach() * 2).sigmoid()
        loss = loss + CONFIG["gate"] * F.binary_cross_entropy(out["share"], reliability)
    if net.paired:
        loss = loss + sum(CONFIG[k] * v for k, v in penalties(out).items())
    return loss


def fit(arm, seed, inputs, y, indices, initial, masks, steps=CONFIG["steps"]):
    torch.manual_seed(seed)
    net = Fusion(arm)
    net.segment.load_state_dict(initial)
    x, emb, dx, de = inputs
    net.normalize(emb[indices])
    head = [v for k, v in net.named_parameters() if not k.startswith("segment.")]
    opt = torch.optim.AdamW(
        [
            {"params": net.segment.parameters(), "lr": CONFIG["local_lr"]},
            {"params": head, "lr": CONFIG["lr"]},
        ]
    )
    gen = torch.Generator().manual_seed(seed)
    labels = masks["y"].float()
    freq = labels.mean((0, 1))
    if not ((freq > 0) & (freq < 1)).all():
        raise ValueError("Missing lesion class")
    weights = ((1 - freq) / freq).sqrt()
    for _ in range(steps):
        rows = indices[torch.randperm(len(indices), generator=gen)[: CONFIG["batch"]]]
        out = net(torch.cat((x[rows], dx[rows])), torch.cat((emb[rows], de[rows])))
        loss = objective(net, out, y[rows] >= 3)
        replay = torch.randperm(len(labels), generator=gen)[:16]
        aux = F.binary_cross_entropy_with_logits(
            net.segment(masks["x"][replay]), labels[replay], pos_weight=weights
        )
        opt.zero_grad()
        (loss + CONFIG["mask"] * aux).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, x, emb):
    rows = [net(a, b) for a, b in zip(x.split(128), emb.split(128), strict=True)]
    return {
        "probability": torch.cat([out["logit"].sigmoid() for out in rows]).numpy(),
        "share": torch.cat([out["share"] for out in rows]).numpy(),
    }
