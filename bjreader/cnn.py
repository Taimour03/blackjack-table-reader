"""Stage 5b: a small CNN trained on the user's own rank crops.

PyTorch is optional. Everything else in the project runs without it.
"""
from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAVE_TORCH = True
except Exception:                                    # pragma: no cover
    HAVE_TORCH = False


def require_torch():
    if not HAVE_TORCH:
        raise RuntimeError("PyTorch is not installed. Install it with: pip install torch")


if HAVE_TORCH:

    class RankNet(nn.Module):
        """3 conv blocks + 2 fully connected layers, about 150k weights."""

        def __init__(self, n_classes: int = 13, size: int = 32):
            super().__init__()
            self.size = size
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            )
            flat = 64 * (size // 8) ** 2
            self.head = nn.Sequential(
                nn.Flatten(), nn.Linear(flat, 128), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(128, n_classes),
            )

        def forward(self, x):
            return self.head(self.features(x))

    def augment(x: "torch.Tensor", gen: "torch.Generator") -> "torch.Tensor":
        """Small random rotation, scale, shift, brightness and noise.

        Rotation is kept small on purpose: a large rotation would turn a 6
        into a 9.
        """
        n = x.shape[0]
        ang = (torch.rand(n, generator=gen) - 0.5) * 2 * np.deg2rad(10)
        scale = 1 + (torch.rand(n, generator=gen) - 0.5) * 0.3
        tx = (torch.rand(n, generator=gen) - 0.5) * 0.25
        ty = (torch.rand(n, generator=gen) - 0.5) * 0.25
        cos, sin = torch.cos(ang) * scale, torch.sin(ang) * scale
        theta = torch.stack([torch.stack([cos, -sin, tx], 1),
                             torch.stack([sin, cos, ty], 1)], 1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)
        gain = 1 + (torch.rand(n, 1, 1, 1, generator=gen) - 0.5) * 0.4
        x = x * gain + torch.randn(x.shape, generator=gen) * 0.04
        return x.clamp(0, 1)

    def to_tensor(images: np.ndarray) -> "torch.Tensor":
        return torch.from_numpy(np.asarray(images, np.float32) / 255.0).unsqueeze(1)

    def train_cnn(images: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                  n_classes: int = 13, epochs: int = 60, batch: int = 32,
                  lr: float = 2e-3, val_frac: float = 0.15, seed: int = 467,
                  log=print):
        """Train with a validation set held out BY PHOTO from the training data.

        The test split is never seen here. Returns (model, history).
        """
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        rng = np.random.default_rng(seed)
        uniq = np.unique(groups)
        rng.shuffle(uniq)
        n_val = max(1, round(val_frac * len(uniq))) if len(uniq) > 3 else 0
        val_mask = np.isin(groups, uniq[:n_val])
        xtr, ytr = to_tensor(images[~val_mask]), torch.from_numpy(labels[~val_mask]).long()
        xva, yva = to_tensor(images[val_mask]), torch.from_numpy(labels[val_mask]).long()

        model = RankNet(n_classes, images.shape[-1])
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        best_acc, best_state, history = -1.0, None, []
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(xtr), generator=gen)
            total = 0.0
            for i in range(0, len(perm), batch):
                idx = perm[i:i + batch]
                if len(idx) < 2:
                    continue                          # batch norm needs 2 or more
                xb = augment(xtr[idx], gen)
                loss = F.cross_entropy(model(xb), ytr[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            sched.step()
            model.eval()
            with torch.no_grad():
                tr_acc = (model(xtr).argmax(1) == ytr).float().mean().item()
                va_acc = (model(xva).argmax(1) == yva).float().mean().item() if len(xva) else tr_acc
            history.append({"epoch": ep + 1, "loss": total / max(1, len(xtr)),
                            "train_acc": tr_acc, "val_acc": va_acc})
            if va_acc >= best_acc:
                best_acc = va_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if (ep + 1) % 10 == 0 or ep == 0:
                log(f"  epoch {ep + 1:3d}  loss {history[-1]['loss']:.3f}  "
                    f"train {tr_acc:.3f}  val {va_acc:.3f}")
        model.load_state_dict(best_state)
        model.eval()
        return model, history

    def cnn_log_probs(model, images: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return F.log_softmax(model(to_tensor(images)), dim=1).numpy()
