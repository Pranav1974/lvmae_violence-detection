"""Per-segment scoring, video-level MIL and optional held-out reconstruction."""

import math

import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURES = {
    "mae_vit_base_custom", "mae_vit_base_patch16",
    "mae_vit_large_patch16", "mae_vit_huge_patch14",
}


def load_mae(path):
    from argparse import Namespace

    # Legacy pretraining checkpoints serialize argparse.Namespace.
    checkpoint = torch.load(path, map_location="cpu")
    return build_mae(checkpoint)


def build_mae(checkpoint):
    from argparse import Namespace

    import models_mae

    args = checkpoint["args"]
    if isinstance(args, dict):
        args = Namespace(**args)
    if args.model not in ARCHITECTURES:
        raise ValueError(f"Unsupported LV-MAE architecture: {args.model}")
    mae = getattr(models_mae, args.model)(args=args, norm_pix_loss=args.norm_pix_loss)
    mae.load_state_dict(checkpoint["model"], strict=True)
    return mae


def windows(length, capacity, overlap):
    """Emit a core range and its context window for every portion of a video."""
    core = capacity - 2 * overlap
    if core < 1 or overlap < 0:
        raise ValueError("Window capacity must exceed twice the context size")
    for start in range(0, length, core):
        end = min(start + core, length)
        yield start, end, max(0, start - overlap), min(length, end + overlap)


def reconstruct(mae, x, packed):
    """Match the legacy decoder's full-length encoder padding contract."""
    visible, mask, restore, shuffle = packed
    length, kept = len(x), len(visible)
    padded = F.pad(visible.to(x.device), (0, 0, 0, length - kept))
    restore = restore.to(x.device)
    shuffle = shuffle.to(x.device)
    attention = torch.arange(length + 1, device=x.device)[None, :] > kept
    mask = mask.to(x.device).unsqueeze(0)
    _, prediction, _ = mae(
        padded.unsqueeze(0), restore, shuffle, kept, x.unsqueeze(0), length, mask, attention
    )
    target = x
    if mae.norm_pix_loss:
        target = (x - x.mean(-1, keepdim=True)) / (x.var(-1, keepdim=True) + 1e-6).sqrt()
    if mae.similarity_loss:
        error = 1 - F.cosine_similarity(prediction[0], target, dim=-1, eps=1e-6)
    else:
        error = (prediction[0] - target).square().mean(-1)
    return error, mask[0].bool()


def held_out_error(mae, x, span=2):
    from data.event_span_masking import _pack

    if len(x) < 2:
        return x.new_zeros(len(x), 2)
    positions = torch.arange(len(x))
    folds = (positions // min(span, len(x) - 1)) % 2
    residual = x.new_zeros(len(x))
    for fold in range(2):
        error, hidden = reconstruct(mae, x, _pack(x.cpu(), positions[folds != fold], positions[folds == fold]))
        residual[hidden] = error[hidden]
    # Compress small MSE magnitudes while keeping a flag for unavailable residuals.
    return torch.stack((torch.log1p(100 * residual.clamp_min(0)), torch.ones_like(residual)), dim=-1)


class TemporalDetector(nn.Module):
    def __init__(self, input_dim, hidden=128, mae=None, reconstruction=False,
                 head="tcn", train_mae=False):
        super().__init__()
        if reconstruction and mae is None:
            raise ValueError("Reconstruction features require an LV-MAE checkpoint")
        self.mae = mae
        self.reconstruction = reconstruction
        self.train_mae = bool(train_mae and mae is not None)
        if mae is not None:
            mae.requires_grad_(self.train_mae)
            if not self.train_mae:
                mae.eval()
            if mae.pos_embed.shape[-1] != input_dim:
                raise ValueError("Checkpoint and feature dimensions differ")
        input_dim += 2 * int(reconstruction)
        if head == "tcn":
            self.head = nn.Sequential(
                nn.Conv1d(input_dim, hidden, 1), nn.GELU(),
                nn.Conv1d(hidden, hidden, 3, padding=1), nn.GELU(),
                nn.Conv1d(hidden, hidden, 3, dilation=2, padding=2), nn.GELU(),
                nn.Conv1d(hidden, 1, 1),
            )
        elif head == "linear":
            self.head = nn.Conv1d(input_dim, 1, 1)
        else:
            raise ValueError(f"Unknown temporal head: {head}")

    def forward(self, embeddings, context=16):
        capacity = self.mae.num_patches if self.mae is not None else 256
        if len(embeddings) <= capacity:
            context = 0
        elif self.mae is not None:
            context = min(context, (capacity - 1) // 2)
        output = []
        for start, end, left, right in windows(len(embeddings), capacity, context):
            x = embeddings[left:right]
            if self.mae is not None:
                if self.train_mae:
                    z = self.mae.forward_encoder(x.unsqueeze(0), None)[0, 1:]
                else:
                    with torch.no_grad():
                        self.mae.eval()
                        z = self.mae.forward_encoder(x.unsqueeze(0), None)[0, 1:]
                if self.reconstruction:
                    # Held-out residuals are auxiliary input features, not a trainable
                    # path through the MAE decoder.
                    with torch.no_grad():
                        residual = held_out_error(self.mae, x)
                    z = torch.cat((z, residual), dim=-1)
            else:
                z = x
            scores = self.head(z.T.unsqueeze(0))[0, 0]
            output.append(scores[start - left:end - left])
        return torch.cat(output)


def mil_loss(logits, label, times, top_fraction=0.1, smoothness=0.01):
    if label:
        k = max(1, math.ceil(len(logits) * top_fraction))
        loss = F.softplus(-logits.topk(k).values.mean())
    else:
        loss = F.softplus(logits).mean()
    touching = logits.new_tensor([a[1] == b[0] for a, b in zip(times, times[1:])])
    scores = logits.sigmoid()
    penalty = ((scores[1:] - scores[:-1]).abs() * touching).sum() / touching.sum().clamp_min(1)
    return loss + smoothness * penalty
