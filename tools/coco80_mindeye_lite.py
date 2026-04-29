from __future__ import annotations

import inspect
import time
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class RidgeRegression(nn.Module):
    def __init__(self, input_sizes: list[int], out_features: int):
        super().__init__()
        self.out_features = out_features
        self.linears = nn.ModuleList(
            [nn.Linear(input_size, out_features) for input_size in input_sizes]
        )

    def forward(self, x: torch.Tensor, subj_idx: int = 0) -> torch.Tensor:
        if x.ndim == 2:
            x = x[:, None]
        return self.linears[subj_idx](x[:, 0]).unsqueeze(1)


class BrainNetworkLite(nn.Module):
    """MindEye2 retrieval backbone without low-level recon or diffusion prior."""

    def __init__(
        self,
        h: int = 4096,
        out_dim: int = 1664 * 256,
        seq_len: int = 1,
        n_blocks: int = 4,
        drop: float = 0.15,
        clip_size: int = 1664,
        clip_scale: float = 1.0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.h = h
        self.clip_size = clip_size
        self.clip_scale = clip_scale
        self.mixer_blocks1 = nn.ModuleList([self.mixer_block1(h, drop) for _ in range(n_blocks)])
        self.mixer_blocks2 = nn.ModuleList(
            [self.mixer_block2(seq_len, drop) for _ in range(n_blocks)]
        )
        self.backbone_linear = nn.Linear(h * seq_len, out_dim, bias=True)
        self.clip_proj = self.projector(clip_size, clip_size, h=clip_size)

    def projector(self, in_dim: int, out_dim: int, h: int = 2048) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.GELU(),
            nn.Linear(in_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Linear(h, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Linear(h, out_dim),
        )

    def mlp(self, in_dim: int, out_dim: int, drop: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(out_dim, out_dim),
        )

    def mixer_block1(self, h: int, drop: float) -> nn.Sequential:
        return nn.Sequential(nn.LayerNorm(h), self.mlp(h, h, drop))

    def mixer_block2(self, seq_len: int, drop: float) -> nn.Sequential:
        return nn.Sequential(nn.LayerNorm(seq_len), self.mlp(seq_len, seq_len, drop))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual1 = x
        residual2 = x.permute(0, 2, 1)
        for block1, block2 in zip(self.mixer_blocks1, self.mixer_blocks2):
            x = block1(x) + residual1
            residual1 = x
            x = x.permute(0, 2, 1)
            x = block2(x) + residual2
            residual2 = x
            x = x.permute(0, 2, 1)

        x = x.reshape(x.size(0), -1)
        backbone = self.backbone_linear(x).reshape(len(x), -1, self.clip_size)
        retrieval = self.clip_proj(backbone) if self.clip_scale > 0 else backbone
        return backbone, retrieval


@dataclass(frozen=True)
class MindEyeConfig:
    num_voxels: int
    hidden_dim: int
    seq_len: int
    clip_emb_dim: int
    clip_seq_dim: int
    n_blocks: int


class MindEyeFrozenFeatureExtractor(nn.Module):
    def __init__(self, config: MindEyeConfig):
        super().__init__()
        self.config = config
        self.ridge = RidgeRegression([config.num_voxels], out_features=config.hidden_dim)
        self.backbone = BrainNetworkLite(
            h=config.hidden_dim,
            out_dim=config.clip_emb_dim * config.clip_seq_dim,
            seq_len=config.seq_len,
            n_blocks=config.n_blocks,
            clip_size=config.clip_emb_dim,
            clip_scale=1.0,
        )

    def forward(self, voxels: torch.Tensor) -> dict[str, torch.Tensor]:
        ridge = self.ridge(voxels, 0)
        backbone, retrieval = self.backbone(ridge)
        return {
            "shared_latent_4096": ridge,
            "backbone_output": backbone,
            "retrieval": retrieval,
        }

    def extract(self, voxels: torch.Tensor, feature_layer: str) -> torch.Tensor:
        outputs = self.forward(voxels)
        if feature_layer not in outputs:
            raise ValueError(f"Unknown feature_layer={feature_layer!r}")
        return outputs[feature_layer]


def _torch_load(path: Path, heartbeat_interval: int = 30, log_prefix: str = "[mindeye-lite]") -> Any:
    kwargs = {"map_location": "cpu"}
    signature = inspect.signature(torch.load)
    if "weights_only" in signature.parameters:
        kwargs["weights_only"] = False
    if "mmap" in signature.parameters:
        kwargs["mmap"] = True

    path = Path(path)
    size_gb = path.stat().st_size / (1024**3) if path.exists() else 0.0
    print(f"{log_prefix} loading checkpoint {path} ({size_gb:.2f} GB)", flush=True)
    done = threading.Event()

    def heartbeat() -> None:
        if heartbeat_interval <= 0:
            return
        start = time.time()
        while not done.wait(heartbeat_interval):
            elapsed = time.time() - start
            print(f"{log_prefix} still loading checkpoint... elapsed={elapsed:.0f}s", flush=True)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    start_time = time.time()
    try:
        checkpoint = torch.load(path, **kwargs)
    finally:
        done.set()
        thread.join(timeout=1)
    print(f"{log_prefix} checkpoint loaded in {time.time() - start_time:.1f}s", flush=True)
    return checkpoint


def _normalise_key(key: str) -> str:
    while key.startswith("module."):
        key = key[len("module.") :]
    return key


def _state_dict_from_checkpoint(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict):
        state = checkpoint
    else:
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)!r}")

    out = {}
    for key, value in state.items():
        if torch.is_tensor(value):
            out[_normalise_key(key)] = value
    return out


def infer_config(state: dict[str, torch.Tensor]) -> MindEyeConfig:
    try:
        ridge_weight = state["ridge.linears.0.weight"]
        backbone_weight = state["backbone.backbone_linear.weight"]
        clip_norm = state["backbone.clip_proj.0.weight"]
    except KeyError as exc:
        required = [
            "ridge.linears.0.weight",
            "backbone.backbone_linear.weight",
            "backbone.clip_proj.0.weight",
        ]
        present = "\n  ".join(key for key in required if key in state)
        raise KeyError(
            f"Checkpoint is missing required MindEye2 weights. Present required keys:\n  {present}"
        ) from exc

    hidden_dim, num_voxels = ridge_weight.shape
    out_dim, hidden_times_seq = backbone_weight.shape
    if hidden_times_seq % hidden_dim != 0:
        raise ValueError(
            f"Cannot infer seq_len from backbone weight shape {tuple(backbone_weight.shape)} "
            f"and hidden_dim={hidden_dim}"
        )
    seq_len = hidden_times_seq // hidden_dim
    clip_emb_dim = int(clip_norm.shape[0])
    if out_dim % clip_emb_dim != 0:
        raise ValueError(
            f"Cannot infer clip_seq_dim from out_dim={out_dim} and clip_emb_dim={clip_emb_dim}"
        )
    clip_seq_dim = out_dim // clip_emb_dim
    block_ids = {
        int(key.split(".")[2])
        for key in state
        if key.startswith("backbone.mixer_blocks1.") and key.split(".")[2].isdigit()
    }
    n_blocks = max(block_ids) + 1 if block_ids else 4
    return MindEyeConfig(
        num_voxels=int(num_voxels),
        hidden_dim=int(hidden_dim),
        seq_len=int(seq_len),
        clip_emb_dim=int(clip_emb_dim),
        clip_seq_dim=int(clip_seq_dim),
        n_blocks=int(n_blocks),
    )


def load_frozen_mindeye(
    checkpoint_path: Path,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    heartbeat_interval: int = 30,
    log_prefix: str = "[mindeye-lite]",
) -> MindEyeFrozenFeatureExtractor:
    checkpoint = _torch_load(
        Path(checkpoint_path),
        heartbeat_interval=heartbeat_interval,
        log_prefix=log_prefix,
    )
    state = _state_dict_from_checkpoint(checkpoint)
    del checkpoint

    config = infer_config(state)
    print(
        f"{log_prefix} inferred config: voxels={config.num_voxels} hidden={config.hidden_dim} "
        f"tokens={config.clip_seq_dim} clip_dim={config.clip_emb_dim} blocks={config.n_blocks}",
        flush=True,
    )
    print(f"{log_prefix} building lightweight MindEye2 modules", flush=True)
    model = MindEyeFrozenFeatureExtractor(config)
    model_keys = set(model.state_dict().keys())
    filtered = {key: value for key, value in state.items() if key in model_keys}
    print(f"{log_prefix} loading filtered state_dict keys={len(filtered)}", flush=True)
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    required_missing = [key for key in missing if key.startswith(("ridge.", "backbone."))]
    if required_missing:
        joined = "\n  ".join(required_missing[:20])
        raise RuntimeError(f"Missing required weights while loading MindEye2:\n  {joined}")
    if unexpected:
        print(f"[mindeye-lite] ignored unexpected keys: {len(unexpected)}")

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    print(f"{log_prefix} moving frozen model to {device} dtype={dtype}", flush=True)
    start_time = time.time()
    model.to(device=device, dtype=dtype)
    print(f"{log_prefix} model ready in {time.time() - start_time:.1f}s", flush=True)
    return model


def pool_feature(feature: torch.Tensor) -> torch.Tensor:
    if feature.ndim == 3:
        return feature.mean(dim=1)
    if feature.ndim == 2:
        return feature
    if feature.ndim == 1:
        return feature[:, None]
    raise ValueError(f"Unsupported feature shape: {tuple(feature.shape)}")
