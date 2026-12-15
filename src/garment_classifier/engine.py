"""Training/evaluation loops, atomic checkpoints and resume for the EXP019 classifier."""
from __future__ import annotations

import json
import hashlib
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from .contract import CHECKPOINT_FORMAT, CONTRACT_VERSION, DATA_CONTRACT, ClassSpec


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rng_state():
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def class_weights(train_counts, active_indices, mode: str):
    """train_counts: per-class usable train rows of the full train split (not a smoke subset)."""
    if mode == "none":
        return None
    active = np.maximum(np.asarray(train_counts, dtype=float)[active_indices], 1.0)
    if mode == "inverse_sqrt":
        w = 1.0 / np.sqrt(active)
    elif mode == "inverse":
        w = 1.0 / active
    else:
        raise ValueError(f"Unknown class weighting {mode!r}")
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def warmup_cosine(total_steps: int, warmup_steps: int, min_factor: float = 0.01):
    def factor(step):
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_factor + (1 - min_factor) * 0.5 * (1 + math.cos(math.pi * progress))
    return factor


class ActiveLoss(nn.Module):
    """Cross-entropy over active columns only, so label smoothing never touches unsupported classes."""

    def __init__(self, active_indices: torch.Tensor, num_classes: int, weight=None, label_smoothing=0.0):
        super().__init__()
        remap = torch.full((num_classes,), -1, dtype=torch.long)
        remap[active_indices] = torch.arange(len(active_indices))
        self.register_buffer("active", active_indices.clone())
        self.register_buffer("remap", remap)
        self.ce = nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)

    def forward(self, logits, targets):
        local = self.remap[targets]
        if (local < 0).any():
            raise ValueError("Target outside the active classes")
        return self.ce(logits.float()[:, self.active], local)


def atomic_save(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(path: Path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def make_checkpoint(*, model, optimizer, scheduler, scaler, spec: ClassSpec, config: dict, data_report: dict,
                    backbone_source: dict, epoch: int, global_step: int, best: dict, patience_left: int,
                    history: list, finished: bool):
    return {
        "format": CHECKPOINT_FORMAT,
        "contract": CONTRACT_VERSION,
        "data_contract": DATA_CONTRACT,
        "model_name": model.model_name,
        "class_codes": list(spec.codes),
        "class_structure_sha256": spec.sha256,
        "active_codes": [spec.codes[i] for i in model.active_indices.tolist()],
        "data_fingerprint": data_report.get("fingerprint"),
        "config": config,
        "backbone_source": backbone_source,
        "epoch": epoch,
        "global_step": global_step,
        "best": best,
        "patience_left": patience_left,
        "history": history,
        "finished": finished,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer else None,
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "scaler_state": scaler.state_dict() if scaler else None,
        "rng_state": rng_state(),
        "torch_version": str(torch.__version__),
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def load_checkpoint(path: Path, spec: ClassSpec):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)  # own, locally written file
    if not isinstance(ckpt, dict) or ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: not an {CHECKPOINT_FORMAT} checkpoint (old four-class checkpoints are refused)")
    if tuple(ckpt["class_codes"]) != spec.codes:
        raise ValueError(f"{path}: class codes differ from class-structure-v1")
    return ckpt


def autocast(device: torch.device, amp: str):
    if device.type != "cuda" or amp == "off":
        return torch.autocast(device_type=device.type, enabled=False)
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def backbone_sha256(model):
    """Hash every backbone parameter AND buffer, including BatchNorm running statistics."""
    return state_sha256(model.backbone)


def state_sha256(module):
    """Hash a module's full state_dict (names, dtypes, shapes, values)."""
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((value.dtype, tuple(value.shape))).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def frozen_features(model, loader, device, *, amp="fp16", log=None):
    """One deterministic pass; features stay in CPU RAM and never enter Git or the data package."""
    if any(p.requires_grad for p in model.backbone.parameters()):
        raise ValueError("Feature caching requires a fully frozen backbone")
    model.eval()
    features = torch.empty((len(loader.dataset), model.feature_dim), dtype=torch.float32)
    targets_all = torch.empty(len(loader.dataset), dtype=torch.long)
    start, seen = time.time(), 0
    for pixels, targets, indices in loader:
        with autocast(device, amp):
            batch = model.backbone(pixels.to(device, non_blocking=True))
        features[indices] = batch.float().cpu()
        targets_all[indices] = targets
        seen += len(targets)
        if log and (seen == len(loader.dataset) or seen % (loader.batch_size * 100) == 0):
            log(f"frozen features {seen}/{len(loader.dataset)} {seen / max(time.time() - start, 1e-9):.1f} img/s")
    return torch.utils.data.TensorDataset(features, targets_all, torch.arange(len(features)))


def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, scaler, device, *, amp="fp16", grad_accum=1,
                    max_grad_norm=1.0, log=None, log_every=50, epoch=0, global_step=0, max_steps=None,
                    feature_inputs=False):
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    start = time.time()
    active = model.active_indices.to(device)
    step_in_epoch = 0
    for batch_index, (pixels, targets, _) in enumerate(loader):
        if max_steps is not None and batch_index >= max_steps:
            break
        pixels = pixels.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast(device, amp):
            logits = model.head(pixels) if feature_inputs else model(pixels)
            loss = loss_fn(logits, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch} batch {batch_index}")
        scaled = loss / grad_accum
        if scaler is not None:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()
        if (batch_index + 1) % grad_accum == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            if max_grad_norm:
                nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_grad_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()
            global_step += 1
        with torch.no_grad():
            pred = active[logits.float()[:, active].argmax(1)]
            correct += int((pred == targets).sum())
            seen += int(targets.numel())
            total_loss += float(loss) * int(targets.numel())
        step_in_epoch += 1
        if log and log_every and step_in_epoch % log_every == 0:
            rate = seen / max(1e-9, time.time() - start)
            mem = (torch.cuda.max_memory_allocated() / 2**30) if device.type == "cuda" else 0.0
            log(f"epoch {epoch} step {step_in_epoch}/{len(loader)} loss {total_loss / seen:.4f} "
                f"acc {correct / seen:.4f} {rate:.1f} img/s peak_mem {mem:.2f} GiB")
    return {"loss": total_loss / max(1, seen), "accuracy": correct / max(1, seen), "seen": seen,
            "seconds": time.time() - start}, global_step


@torch.no_grad()
def predict(model, loader, device, *, amp="fp16", loss_fn=None, max_steps=None, feature_inputs=False):
    model.eval()
    active = model.active_indices.to(device)
    preds, targets_all, indices, confidences, losses = [], [], [], [], []
    for batch_index, (pixels, targets, idx) in enumerate(loader):
        if max_steps is not None and batch_index >= max_steps:
            break
        pixels = pixels.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast(device, amp):
            logits = model.head(pixels) if feature_inputs else model(pixels)
        logits = logits.float()
        if loss_fn is not None:
            losses.append(float(loss_fn(logits, targets)) * int(targets.numel()))
        probs = torch.softmax(logits[:, active], dim=1)
        conf, local = probs.max(1)
        preds.append(active[local].cpu())
        confidences.append(conf.cpu())
        targets_all.append(targets.cpu())
        indices.append(torch.as_tensor(idx).cpu())
    y_pred = torch.cat(preds).numpy() if preds else np.zeros(0, dtype=np.int64)
    y_true = torch.cat(targets_all).numpy() if targets_all else np.zeros(0, dtype=np.int64)
    out = {
        "y_pred": y_pred,
        "y_true": y_true,
        "index": torch.cat(indices).numpy() if indices else np.zeros(0, dtype=np.int64),
        "confidence": torch.cat(confidences).numpy() if confidences else np.zeros(0),
    }
    if loss_fn is not None:
        out["loss"] = sum(losses) / max(1, len(y_true))
    return out
