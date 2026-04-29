from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from coco80_common import (
    SUBJECTS,
    add_path_args,
    dataclass_to_jsonable,
    ensure_dir,
    parse_subjects,
    resolve_paths,
    subject_tag,
    write_json,
)


class Coco80MLP(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 80),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train COCO80 MLP on cached MindEye2 features.")
    add_path_args(parser)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--heldout_subjects", nargs="+", type=int, default=[1, 2, 5, 7])
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--aggregate_only", action="store_true")
    return parser.parse_args()


def decode_scalar(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        return decode_scalar(value.item())
    return str(value)


def load_subject_features(features_dir: Path, subject: int) -> dict[str, np.ndarray | str]:
    path = features_dir / f"{subject_tag(subject)}_features.hdf5"
    if not path.exists():
        raise FileNotFoundError(f"Missing cached feature file: {path}")
    start = time.time()
    print(f"[mlp] loading {path}", flush=True)
    with h5py.File(path, "r") as f:
        feature_layer = f.attrs.get("feature_layer")
        if feature_layer is None and "feature_layer" in f:
            feature_layer = f["feature_layer"][()]
        checkpoint_name = f.attrs.get("checkpoint_name")
        if checkpoint_name is None and "checkpoint_name" in f:
            checkpoint_name = f["checkpoint_name"][()]
        data = {
            "path": str(path),
            "subject": subject,
            "features": f["features_pooled"][:].astype(np.float32),
            "labels": f["labels"][:].astype(np.float32),
            "is_shared1000": f["is_shared1000"][:].astype(bool),
            "nsd_ids": f["nsd_ids"][:].astype(np.int64),
            "feature_layer": decode_scalar(feature_layer),
            "checkpoint_name": decode_scalar(checkpoint_name),
        }
    print(
        f"[mlp] loaded {path.name} in {time.time() - start:.1f}s "
        f"N={len(data['features'])} dim={data['features'].shape[1]}",
        flush=True,
    )
    if data["features"].ndim != 2:
        raise ValueError(f"{path} features_pooled must be 2D, got {data['features'].shape}")
    if data["labels"].shape[1] != 80:
        raise ValueError(f"{path} labels must have 80 columns, got {data['labels'].shape}")
    return data


def make_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    y_true = y_true.astype(np.uint8)
    y_pred = (probs >= threshold).astype(np.uint8)
    positive_mask = y_true.sum(axis=0) > 0
    if positive_mask.any():
        mean_ap = float(average_precision_score(y_true[:, positive_mask], probs[:, positive_mask], average="macro"))
    else:
        mean_ap = float("nan")
    return {
        "mAP": mean_ap,
        "micro_f1": float(f1_score(y_true.reshape(-1), y_pred.reshape(-1), average="micro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "label_accuracy": float((y_true == y_pred).mean()),
        "subset_accuracy": float(np.all(y_true == y_pred, axis=1).mean()),
        "num_classes_with_positive": int(positive_mask.sum()),
    }


def evaluate(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    criterion: nn.Module,
    device: torch.device,
    batch_size: int,
    threshold: float,
) -> dict[str, float]:
    model.eval()
    probs_all = []
    losses = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            end = min(start + batch_size, len(x))
            xb = torch.from_numpy(x[start:end]).to(device=device, dtype=torch.float32)
            yb = torch.from_numpy(y[start:end]).to(device=device, dtype=torch.float32)
            logits = model(xb)
            losses.append(float(criterion(logits, yb).detach().cpu()))
            probs_all.append(torch.sigmoid(logits).detach().cpu().numpy())
    probs = np.concatenate(probs_all, axis=0)
    metrics = make_metrics(y, probs, threshold=threshold)
    metrics["loss"] = float(np.mean(losses)) if losses else float("nan")
    return metrics


def split_train_val(x: np.ndarray, y: np.ndarray, val_ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    indices = np.arange(len(x))
    rng.shuffle(indices)
    n_val = max(1, int(round(len(indices) * val_ratio)))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]
    if len(train_idx) == 0:
        raise ValueError("Train split is empty after val split.")
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


def train_one_fold(
    features_by_subject: dict[int, dict[str, np.ndarray | str]],
    heldout_subject: int,
    args: argparse.Namespace,
    output_dir: Path,
    device: torch.device,
) -> dict[str, object]:
    train_subjects = [s for s in SUBJECTS if s != heldout_subject]
    x_source = []
    y_source = []
    for subject in train_subjects:
        data = features_by_subject[subject]
        mask = ~data["is_shared1000"]
        x_source.append(data["features"][mask])
        y_source.append(data["labels"][mask])
    x_source = np.concatenate(x_source, axis=0)
    y_source = np.concatenate(y_source, axis=0)
    x_train, y_train, x_val, y_val = split_train_val(
        x_source, y_source, val_ratio=args.val_ratio, seed=args.seed + heldout_subject
    )

    heldout = features_by_subject[heldout_subject]
    test_mask = heldout["is_shared1000"]
    x_test = heldout["features"][test_mask]
    y_test = heldout["labels"][test_mask]
    if len(x_test) == 0:
        raise ValueError(f"No shared1000 test samples for heldout subject {heldout_subject}")

    feature_dim = int(x_train.shape[1])
    model = Coco80MLP(feature_dim=feature_dim, hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    positives = y_train.sum(axis=0)
    negatives = len(y_train) - positives
    pos_weight = negatives / np.maximum(positives, 1.0)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.from_numpy(pos_weight.astype(np.float32)).to(device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=device.type == "cuda",
    )

    fold_dir = ensure_dir(output_dir / f"fold_sub{heldout_subject}")
    best_path = fold_dir / "best.pt"
    best_val_map = -np.inf
    best_epoch = -1
    print(
        f"[mlp:sub{heldout_subject}] train_subjects={train_subjects} "
        f"n_train={len(x_train)} n_val={len(x_val)} n_test={len(x_test)} feature_dim={feature_dim}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb = xb.to(device=device, dtype=torch.float32)
            yb = yb.to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        val_metrics = evaluate(
            model,
            x_val,
            y_val,
            criterion,
            device=device,
            batch_size=args.batch_size,
            threshold=args.threshold,
        )
        train_loss = float(np.mean(losses)) if losses else float("nan")
        if val_metrics["mAP"] > best_val_map:
            best_val_map = val_metrics["mAP"]
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_val_mAP": best_val_map,
                    "feature_dim": feature_dim,
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "threshold": args.threshold,
                    "heldout_subject": heldout_subject,
                    "train_subjects": train_subjects,
                    "feature_layer": features_by_subject[heldout_subject]["feature_layer"],
                    "checkpoint_names": {
                        str(s): features_by_subject[s]["checkpoint_name"] for s in SUBJECTS
                    },
                },
                best_path,
            )

        print(
            f"[mlp:sub{heldout_subject}] epoch {epoch:03d}/{args.epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_mAP={val_metrics['mAP']:.4f} val_microF1={val_metrics['micro_f1']:.4f} "
            f"val_weightedF1={val_metrics['weighted_f1']:.4f}",
            flush=True,
        )

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(
        model,
        x_test,
        y_test,
        criterion,
        device=device,
        batch_size=args.batch_size,
        threshold=args.threshold,
    )
    row = {
        "baseline": "mindeye2_frozen_feature_mlp",
        "feature_layer": features_by_subject[heldout_subject]["feature_layer"],
        "heldout_subject": heldout_subject,
        "train_subjects": " ".join(str(s) for s in train_subjects),
        "n_train": int(len(x_train)),
        "n_val": int(len(x_val)),
        "n_test": int(len(x_test)),
        "mAP": test_metrics["mAP"],
        "micro_f1": test_metrics["micro_f1"],
        "weighted_f1": test_metrics["weighted_f1"],
        "label_accuracy": test_metrics["label_accuracy"],
        "subset_accuracy": test_metrics["subset_accuracy"],
        "threshold": args.threshold,
        "checkpoint_used": str(best_path),
        "feature_dim": feature_dim,
        "best_epoch": best_epoch,
        "best_val_mAP": float(best_val_map),
        "test_loss": test_metrics["loss"],
        "classes_with_test_positive": int(test_metrics["num_classes_with_positive"]),
    }
    write_json(fold_dir / "metrics.json", row)
    print(
        f"[mlp:sub{heldout_subject}] TEST mAP={row['mAP']:.4f} microF1={row['micro_f1']:.4f} "
        f"weightedF1={row['weighted_f1']:.4f} labelAcc={row['label_accuracy']:.4f} "
        f"subsetAcc={row['subset_accuracy']:.4f} best_epoch={best_epoch}",
        flush=True,
    )
    return row


def aggregate_results(output_dir: Path) -> pd.DataFrame:
    rows = []
    for metrics_path in sorted(output_dir.glob("fold_sub*/metrics.json")):
        with metrics_path.open("r", encoding="utf-8") as f:
            rows.append(json.load(f))
    if not rows:
        print(f"[mlp] no fold metrics found under {output_dir}")
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values("heldout_subject")
    df.to_csv(output_dir / "results_per_fold.csv", index=False)
    numeric_cols = [
        "mAP",
        "micro_f1",
        "weighted_f1",
        "label_accuracy",
        "subset_accuracy",
    ]
    summary = {
        "num_folds": int(len(df)),
        "folds": [int(x) for x in df["heldout_subject"].tolist()],
    }
    for col in numeric_cols:
        summary[f"{col}_mean"] = float(df[col].mean())
        summary[f"{col}_std"] = float(df[col].std(ddof=0))
    write_json(output_dir / "results_summary.json", summary)
    print("[mlp] compact results:", flush=True)
    print(
        df[
            [
                "heldout_subject",
                "n_train",
                "n_val",
                "n_test",
                "mAP",
                "micro_f1",
                "weighted_f1",
                "label_accuracy",
                "subset_accuracy",
            ]
        ].to_string(index=False)
    )
    return df


def main() -> None:
    args = parse_args()
    paths = resolve_paths(args)
    features_dir = paths.features_dir
    output_dir = ensure_dir(args.output_dir or paths.mlp_output_dir)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")

    if args.aggregate_only:
        aggregate_results(output_dir)
        return

    heldout_subjects = parse_subjects(args.heldout_subjects)
    config = {
        "paths": dataclass_to_jsonable(paths),
        "features_dir": str(features_dir),
        "output_dir": str(output_dir),
        "heldout_subjects": heldout_subjects,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "val_ratio": args.val_ratio,
        "threshold": args.threshold,
        "seed": args.seed,
        "device": str(device),
    }
    write_json(output_dir / "config.json", config)
    print(f"[mlp] features_dir={features_dir}", flush=True)
    print(f"[mlp] output_dir={output_dir} device={device}", flush=True)

    features_by_subject = {subject: load_subject_features(features_dir, subject) for subject in SUBJECTS}
    feature_dims = {subject: data["features"].shape[1] for subject, data in features_by_subject.items()}
    if len(set(feature_dims.values())) != 1:
        raise ValueError(f"Feature dims differ across subjects: {feature_dims}")
    for subject, data in features_by_subject.items():
        print(
            f"[mlp] {subject_tag(subject)} N={len(data['features'])} "
            f"shared={int(data['is_shared1000'].sum())} feature_dim={data['features'].shape[1]} "
            f"layer={data['feature_layer']}",
            flush=True,
        )

    rows = []
    for heldout_subject in heldout_subjects:
        rows.append(
            train_one_fold(
                features_by_subject=features_by_subject,
                heldout_subject=heldout_subject,
                args=args,
                output_dir=output_dir,
                device=device,
            )
        )
    aggregate_results(output_dir)


if __name__ == "__main__":
    main()
