"""Train and evaluate ETMamba with a fixed patient-level split."""

import argparse
import json
import random
import time
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("p12", "p19", "physionet", "mimic3"), required=True)
    parser.add_argument("--cache", type=Path, help="Defaults to data/<dataset>.npz.")
    parser.add_argument("--split", type=Path, help="Defaults to data/<dataset>_split.npy.")
    parser.add_argument("--output-dir", type=Path, help="Defaults to runs/<dataset>/seed<seed>.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--d-state", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    args.cache = args.cache or Path("data") / f"{args.dataset}.npz"
    args.split = args.split or Path("data") / f"{args.dataset}_split.npy"
    args.output_dir = args.output_dir or Path("runs") / args.dataset / f"seed{args.seed}"
    if min(args.epochs, args.patience, args.batch_size, args.d_state) < 1:
        parser.error("epochs, patience, batch size, and state size must be positive")
    if args.hidden_dim < 2 or not 0 <= args.dropout < 1 or args.lr <= 0:
        parser.error("invalid hidden size, dropout, or learning rate")
    return args


def load_inputs(cache_path, split_path):
    import numpy as np
    from src.event_dataset import load_event_cache

    cache = load_event_cache(cache_path)
    split = np.load(split_path, allow_pickle=True)
    if len(split) != 3:
        raise ValueError("The split must contain train, validation, and test indices.")
    indices = [np.asarray(part, dtype=np.int64) for part in split]
    merged = np.concatenate(indices)
    if any(part.ndim != 1 or len(part) == 0 for part in indices):
        raise ValueError("Each split must be a nonempty one-dimensional index array.")
    if (
        len(np.unique(merged)) != len(merged)
        or merged.min() < 0
        or merged.max() >= len(cache["labels"])
    ):
        raise ValueError("Split indices must be valid, disjoint, and duplicate-free.")
    if not np.isin(cache["labels"], [0, 1]).all():
        raise ValueError("Labels must be binary.")
    for part in indices:
        if len(np.unique(cache["labels"][part])) != 2:
            raise ValueError("Each split needs both classes for AUROC/AUPRC.")
    num_vars = len(cache["var_names"])
    for record in cache["records"][merged]:
        arrays = [
            np.asarray(record[key]) for key in ("value", "var", "time", "dt_global", "dt_var")
        ]
        values, variables, times, global_gaps, variable_gaps = arrays
        if not len(values) or any(a.ndim != 1 or len(a) != len(values) for a in arrays):
            raise ValueError("Records need nonempty, aligned event arrays.")
        if not all(np.isfinite(a).all() for a in arrays):
            raise ValueError("Event arrays must be finite.")
        if (
            not np.equal(variables, variables.astype(int)).all()
            or variables.min() < 0
            or variables.max() >= num_vars
        ):
            raise ValueError("Variable IDs must index var_names.")
        if (times < 0).any() or (np.diff(times) < 0).any():
            raise ValueError("Events must be in nonnegative chronological order.")
        expected_global = np.concatenate(([0.0], np.diff(times)))
        if not np.allclose(global_gaps, expected_global, atol=1e-6, rtol=1e-5):
            raise ValueError("Global intervals must start at zero and match event times.")
        for variable in np.unique(variables):
            positions = np.flatnonzero(variables == variable)
            expected = np.concatenate(([0.0], np.diff(times[positions])))
            if not np.allclose(variable_gaps[positions], expected, atol=1e-6, rtol=1e-5):
                raise ValueError(
                    "Each variable's first interval must be zero; later intervals must match its times."
                )
    if not np.isfinite(cache["static"]).all():
        raise ValueError("Static features must be finite.")
    return cache, indices


def clock_anchors(cache, train_indices):
    import numpy as np

    positive = []
    for index in train_indices:
        gaps = cache["records"][index]["dt_var"]
        positive.extend(gaps[gaps > 0].tolist())
    if not positive:
        raise ValueError("Training data needs positive variable intervals for clock anchors.")
    low, high = np.quantile(positive, [0.05, 0.95])
    return np.geomspace(low, high, 3).astype(np.float32)


def evaluate(model, loader, device):
    import numpy as np
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score

    model.eval()
    probabilities, labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**{key: value for key, value in batch.items() if key != "label"})
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite evaluation logits.")
            probabilities.append(logits.sigmoid().cpu().numpy())
            labels.append(batch["label"].cpu().numpy())
    labels, probabilities = np.concatenate(labels), np.concatenate(probabilities)
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
    }


def main(argv=None):
    args = parse_args(argv)
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from src.etmamba import ETMamba
    from src.event_dataset import EventDataset, collate_events, compute_stats

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Output directory is not empty; choose a new run directory.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA and the mamba-ssm selective-scan extension.")
    cache, (train_indices, val_indices, test_indices) = load_inputs(args.cache, args.split)
    stats = compute_stats(cache, train_indices)
    anchors = clock_anchors(cache, train_indices)
    loaders = [
        DataLoader(
            EventDataset(cache, indices, stats),
            batch_size=args.batch_size,
            shuffle=(index == 0),
            collate_fn=collate_events,
        )
        for index, indices in enumerate((train_indices, val_indices, test_indices))
    ]
    model = ETMamba(
        len(cache["var_names"]),
        cache["static"].shape[1],
        torch.from_numpy(anchors),
        args.hidden_dim,
        args.d_state,
        args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(stats.pos_weight, device=device)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    config.update(implementation="etmamba-paper-aligned-v1", anchors=anchors.tolist())
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    history, best_score, best_epoch, time_to_best = [], -float("inf"), 0, 0.0
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    best_path = args.output_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        torch.cuda.synchronize(device)
        epoch_started = time.perf_counter()
        model.train()
        losses = []
        for batch in loaders[0]:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            logits = model(**{key: value for key, value in batch.items() if key != "label"})
            loss = criterion(logits, batch["label"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        validation = evaluate(model, loaders[1], device)
        torch.cuda.synchronize(device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "epoch_time_sec": time.perf_counter() - epoch_started,
                "val_auroc": validation["auroc"],
                "val_auprc": validation["auprc"],
            }
        )
        print(json.dumps(history[-1]), flush=True)
        if validation["auprc"] > best_score:
            best_score, best_epoch = validation["auprc"], epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": config,
                    "stats": vars(stats),
                    "var_names": cache["var_names"],
                    "best_epoch": best_epoch,
                    "best_val_auprc": best_score,
                },
                best_path,
            )
            torch.cuda.synchronize(device)
            time_to_best = time.perf_counter() - started
        elif epoch - best_epoch >= args.patience:
            break
    torch.cuda.synchronize(device)
    training_time = time.perf_counter() - started
    train_allocated = torch.cuda.max_memory_allocated(device) / 1024**2
    train_reserved = torch.cuda.max_memory_reserved(device) / 1024**2
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    test = evaluate(model, loaders[2], device)
    result = {
        "best_epoch": best_epoch,
        "num_epochs_ran": len(history),
        "best_val_auprc": best_score,
        "test_auroc": test["auroc"],
        "test_auprc": test["auprc"],
        "total_train_time_sec": training_time,
        "time_to_best_epoch_sec": time_to_best,
        "train_peak_allocated_mib": train_allocated,
        "train_peak_reserved_mib": train_reserved,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps({"config": config, "history": history, "result": result}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
