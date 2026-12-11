from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class EventStats:
    value_mean: np.ndarray
    value_std: np.ndarray
    static_mean: np.ndarray
    static_std: np.ndarray
    pos_weight: float


def load_event_cache(path):
    cache = np.load(path, allow_pickle=True)
    if not np.isin(cache["labels"], [0, 1]).all():
        raise ValueError("Labels must be binary before conversion.")
    return {
        "records": cache["records"],
        "labels": cache["labels"].astype(np.int64),
        "record_ids": cache["record_ids"],
        "static": cache["static"].astype(np.float32),
        "var_names": cache["var_names"],
    }


def compute_stats(cache, train_indices):
    records = cache["records"]
    labels = cache["labels"][train_indices]
    num_vars = len(cache["var_names"])

    sums = np.zeros(num_vars, dtype=np.float64)
    sq_sums = np.zeros(num_vars, dtype=np.float64)
    counts = np.zeros(num_vars, dtype=np.float64)
    for idx in train_indices:
        rec = records[int(idx)]
        values = rec["value"].astype(np.float64)
        vars_ = rec["var"].astype(np.int64)
        np.add.at(sums, vars_, values)
        np.add.at(sq_sums, vars_, values * values)
        np.add.at(counts, vars_, 1.0)

    value_mean = sums / np.maximum(counts, 1.0)
    value_var = sq_sums / np.maximum(counts, 1.0) - value_mean * value_mean
    value_std = np.sqrt(np.maximum(value_var, 1e-6))
    value_mean[counts == 0] = 0.0
    value_std[counts == 0] = 1.0

    static_train = cache["static"][train_indices].astype(np.float64)
    static_mean = static_train.mean(axis=0)
    static_std = static_train.std(axis=0)
    static_std[static_std < 1e-6] = 1.0

    positives = labels.sum()
    negatives = len(labels) - positives
    pos_weight = float(negatives / max(positives, 1))

    return EventStats(
        value_mean=value_mean.astype(np.float32),
        value_std=value_std.astype(np.float32),
        static_mean=static_mean.astype(np.float32),
        static_std=static_std.astype(np.float32),
        pos_weight=pos_weight,
    )


class EventDataset(Dataset):
    def __init__(self, cache, indices, stats):
        self.cache = cache
        self.indices = np.asarray(indices, dtype=np.int64)
        self.stats = stats

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        idx = int(self.indices[item])
        rec = self.cache["records"][idx]
        vars_ = rec["var"].astype(np.int64)
        values = rec["value"].astype(np.float32)
        values = (values - self.stats.value_mean[vars_]) / self.stats.value_std[vars_]

        static = self.cache["static"][idx]
        static = (static - self.stats.static_mean) / self.stats.static_std

        return {
            "value": torch.from_numpy(values.astype(np.float32)),
            "var": torch.from_numpy(vars_),
            "time": torch.from_numpy(rec["time"].astype(np.float32)),
            "dt_global": torch.from_numpy(rec["dt_global"].astype(np.float32)),
            "dt_var": torch.from_numpy(rec["dt_var"].astype(np.float32)),
            "static": torch.from_numpy(static.astype(np.float32)),
            "label": torch.tensor(self.cache["labels"][idx], dtype=torch.float32),
        }


def collate_events(batch):
    batch_size = len(batch)
    max_len = max(sample["value"].numel() for sample in batch)
    static_dim = batch[0]["static"].numel()

    out = {
        "value": torch.zeros(batch_size, max_len, dtype=torch.float32),
        "var": torch.zeros(batch_size, max_len, dtype=torch.long),
        "time": torch.zeros(batch_size, max_len, dtype=torch.float32),
        "dt_global": torch.zeros(batch_size, max_len, dtype=torch.float32),
        "dt_var": torch.zeros(batch_size, max_len, dtype=torch.float32),
        "mask": torch.zeros(batch_size, max_len, dtype=torch.bool),
        "static": torch.zeros(batch_size, static_dim, dtype=torch.float32),
        "label": torch.zeros(batch_size, dtype=torch.float32),
    }

    for i, sample in enumerate(batch):
        length = sample["value"].numel()
        out["value"][i, :length] = sample["value"]
        out["var"][i, :length] = sample["var"]
        out["time"][i, :length] = sample["time"]
        out["dt_global"][i, :length] = sample["dt_global"]
        out["dt_var"][i, :length] = sample["dt_var"]
        out["mask"][i, :length] = True
        out["static"][i] = sample["static"]
        out["label"][i] = sample["label"]

    return out
