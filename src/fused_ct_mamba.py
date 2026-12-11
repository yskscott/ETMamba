import importlib.util
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.ct_event_mamba import CTSelectiveBackbone

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    SELECTIVE_SCAN_IMPORT_ERROR = None
except Exception as exc:  # Only required by fused scan model types.
    try:
        import site

        selective_scan_path = next(
            path
            for root in site.getsitepackages()
            for path in [
                Path(root)
                / "mamba_ssm"
                / "ops"
                / "selective_scan_interface.py"
            ]
            if path.exists()
        )
        spec = importlib.util.spec_from_file_location(
            "_mamba_selective_scan_interface", selective_scan_path
        )
        selective_scan_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(selective_scan_module)
        selective_scan_fn = selective_scan_module.selective_scan_fn
        SELECTIVE_SCAN_IMPORT_ERROR = None
    except Exception as fallback_exc:
        selective_scan_fn = None
        SELECTIVE_SCAN_IMPORT_ERROR = fallback_exc


FUSED_SCAN_MIN_DELTA = 1e-4
_OFFICIAL_MAMBA_CLASS = None


def _official_mamba_class():
    global _OFFICIAL_MAMBA_CLASS
    if _OFFICIAL_MAMBA_CLASS is None:
        try:
            from mamba_ssm import Mamba
        except Exception as exc:
            # mamba_ssm 2.2.x imports its language-model utilities from the
            # package root. Newer Transformers releases can break that optional
            # import after the official Mamba block itself has already loaded.
            block_module = sys.modules.get("mamba_ssm.modules.mamba_simple")
            Mamba = getattr(block_module, "Mamba", None)
            if Mamba is None:
                raise RuntimeError(
                    "scan_backend=mamba_ssm requires the official mamba_ssm package "
                    "and its compiled CUDA extensions"
                ) from exc
        _OFFICIAL_MAMBA_CLASS = Mamba
    return _OFFICIAL_MAMBA_CLASS

GROUP_WRITEBACK_MODES = {
    "existing",
    "size_prior",
    "size_prior_enhanced_gate",
}

DUAL_PATH_SCAN_MODES = {
    "dual_path_all_groups",
    "dual_path_multi_event_only",
    "dual_path_writeback_masked",
}

STRICT_GROUP_ONLY_SCAN_MODE = "group_only_multi_event"
TIME_SYNCHRONOUS_SET_SCAN_MODE = "time_synchronous_set"
GLOBAL_COMBINATION_FLOWS = {
    "event_primary_corrective",
    "cross_resolution_adapter",
    "single_global_projection",
}
REPRESENTATION_FLOWS = {"legacy", "unified_global", *GLOBAL_COMBINATION_FLOWS}


def _canonical_global_scan_mode(mode):
    """Keep the original dual_path name as an all-groups compatibility alias."""

    return "dual_path_all_groups" if mode == "dual_path" else mode


def _resolve_group_layer_ids(group_layer_ids, num_layers, legacy_mode):
    """Resolve optional 1-based explicit group layers, preserving last/all."""

    if group_layer_ids is None or group_layer_ids == "":
        if legacy_mode == "last":
            return (num_layers,)
        if legacy_mode == "all":
            return tuple(range(1, num_layers + 1))
        raise ValueError(f"Unknown dual_path_group_layers: {legacy_mode}")
    if isinstance(group_layer_ids, str):
        values = tuple(int(item.strip()) for item in group_layer_ids.split(",") if item.strip())
    else:
        values = tuple(int(item) for item in group_layer_ids)
    if not values:
        return ()
    if len(set(values)) != len(values):
        raise ValueError("group_layer_ids must not contain duplicates")
    if any(layer_id < 1 or layer_id > num_layers for layer_id in values):
        raise ValueError(f"group_layer_ids must be within [1, {num_layers}]")
    return tuple(sorted(values))


def inverse_softplus_scalar(value):
    value = torch.tensor(float(value), dtype=torch.float32)
    return float(torch.log(torch.expm1(value)).item())


def _require_selective_scan():
    if selective_scan_fn is None:
        raise ImportError(
            "CT-Mamba model types require mamba-ssm selective_scan_fn. "
            "Install a compatible mamba-ssm build in the CUDA environment. "
            f"Original import error: {type(SELECTIVE_SCAN_IMPORT_ERROR).__name__}: "
            f"{SELECTIVE_SCAN_IMPORT_ERROR}"
        ) from SELECTIVE_SCAN_IMPORT_ERROR


def pack_variable_sequences(encoded, var, dt_var, mask, num_vars, time=None):
    """Pack ragged per-variable event streams into dense scan rows."""

    batch_size, seq_len, hidden_dim = encoded.shape
    device = encoded.device
    batch_ids = torch.arange(batch_size, device=device).unsqueeze(1).expand(batch_size, seq_len)
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)
    valid = mask
    row_ids = (batch_ids * num_vars + var)[valid]
    if row_ids.numel() == 0:
        rows = batch_size * num_vars
        packed = encoded.new_zeros(rows, 1, hidden_dim)
        packed_dt = dt_var.new_zeros(rows, 1)
        packed_time = dt_var.new_zeros(rows, 1)
        packed_mask = mask.new_zeros(rows, 1)
        scatter = {
            "event_flat": torch.empty(0, dtype=torch.long, device=device),
            "packed_flat": torch.empty(0, dtype=torch.long, device=device),
            "counts": torch.zeros(rows, dtype=torch.long, device=device),
            "max_len": 1,
            "row_var": torch.arange(rows, device=device) % num_vars,
        }
        if time is None:
            return packed, packed_dt, packed_mask, scatter
        return packed, packed_dt, packed_mask, scatter, packed_time

    flat_event = (batch_ids * seq_len + pos_ids)[valid]
    flat_pos = pos_ids[valid]
    flat_encoded = encoded[valid]
    flat_dt = dt_var[valid]
    flat_time = None if time is None else time[valid]

    order = torch.argsort(row_ids * seq_len + flat_pos)
    sorted_row = row_ids[order]
    sorted_event = flat_event[order]
    sorted_encoded = flat_encoded[order]
    sorted_dt = flat_dt[order]
    sorted_time = None if flat_time is None else flat_time[order]

    n = sorted_row.numel()
    idx = torch.arange(n, device=device)
    group_start = torch.ones(n, dtype=torch.bool, device=device)
    group_start[1:] = sorted_row[1:] != sorted_row[:-1]
    start_idx = torch.where(group_start, idx, torch.zeros_like(idx))
    group_start_idx = torch.cummax(start_idx, dim=0).values
    rank = idx - group_start_idx

    counts = torch.bincount(sorted_row, minlength=batch_size * num_vars)
    max_len = max(int(counts.max().item()), 1)
    rows = batch_size * num_vars
    packed = encoded.new_zeros(rows, max_len, hidden_dim)
    packed_dt = dt_var.new_zeros(rows, max_len)
    packed_time = dt_var.new_zeros(rows, max_len)
    packed_mask = mask.new_zeros(rows, max_len)

    packed_flat = sorted_row * max_len + rank
    packed.view(-1, hidden_dim).index_copy_(0, packed_flat, sorted_encoded)
    packed_dt.view(-1).index_copy_(0, packed_flat, sorted_dt)
    if sorted_time is not None:
        packed_time.view(-1).index_copy_(0, packed_flat, sorted_time)
    packed_mask.view(-1)[packed_flat] = True

    scatter = {
        "event_flat": sorted_event,
        "packed_flat": packed_flat,
        "counts": counts,
        "max_len": max_len,
        "row_var": torch.arange(rows, device=device) % num_vars,
    }
    if time is None:
        return packed, packed_dt, packed_mask, scatter
    return packed, packed_dt, packed_mask, scatter, packed_time


def _time_group_layout(time, mask, time_group_eps=1e-6):
    """Build a vectorized layout for chronological, simultaneous-event groups."""

    batch_size, seq_len = time.shape
    device = time.device
    batch_ids = torch.arange(batch_size, device=device).unsqueeze(1).expand(
        batch_size, seq_len
    )

    group_start = torch.zeros_like(mask)
    if seq_len > 0:
        group_start[:, 0] = mask[:, 0]
    if seq_len > 1:
        time_changed = (time[:, 1:] - time[:, :-1]).abs() > time_group_eps
        group_start[:, 1:] = mask[:, 1:] & ((~mask[:, :-1]) | time_changed)

    group_counts = group_start.long().sum(dim=1)
    max_groups = max(int(group_counts.max().item()), 1)
    event_group_index = torch.zeros(
        batch_size, seq_len, dtype=torch.long, device=device
    )
    if seq_len > 0:
        event_group_index = (group_start.long().cumsum(dim=1) - 1).clamp_min(0)
        event_group_index = event_group_index * mask.long()

    group_ids = torch.arange(max_groups, device=device).unsqueeze(0)
    group_mask = group_ids < group_counts.unsqueeze(1)

    group_times_out = time.new_zeros(batch_size, max_groups)
    flat_start_rows = batch_ids[group_start] * max_groups + event_group_index[group_start]
    if flat_start_rows.numel() > 0:
        group_times_out.view(-1).index_copy_(0, flat_start_rows, time[group_start])

    # Match event gaps: the first group is measured from the time origin.
    group_dt = time.new_zeros(batch_size, max_groups)
    if max_groups > 0:
        group_dt[:, 0] = torch.where(
            group_mask[:, 0],
            group_times_out[:, 0].clamp_min(0.0),
            group_dt[:, 0],
        )
    if max_groups > 1:
        dt = (group_times_out[:, 1:] - group_times_out[:, :-1]).clamp_min(0.0)
        group_dt[:, 1:] = torch.where(group_mask[:, 1:], dt, group_dt[:, 1:])

    return {
        "group_times": group_times_out,
        "group_dt": group_dt,
        "group_mask": group_mask,
        "event_group_index": event_group_index,
        "flat_group_rows": batch_ids[mask] * max_groups + event_group_index[mask],
        "max_groups": max_groups,
    }


def _multi_event_group_layout(var, time, mask, num_vars, time_group_eps=1e-6):
    """Mark time groups containing observations from at least two variables."""

    layout = _time_group_layout(time, mask, time_group_eps=time_group_eps)
    total_groups = time.size(0) * layout["max_groups"]
    unique_variable_counts = torch.zeros(
        total_groups,
        dtype=torch.long,
        device=time.device,
    )
    if layout["flat_group_rows"].numel() > 0:
        group_variable_pairs = (
            layout["flat_group_rows"] * num_vars + var[mask].long()
        )
        unique_pairs = torch.unique(group_variable_pairs)
        unique_group_rows = torch.div(unique_pairs, num_vars, rounding_mode="floor")
        unique_variable_counts.index_add_(
            0,
            unique_group_rows,
            torch.ones_like(unique_group_rows, dtype=torch.long),
        )
    unique_variable_counts = unique_variable_counts.view(
        time.size(0), layout["max_groups"]
    )
    multi_group_mask = (unique_variable_counts >= 2) & layout["group_mask"]
    writeback_mask = torch.gather(
        multi_group_mask,
        dim=1,
        index=layout["event_group_index"],
    ) & mask
    return {
        "multi_group_mask": multi_group_mask,
        "writeback_mask": writeback_mask,
        "unique_variable_counts": unique_variable_counts,
    }


def _compact_selected_time_groups(groups, selected_group_mask):
    """Compact selected groups and recompute deltas on their physical times."""

    batch_size, _, hidden_dim = groups["group_states"].shape
    device = groups["group_states"].device
    selected_counts = selected_group_mask.long().sum(dim=1)
    max_selected = max(int(selected_counts.max().item()), 1)
    selected_index = (
        selected_group_mask.long().cumsum(dim=1) - 1
    ).clamp_min(0)
    selected_index = selected_index * selected_group_mask.long()
    batch_ids = torch.arange(batch_size, device=device).unsqueeze(1).expand_as(
        selected_group_mask
    )
    flat_compact = batch_ids[selected_group_mask] * max_selected + selected_index[
        selected_group_mask
    ]

    compact_states = groups["group_states"].new_zeros(
        batch_size * max_selected, hidden_dim
    )
    compact_times = groups["group_times"].new_zeros(batch_size * max_selected)
    if flat_compact.numel() > 0:
        compact_states.index_copy_(
            0, flat_compact, groups["group_states"][selected_group_mask]
        )
        compact_times.index_copy_(
            0, flat_compact, groups["group_times"][selected_group_mask]
        )
    compact_states = compact_states.view(batch_size, max_selected, hidden_dim)
    compact_times = compact_times.view(batch_size, max_selected)
    compact_group_ids = torch.arange(max_selected, device=device).unsqueeze(0)
    compact_mask = compact_group_ids < selected_counts.unsqueeze(1)
    compact_dt = compact_times.new_zeros(batch_size, max_selected)
    compact_dt[:, 0] = torch.where(
        compact_mask[:, 0], compact_times[:, 0].clamp_min(0.0), compact_dt[:, 0]
    )
    if max_selected > 1:
        compact_dt[:, 1:] = torch.where(
            compact_mask[:, 1:],
            (compact_times[:, 1:] - compact_times[:, :-1]).clamp_min(0.0),
            compact_dt[:, 1:],
        )
    event_compact_index = torch.gather(
        selected_index,
        dim=1,
        index=groups["event_group_index"],
    )
    return {
        "group_states": compact_states,
        "group_times": compact_times,
        "group_dt": compact_dt,
        "group_mask": compact_mask,
        "event_group_index": event_compact_index,
    }


def group_events_by_time(hidden_states, time, mask, time_group_eps=1e-6):
    """Mean-pool simultaneous events so global scan advances by real timestamps."""

    batch_size, _, hidden_dim = hidden_states.shape
    layout = _time_group_layout(time, mask, time_group_eps=time_group_eps)
    flat_group_rows = layout.pop("flat_group_rows")
    max_groups = layout.pop("max_groups")
    group_sums = hidden_states.new_zeros(batch_size * max_groups, hidden_dim)
    group_sizes = hidden_states.new_zeros(batch_size * max_groups)
    if flat_group_rows.numel() > 0:
        group_sums.index_add_(0, flat_group_rows, hidden_states[mask])
        group_sizes.index_add_(
            0,
            flat_group_rows,
            torch.ones(
                flat_group_rows.numel(),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            ),
        )
    layout["group_states"] = (
        group_sums / group_sizes.clamp_min(1.0).unsqueeze(-1)
    ).view(batch_size, max_groups, hidden_dim)
    return layout


def broadcast_time_group_deltas(time, mask, time_group_eps=1e-6):
    """Broadcast each real timestamp gap to every event in that time group."""

    layout = _time_group_layout(time, mask, time_group_eps=time_group_eps)
    event_dt = torch.gather(
        layout["group_dt"], dim=1, index=layout["event_group_index"]
    )
    return event_dt * mask.to(event_dt.dtype)


class TimeSynchronousSetEncoder(nn.Module):
    """Variable-aware DeepSets encoder for simultaneous event sets."""

    def __init__(self, hidden_dim, num_vars):
        super().__init__()
        self.variable_embedding = nn.Embedding(num_vars, hidden_dim)
        self.event_map = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.group_map = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, hidden_states, var, time, mask, time_group_eps=1e-6):
        layout = _time_group_layout(time, mask, time_group_eps=time_group_eps)
        batch_size, _, hidden_dim = hidden_states.shape
        total_groups = batch_size * layout["max_groups"]
        group_sums = hidden_states.new_zeros(total_groups, hidden_dim)
        if layout["flat_group_rows"].numel() > 0:
            event_features = self.event_map(
                torch.cat(
                    [hidden_states, self.variable_embedding(var)], dim=-1
                )
            )
            group_sums.index_add_(
                0, layout["flat_group_rows"], event_features[mask]
            )
        group_states = self.group_map(
            group_sums.view(batch_size, layout["max_groups"], hidden_dim)
        )
        layout["group_states"] = group_states * layout["group_mask"].unsqueeze(
            -1
        ).to(group_states.dtype)
        layout.pop("flat_group_rows")
        layout.pop("max_groups")
        return layout


class VariableAwareTimeGroupPooler(nn.Module):
    """Permutation-invariant, single-query pooling for simultaneous events."""

    def __init__(self, hidden_dim, num_vars):
        super().__init__()
        self.variable_embedding = nn.Embedding(num_vars, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.query = nn.Parameter(torch.empty(hidden_dim))
        self.output_norm = nn.LayerNorm(hidden_dim)
        nn.init.normal_(self.query, mean=0.0, std=hidden_dim ** -0.5)

    def _pool_from_layout(self, hidden_states, var, mask, layout):
        batch_size, _, hidden_dim = hidden_states.shape
        flat_group_rows = layout["flat_group_rows"]
        max_groups = layout["max_groups"]
        group_states = hidden_states.new_zeros(batch_size * max_groups, hidden_dim)

        if flat_group_rows.numel() > 0:
            variable_features = self.variable_embedding(var)
            keys = torch.tanh(self.key_proj(hidden_states) + variable_features)
            values = self.value_proj(hidden_states) + variable_features
            scores = (keys * self.query.to(hidden_states.dtype)).sum(dim=-1)
            valid_scores = scores[mask]

            group_max = torch.full(
                (batch_size * max_groups,),
                torch.finfo(hidden_states.dtype).min,
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            group_max.scatter_reduce_(
                0,
                flat_group_rows,
                valid_scores,
                reduce="amax",
                include_self=True,
            )
            unnormalized = torch.exp(valid_scores - group_max[flat_group_rows])
            group_total = hidden_states.new_zeros(batch_size * max_groups)
            group_total.index_add_(0, flat_group_rows, unnormalized)
            weights = unnormalized / group_total[flat_group_rows].clamp_min(
                torch.finfo(hidden_states.dtype).eps
            )
            group_states.index_add_(0, flat_group_rows, values[mask] * weights.unsqueeze(-1))

        group_states = self.output_norm(
            group_states.view(batch_size, max_groups, hidden_dim)
        )
        group_states = group_states * layout["group_mask"].unsqueeze(-1).to(
            group_states.dtype
        )
        return group_states

    def forward(self, hidden_states, var, time, mask, time_group_eps=1e-6):
        layout = _time_group_layout(time, mask, time_group_eps=time_group_eps)
        layout["group_states"] = self._pool_from_layout(
            hidden_states, var, mask, layout
        )
        layout.pop("flat_group_rows")
        layout.pop("max_groups")
        return layout


def _group_mean_max_count(hidden_states, mask, layout):
    """Return vectorized mean, max, and count features for each time group."""

    batch_size, _, hidden_dim = hidden_states.shape
    flat_group_rows = layout["flat_group_rows"]
    max_groups = layout["max_groups"]
    total_groups = batch_size * max_groups
    group_sums = hidden_states.new_zeros(total_groups, hidden_dim)
    group_counts = hidden_states.new_zeros(total_groups)
    group_max = torch.full(
        (total_groups, hidden_dim),
        torch.finfo(hidden_states.dtype).min,
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    if flat_group_rows.numel() > 0:
        valid_states = hidden_states[mask]
        group_sums.index_add_(0, flat_group_rows, valid_states)
        group_counts.index_add_(
            0,
            flat_group_rows,
            torch.ones(
                flat_group_rows.numel(),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            ),
        )
        group_max.scatter_reduce_(
            0,
            flat_group_rows.unsqueeze(-1).expand(-1, hidden_dim),
            valid_states,
            reduce="amax",
            include_self=True,
        )
    group_mean = group_sums / group_counts.clamp_min(1.0).unsqueeze(-1)
    valid_groups = layout["group_mask"].reshape(-1)
    group_max = torch.where(valid_groups.unsqueeze(-1), group_max, torch.zeros_like(group_max))
    group_count = torch.log1p(group_counts).unsqueeze(-1)
    return (
        group_mean.view(batch_size, max_groups, hidden_dim),
        group_max.view(batch_size, max_groups, hidden_dim),
        group_count.view(batch_size, max_groups, 1),
    )


class CompositeTimeGroupEncoder(nn.Module):
    """Permutation-invariant encoder with selectable group-token statistics."""

    def __init__(self, hidden_dim, num_vars, mode="full"):
        super().__init__()
        if mode not in {"mean", "attention", "mean_max_count", "full"}:
            raise ValueError(f"Unknown dual-path group encoder mode: {mode}")
        self.mode = mode
        self.attention_pool = VariableAwareTimeGroupPooler(hidden_dim, num_vars)
        fusion_input_dim = (
            hidden_dim * 3 + 1
            if mode == "full"
            else hidden_dim * 2 + 1
            if mode == "mean_max_count"
            else 0
        )
        self.fuse = (
            nn.Sequential(
                nn.Linear(fusion_input_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            if fusion_input_dim
            else None
        )

    def forward(self, hidden_states, var, time, mask, time_group_eps=1e-6):
        layout = _time_group_layout(time, mask, time_group_eps=time_group_eps)
        attention = self.attention_pool._pool_from_layout(
            hidden_states, var, mask, layout
        )
        mean, maximum, count = _group_mean_max_count(hidden_states, mask, layout)
        if self.mode == "mean":
            group_states = mean
        elif self.mode == "attention":
            group_states = attention
        elif self.mode == "mean_max_count":
            group_states = self.fuse(torch.cat([mean, maximum, count], dim=-1))
        else:
            group_states = self.fuse(torch.cat([attention, mean, maximum, count], dim=-1))
        group_states = group_states * layout["group_mask"].unsqueeze(-1).to(
            group_states.dtype
        )
        layout["group_states"] = group_states
        layout.pop("flat_group_rows")
        layout.pop("max_groups")
        return layout


class InducedTimeGroupSetEncoder(nn.Module):
    """Linear-complexity induced attention encoder for timestamp event sets."""

    def __init__(self, hidden_dim, num_vars, num_inducing_points=4, num_heads=4):
        super().__init__()
        if num_inducing_points < 1:
            raise ValueError("num_inducing_points must be >= 1")
        if hidden_dim % num_heads != 0:
            num_heads = 1
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.num_inducing_points = num_inducing_points
        self.variable_embedding = nn.Embedding(num_vars, hidden_dim)
        self.event_input = nn.Linear(hidden_dim * 2, hidden_dim)
        self.inducing_points = nn.Parameter(
            torch.empty(num_inducing_points, hidden_dim)
        )
        self.pool_seed = nn.Parameter(torch.empty(1, hidden_dim))

        self.induce_q = nn.Linear(hidden_dim, hidden_dim)
        self.induce_k = nn.Linear(hidden_dim, hidden_dim)
        self.induce_v = nn.Linear(hidden_dim, hidden_dim)
        self.induce_out = nn.Linear(hidden_dim, hidden_dim)
        self.induce_norm1 = nn.LayerNorm(hidden_dim)
        self.induce_ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.induce_norm2 = nn.LayerNorm(hidden_dim)

        self.event_q = nn.Linear(hidden_dim, hidden_dim)
        self.event_k = nn.Linear(hidden_dim, hidden_dim)
        self.event_v = nn.Linear(hidden_dim, hidden_dim)
        self.event_out = nn.Linear(hidden_dim, hidden_dim)
        self.event_norm1 = nn.LayerNorm(hidden_dim)
        self.event_ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.event_norm2 = nn.LayerNorm(hidden_dim)

        self.pool_q = nn.Linear(hidden_dim, hidden_dim)
        self.pool_k = nn.Linear(hidden_dim, hidden_dim)
        self.pool_v = nn.Linear(hidden_dim, hidden_dim)
        self.pool_out = nn.Linear(hidden_dim, hidden_dim)
        self.pool_norm1 = nn.LayerNorm(hidden_dim)
        self.pool_ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.pool_norm2 = nn.LayerNorm(hidden_dim)

        nn.init.normal_(self.inducing_points, std=hidden_dim ** -0.5)
        nn.init.normal_(self.pool_seed, std=hidden_dim ** -0.5)

    def _split_heads(self, values):
        return values.view(*values.shape[:-1], self.num_heads, self.head_dim)

    def _group_queries_attend_events(
        self, queries, events, group_rows, q_proj, k_proj, v_proj, out_proj
    ):
        """Let fixed queries attend to variable-length event sets by group."""

        total_groups, query_count, _ = queries.shape
        query_heads = self._split_heads(q_proj(queries))
        event_keys = self._split_heads(k_proj(events))
        event_values = self._split_heads(v_proj(events))
        selected_queries = query_heads[group_rows]
        scores = (selected_queries * event_keys[:, None]).sum(dim=-1)
        scores = scores / math.sqrt(self.head_dim)

        flat_width = query_count * self.num_heads
        flat_scores = scores.reshape(-1, flat_width)
        maxima = scores.new_full(
            (total_groups, flat_width), torch.finfo(scores.dtype).min
        )
        if group_rows.numel() > 0:
            maxima.scatter_reduce_(
                0,
                group_rows[:, None].expand(-1, flat_width),
                flat_scores,
                reduce="amax",
                include_self=True,
            )
        weights = torch.exp(flat_scores - maxima[group_rows])
        totals = scores.new_zeros(total_groups, flat_width)
        totals.index_add_(0, group_rows, weights)
        weights = weights / totals[group_rows].clamp_min(
            torch.finfo(scores.dtype).eps
        )
        weights = weights.view(-1, query_count, self.num_heads)
        weighted_values = weights[..., None] * event_values[:, None]
        aggregate = scores.new_zeros(
            total_groups, query_count, self.num_heads, self.head_dim
        )
        aggregate.index_add_(0, group_rows, weighted_values)
        return out_proj(aggregate.reshape(total_groups, query_count, self.hidden_dim))

    def _events_attend_latents(self, events, latents, group_rows):
        event_queries = self._split_heads(self.event_q(events))
        latent_keys = self._split_heads(self.event_k(latents))[group_rows]
        latent_values = self._split_heads(self.event_v(latents))[group_rows]
        scores = (event_queries[:, None] * latent_keys).sum(dim=-1)
        scores = scores / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=1)
        aggregate = (weights[..., None] * latent_values).sum(dim=1)
        return self.event_out(aggregate.reshape(-1, self.hidden_dim))

    def forward(self, hidden_states, var, time, mask, time_group_eps=1e-6):
        layout = _time_group_layout(time, mask, time_group_eps=time_group_eps)
        batch_size = hidden_states.size(0)
        max_groups = layout["max_groups"]
        total_groups = batch_size * max_groups
        group_rows = layout["flat_group_rows"]
        valid_events = self.event_input(
            torch.cat(
                [hidden_states[mask], self.variable_embedding(var)[mask]], dim=-1
            )
        )

        inducing = self.inducing_points.unsqueeze(0).expand(total_groups, -1, -1)
        induced_update = self._group_queries_attend_events(
            inducing,
            valid_events,
            group_rows,
            self.induce_q,
            self.induce_k,
            self.induce_v,
            self.induce_out,
        )
        induced = self.induce_norm1(inducing + induced_update)
        induced = self.induce_norm2(induced + self.induce_ff(induced))

        enriched_update = self._events_attend_latents(
            valid_events, induced, group_rows
        )
        enriched = self.event_norm1(valid_events + enriched_update)
        enriched = self.event_norm2(enriched + self.event_ff(enriched))

        seed = self.pool_seed.unsqueeze(0).expand(total_groups, -1, -1)
        pooled_update = self._group_queries_attend_events(
            seed,
            enriched,
            group_rows,
            self.pool_q,
            self.pool_k,
            self.pool_v,
            self.pool_out,
        )
        pooled = self.pool_norm1(seed + pooled_update)
        pooled = self.pool_norm2(pooled + self.pool_ff(pooled))
        group_states = pooled[:, 0].view(batch_size, max_groups, self.hidden_dim)
        group_states = group_states * layout["group_mask"].unsqueeze(-1).to(
            group_states.dtype
        )
        layout["group_states"] = group_states
        layout.pop("flat_group_rows")
        layout.pop("max_groups")
        return layout


class VariableInteraction(nn.Module):
    """Scan-compatible variable interaction over fixed variable tokens."""

    def __init__(
        self,
        hidden_dim,
        dropout=0.1,
        mode="none",
        num_vars=None,
    ):
        super().__init__()
        self.mode = mode
        self.num_vars = num_vars
        if mode == "none":
            self.attn = None
            self.norm = nn.Identity()
            self.event_fuse = nn.Identity()
        elif mode == "attention":
            num_heads = 4 if hidden_dim % 4 == 0 else 1
            self.attn = nn.MultiheadAttention(
                hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.norm = nn.LayerNorm(hidden_dim)
            self.event_fuse = nn.Linear(hidden_dim * 2, hidden_dim)
        else:
            raise ValueError(f"Unknown variable interaction mode: {mode}")

    def _gather_event_context(self, interacted_vars, var, mask):
        gather_index = var.unsqueeze(-1).expand(-1, -1, interacted_vars.size(-1))
        event_context = torch.gather(interacted_vars, dim=1, index=gather_index)
        return event_context * mask.unsqueeze(-1).to(event_context.dtype)

    def _fuse_event_context(self, local_events, event_context):
        return self.event_fuse(torch.cat([local_events, event_context], dim=-1))

    def forward(self, local_events, var_states, var, mask, time=None):
        if self.mode == "none":
            return local_events, var_states

        if self.mode == "attention":
            attn_out, _ = self.attn(var_states, var_states, var_states, need_weights=False)
            interacted_vars = self.norm(var_states + attn_out)
        event_context = self._gather_event_context(interacted_vars, var, mask)
        local_events = self._fuse_event_context(local_events, event_context)
        return local_events, interacted_vars


class ActiveCTMambaClassifierBase(CTSelectiveBackbone):
    """Shared flat CT-Mamba classifier base for the active standard model."""

    def __init__(
        self,
        *args,
        var_interaction="none",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.var_interaction = VariableInteraction(
            self.hidden_dim,
            dropout=kwargs.get("dropout", 0.1),
            mode=var_interaction,
            num_vars=self.num_vars,
        )

    def forward(
        self,
        value,
        var,
        time,
        dt_global,
        dt_var,
        mask,
        static,
    ):
        encoded = self._encode_events(value, var, time, dt_global, dt_var)

        if self.use_var_memory:
            local_events, var_states = self._variable_scan(encoded, var, dt_var, mask)
            local_events, var_states = self.var_interaction(
                local_events, var_states, var, mask, time=time
            )
        else:
            local_events = encoded
            var_states = encoded.masked_fill(~mask.unsqueeze(-1), 0.0).sum(dim=1)
            var_states = var_states.unsqueeze(1)

        global_input = self.event_fuse(torch.cat([encoded, local_events], dim=-1))
        global_states = self._global_scan(global_input, dt_global, mask)
        event_states = self.event_norm(global_states + local_events)

        if self.use_time_pooling:
            pool_inputs = torch.cat(
                [
                    event_states,
                    self._time_features(time, dt_global, dt_var),
                ],
                dim=-1,
            )
            scores = self.pool_score(pool_inputs).squeeze(-1)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, dim=1)
            pooled = torch.sum(event_states * weights.unsqueeze(-1), dim=1)
        else:
            mask_float = mask.float().unsqueeze(-1)
            pooled = (event_states * mask_float).sum(dim=1) / mask_float.sum(
                dim=1
            ).clamp_min(1.0)

        valid_last = mask.long().sum(dim=1).sub(1).clamp_min(0)
        batch_ids = torch.arange(value.size(0), device=value.device)
        global_final = global_states[batch_ids, valid_last]
        var_summary = var_states.mean(dim=1)
        static_repr = self.static_proj(static)
        final = torch.cat(
            [pooled, self.global_norm(global_final), var_summary + static_repr], dim=-1
        )
        return self.classifier(final).squeeze(-1)


class StandardCTMambaScanBlock(nn.Module):
    """Mamba-style CT selective scan with learned A/B/C/D parameters.

    The effective step size is generated jointly from event content and the
    real observation gap, so real time still controls state evolution without
    fixing the state-space parameters to A=-1, B=C=1.
    """

    def __init__(
        self,
        hidden_dim,
        d_state=16,
        dropout=0.1,
        use_ct_decay=True,
        delta_min=FUSED_SCAN_MIN_DELTA,
        delta_max=5.0,
        delta_init=0.1,
        u_bound=1.0,
        bc_bound=1.0,
        num_vars=None,
        local_clock_mode="additive",
        local_clock_anchors=None,
        use_obs_rate=False,
        scan_delta_mode="continuous_time",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.d_state = d_state
        self.use_ct_decay = use_ct_decay
        self.delta_min = delta_min
        self.delta_max = delta_max
        self.u_bound = u_bound
        self.bc_bound = bc_bound
        self.local_clock_mode = local_clock_mode
        self.use_obs_rate = use_obs_rate
        if scan_delta_mode not in {"continuous_time", "content_only"}:
            raise ValueError(f"Unknown scan_delta_mode: {scan_delta_mode}")
        self.scan_delta_mode = scan_delta_mode

        self.param_norm = nn.LayerNorm(hidden_dim)
        self.u_proj = nn.Linear(hidden_dim, hidden_dim)
        self.delta_content_proj = nn.Linear(hidden_dim, hidden_dim)
        self.delta_time_proj = nn.Linear(1, hidden_dim)
        self.delta_bias = nn.Parameter(
            torch.full((hidden_dim,), inverse_softplus_scalar(delta_init))
        )
        self.B_proj = nn.Linear(hidden_dim, d_state)
        self.C_proj = nn.Linear(hidden_dim, d_state)
        self.D = nn.Parameter(torch.ones(hidden_dim))
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

        if local_clock_mode == "additive":
            self.clock_rate_proj = None
            self.clock_logits = None
            self.register_buffer("clock_anchors", torch.empty(0), persistent=True)
        elif local_clock_mode == "fixed_log":
            self.clock_logits = None
            self.register_buffer("clock_anchors", torch.empty(0), persistent=True)
            self.clock_rate_proj = nn.Linear(hidden_dim, hidden_dim)
        elif local_clock_mode in {"variable_multiscale", "shared_multiscale"}:
            if num_vars is None and local_clock_mode == "variable_multiscale":
                raise ValueError("num_vars is required for variable_multiscale local clock")
            if local_clock_anchors is None:
                raise ValueError(f"local_clock_anchors is required for {local_clock_mode} local clock")
            anchors = torch.as_tensor(local_clock_anchors, dtype=torch.float32).clamp_min(
                FUSED_SCAN_MIN_DELTA
            )
            if anchors.ndim != 1 or anchors.numel() == 0:
                raise ValueError("local_clock_anchors must be a non-empty 1D tensor")
            self.register_buffer("clock_anchors", anchors, persistent=True)
            clock_rows = num_vars if local_clock_mode == "variable_multiscale" else 1
            self.clock_logits = nn.Parameter(torch.zeros(clock_rows, anchors.numel()))
            self.clock_rate_proj = nn.Linear(hidden_dim, hidden_dim)
        else:
            raise ValueError(f"Unknown local_clock_mode: {local_clock_mode}")

        self.obs_rate_proj = None
        if use_obs_rate:
            if self.clock_anchors.numel() == 0:
                raise ValueError("use_obs_rate requires multiscale local clock anchors")
            self.obs_rate_proj = nn.Linear(self.clock_anchors.numel(), hidden_dim)

        state_rates = torch.linspace(0.1, 1.0, d_state, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(state_rates).repeat(hidden_dim, 1))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.u_proj.weight)
        nn.init.zeros_(self.u_proj.bias)
        nn.init.normal_(self.delta_content_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.delta_content_proj.bias)
        nn.init.normal_(self.delta_time_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.delta_time_proj.bias)
        nn.init.xavier_uniform_(self.B_proj.weight, gain=0.1)
        nn.init.zeros_(self.B_proj.bias)
        nn.init.xavier_uniform_(self.C_proj.weight, gain=0.1)
        nn.init.zeros_(self.C_proj.bias)
        if self.clock_rate_proj is not None:
            nn.init.normal_(self.clock_rate_proj.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.clock_rate_proj.bias)
        if self.obs_rate_proj is not None:
            # The ObsRate path is an identity-preserving residual at initialization.
            nn.init.zeros_(self.obs_rate_proj.weight)
            nn.init.zeros_(self.obs_rate_proj.bias)

    def _base_delta_from_content(self, scan_inputs):
        base_logits = self.delta_content_proj(scan_inputs)
        return F.softplus(base_logits + self.delta_bias.view(1, 1, -1))

    def _delta_from_fixed_log_clock(self, scan_inputs, delta_t):
        base_delta = self._base_delta_from_content(scan_inputs)
        if not self.use_ct_decay:
            return base_delta

        clock = torch.log1p(delta_t.clamp_min(0.0))
        rate = F.softplus(self.clock_rate_proj(scan_inputs))
        return base_delta + rate * clock.unsqueeze(-1)

    def _strict_history_observation_intensity(self, event_time, mask, time_eps=1e-6):
        """Return log-intensity from observations strictly before each event.

        Events sharing a timestamp read the same pre-update state, avoiding an
        artificial dependency on their order inside a simultaneous group.
        """
        if self.clock_anchors.numel() == 0:
            raise ValueError("Observation intensity requires multiscale clock anchors")

        rows, seq_len = event_time.shape
        anchors = self.clock_anchors.to(device=event_time.device, dtype=event_time.dtype)
        state = event_time.new_zeros(rows, anchors.numel())
        group_pre = event_time.new_zeros(rows, anchors.numel())
        group_count = event_time.new_zeros(rows)
        last_group_time = event_time.new_zeros(rows)
        seen_group = torch.zeros(rows, dtype=torch.bool, device=event_time.device)
        output = event_time.new_zeros(rows, seq_len, anchors.numel())

        for step in range(seq_len):
            valid = mask[:, step]
            previous_same = torch.zeros_like(valid)
            if step > 0:
                previous_same = (
                    valid
                    & mask[:, step - 1]
                    & ((event_time[:, step] - event_time[:, step - 1]).abs() <= time_eps)
                )
            group_start = valid & ~previous_same

            elapsed = (event_time[:, step] - last_group_time).clamp_min(0.0)
            decayed = state * torch.exp(-elapsed.unsqueeze(-1) / anchors.unsqueeze(0))
            next_pre = torch.where(seen_group.unsqueeze(-1), decayed, state)
            group_pre = torch.where(group_start.unsqueeze(-1), next_pre, group_pre)
            group_count = torch.where(
                group_start,
                torch.ones_like(group_count),
                group_count + (valid & previous_same).to(group_count.dtype),
            )
            output[:, step] = torch.where(
                valid.unsqueeze(-1), torch.log1p(group_pre), output[:, step]
            )

            next_same = torch.zeros_like(valid)
            if step + 1 < seq_len:
                next_same = (
                    valid
                    & mask[:, step + 1]
                    & ((event_time[:, step + 1] - event_time[:, step]).abs() <= time_eps)
                )
            group_end = valid & ~next_same
            state = torch.where(group_end.unsqueeze(-1), group_pre + group_count.unsqueeze(-1), state)
            last_group_time = torch.where(group_end, event_time[:, step], last_group_time)
            seen_group = seen_group | group_end
        return output

    def _delta_from_multiscale_clock(self, scan_inputs, delta_t, var_ids, obs_intensity=None):
        if self.local_clock_mode == "variable_multiscale" and var_ids is None:
            raise ValueError("var_ids must be provided for variable_multiscale local clock")

        base_delta = self._base_delta_from_content(scan_inputs)
        if not self.use_ct_decay:
            return base_delta

        anchors = self.clock_anchors.to(device=delta_t.device, dtype=delta_t.dtype)
        basis = torch.log1p(
            delta_t.clamp_min(0.0).unsqueeze(-1) / anchors.view(1, 1, -1)
        )
        if self.local_clock_mode == "shared_multiscale":
            alpha = F.softmax(self.clock_logits[0].to(delta_t.dtype), dim=-1)
            alpha = alpha.view(1, 1, -1)
        else:
            alpha = F.softmax(self.clock_logits[var_ids].to(delta_t.dtype), dim=-1).unsqueeze(1)
        clock = torch.sum(basis * alpha, dim=-1)
        rate_logits = self.clock_rate_proj(scan_inputs)
        if obs_intensity is not None:
            rate_logits = rate_logits + self.obs_rate_proj(obs_intensity)
        rate = F.softplus(rate_logits)
        return base_delta + rate * clock.unsqueeze(-1)

    def forward(self, inputs, delta_t, mask, var_ids=None, event_time=None):
        _require_selective_scan()

        active = mask.unsqueeze(-1).to(inputs.dtype)
        scan_inputs = self.param_norm(inputs)
        obs_intensity = None
        if self.use_obs_rate and self.scan_delta_mode == "continuous_time":
            if event_time is None:
                raise ValueError("event_time is required when use_obs_rate=True")
            obs_intensity = self._strict_history_observation_intensity(event_time, mask)
        if self.scan_delta_mode == "content_only":
            delta = self._base_delta_from_content(scan_inputs)
        elif self.local_clock_mode == "fixed_log":
            delta = self._delta_from_fixed_log_clock(scan_inputs, delta_t)
        elif self.local_clock_mode in {"variable_multiscale", "shared_multiscale"}:
            delta = self._delta_from_multiscale_clock(
                scan_inputs,
                delta_t,
                var_ids,
                obs_intensity=obs_intensity,
            )
        else:
            time_feature = torch.log1p(delta_t.clamp_min(0.0)).unsqueeze(-1)
            delta_logits = self.delta_content_proj(scan_inputs)
            if self.use_ct_decay:
                delta_logits = delta_logits + self.delta_time_proj(time_feature)
            delta = F.softplus(delta_logits + self.delta_bias.view(1, 1, -1))
        delta = delta.clamp(min=self.delta_min, max=self.delta_max)
        delta = torch.where(
            mask.unsqueeze(-1),
            delta,
            delta.new_full(delta.shape, self.delta_min),
        )
        u = torch.tanh(self.u_proj(scan_inputs)) * self.u_bound * active
        B = torch.tanh(self.B_proj(scan_inputs)) * self.bc_bound * active
        C = torch.tanh(self.C_proj(scan_inputs)) * self.bc_bound * active

        # selective_scan_fn expects u/delta as (B, H, L), A as (H, N), and
        # input-dependent B/C as (B, N, L), matching standard Mamba layout.
        states = selective_scan_fn(
            u.transpose(1, 2).contiguous().float(),
            delta.transpose(1, 2).contiguous().float(),
            -torch.exp(self.A_log.float()),
            B.transpose(1, 2).contiguous().float(),
            C.transpose(1, 2).contiguous().float(),
            D=torch.tanh(self.D.float()),
            z=None,
            delta_bias=None,
            delta_softplus=False,
            return_last_state=False,
        )
        outputs = states.transpose(1, 2).to(inputs.dtype).contiguous()
        outputs = self.out_proj(outputs) * active
        return outputs


class OfficialMambaScanBlock(nn.Module):
    """Adapter exposing the official Mamba v1 block through the scan interface."""

    def __init__(
        self,
        hidden_dim,
        d_state=16,
        d_conv=4,
        expand=2,
        **_,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.mamba = _official_mamba_class()(
            d_model=hidden_dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            use_fast_path=False,
        )

    def forward(
        self,
        inputs,
        delta_t,
        mask,
        var_ids=None,
        event_time=None,
    ):
        del delta_t, var_ids, event_time
        valid = mask.unsqueeze(-1).to(inputs.dtype)
        outputs = self.mamba((inputs * valid).contiguous())
        return outputs * valid


def _build_scan_block(scan_backend, hidden_dim, **kwargs):
    if scan_backend == "ct_mamba":
        return StandardCTMambaScanBlock(hidden_dim, **kwargs)
    if scan_backend == "mamba_ssm":
        return OfficialMambaScanBlock(hidden_dim, **kwargs)
    raise ValueError(f"Unknown scan_backend: {scan_backend}")


class InterleavedCTMambaBlock(nn.Module):
    """One residual local-global CT-Mamba layer for deep coupled dynamics."""

    def __init__(
        self,
        hidden_dim,
        num_vars,
        d_state=16,
        dropout=0.1,
        use_ct_decay=True,
        attention_mode="none",
        time_group_global=False,
        time_group_eps=1e-6,
        time_group_aggregation="mean",
        global_scan_mode="event_only",
        enable_group_auxiliary=False,
        group_writeback_mode="existing",
        group_encoder_mode="full",
        time_set_encoder_mode="deepsets",
        time_set_inducing_points=4,
        local_clock_mode="additive",
        local_clock_anchors=None,
        local_dt_mode="original",
        constant_local_dt=1.0,
        use_obs_rate=False,
        use_gated_fusion=False,
        representation_flow="legacy",
        scan_ablation_mode="full",
        scan_delta_mode="continuous_time",
        scan_backend="ct_mamba",
        time_information="full",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_vars = num_vars
        self.attention_mode = attention_mode
        global_scan_mode = _canonical_global_scan_mode(global_scan_mode)
        if time_group_global:
            if global_scan_mode != "event_only":
                raise ValueError(
                    "time_group_global is a legacy group_only alias and cannot be combined "
                    "with an explicit global_scan_mode"
                )
            global_scan_mode = "group_only"
        if global_scan_mode not in {
            "event_only",
            "group_only",
            STRICT_GROUP_ONLY_SCAN_MODE,
            TIME_SYNCHRONOUS_SET_SCAN_MODE,
            *DUAL_PATH_SCAN_MODES,
        }:
            raise ValueError(f"Unknown global_scan_mode: {global_scan_mode}")
        self.global_scan_mode = global_scan_mode
        self.time_group_global = global_scan_mode == "group_only"
        group_auxiliary_requested = (
            global_scan_mode == STRICT_GROUP_ONLY_SCAN_MODE
            or enable_group_auxiliary
        )
        self.enable_group_auxiliary = (
            scan_ablation_mode != "no_global_scan"
            and global_scan_mode in {
                STRICT_GROUP_ONLY_SCAN_MODE,
                *DUAL_PATH_SCAN_MODES,
            }
            and group_auxiliary_requested
        )
        if group_writeback_mode not in GROUP_WRITEBACK_MODES:
            raise ValueError(f"Unknown group_writeback_mode: {group_writeback_mode}")
        if (
            group_writeback_mode != "existing"
            and global_scan_mode != "dual_path_all_groups"
        ):
            raise ValueError(
                "size-prior group writeback requires global_scan_mode=dual_path_all_groups"
            )
        self.group_writeback_mode = group_writeback_mode
        if group_encoder_mode not in {
            "mean", "attention", "mean_max_count", "full", "deepsets"
        }:
            raise ValueError(f"Unknown group_encoder_mode: {group_encoder_mode}")
        self.group_encoder_mode = group_encoder_mode
        if time_set_encoder_mode not in {
            "deepsets", "composite_full", "induced_set"
        }:
            raise ValueError(
                f"Unknown time_set_encoder_mode: {time_set_encoder_mode}"
            )
        self.time_set_encoder_mode = time_set_encoder_mode
        self.time_set_inducing_points = int(time_set_inducing_points)
        self.time_group_eps = time_group_eps
        self.time_group_aggregation = time_group_aggregation
        self.local_dt_mode = local_dt_mode
        self.constant_local_dt = constant_local_dt
        self.use_gated_fusion = use_gated_fusion
        if representation_flow not in REPRESENTATION_FLOWS:
            raise ValueError(f"Unknown representation_flow: {representation_flow}")
        self.representation_flow = representation_flow
        if scan_backend not in {"ct_mamba", "mamba_ssm"}:
            raise ValueError(f"Unknown scan_backend: {scan_backend}")
        if time_information not in {"full", "intervals_off", "order_only"}:
            raise ValueError(f"Unknown time_information: {time_information}")
        if time_information == "order_only" and global_scan_mode != "event_only":
            raise ValueError(
                "time_information=order_only cannot use timestamp-derived group paths"
            )
        self.scan_backend = scan_backend
        self.time_information = time_information
        if scan_ablation_mode not in {"full", "no_variable_scan", "no_global_scan"}:
            raise ValueError(f"Unknown scan_ablation_mode: {scan_ablation_mode}")
        self.scan_ablation_mode = scan_ablation_mode
        if local_dt_mode not in {"original", "constant", "shuffled"}:
            raise ValueError(f"Unknown local_dt_mode: {local_dt_mode}")
        if time_group_aggregation not in {"mean", "set_attention"}:
            raise ValueError(
                f"Unknown time_group_aggregation: {time_group_aggregation}"
            )
        self.local_norm = nn.LayerNorm(hidden_dim)
        self.global_norm = nn.LayerNorm(hidden_dim)
        self.local_scan = _build_scan_block(
            scan_backend,
            hidden_dim,
            d_state=d_state,
            dropout=dropout,
            use_ct_decay=use_ct_decay,
            num_vars=num_vars,
            local_clock_mode=local_clock_mode,
            local_clock_anchors=local_clock_anchors,
            use_obs_rate=use_obs_rate,
            scan_delta_mode=scan_delta_mode,
        )
        self.global_scan = None
        if (
            scan_ablation_mode != "no_global_scan"
            and global_scan_mode != STRICT_GROUP_ONLY_SCAN_MODE
        ):
            self.global_scan = _build_scan_block(
                scan_backend,
                hidden_dim,
                d_state=d_state,
                dropout=dropout,
                use_ct_decay=use_ct_decay,
                scan_delta_mode=scan_delta_mode,
            )
        self.time_group_pooler = None
        if time_group_aggregation == "set_attention":
            self.time_group_pooler = VariableAwareTimeGroupPooler(hidden_dim, num_vars)
        self.time_set_encoder = None
        self.time_set_writeback_gate = None
        self.time_set_writeback_out = None
        if global_scan_mode == TIME_SYNCHRONOUS_SET_SCAN_MODE:
            if time_set_encoder_mode == "deepsets":
                self.time_set_encoder = TimeSynchronousSetEncoder(
                    hidden_dim, num_vars
                )
            elif time_set_encoder_mode == "composite_full":
                self.time_set_encoder = CompositeTimeGroupEncoder(
                    hidden_dim, num_vars, mode="full"
                )
            else:
                self.time_set_encoder = InducedTimeGroupSetEncoder(
                    hidden_dim,
                    num_vars,
                    num_inducing_points=self.time_set_inducing_points,
                )
            self.time_set_writeback_gate = nn.Linear(hidden_dim * 3, hidden_dim)
            self.time_set_writeback_out = nn.Linear(hidden_dim, hidden_dim)
        self.dual_group_encoder = None
        self.group_global_scan = None
        self.group_context_gate = None
        self.group_context_enhanced_gate = None
        self.group_context_event_norm = None
        self.group_context_group_norm = None
        self.group_context_out = None
        self.unified_global_gate = None
        self.unified_group_projection = None
        self.cross_resolution_event_norm = None
        self.cross_resolution_group_norm = None
        self.cross_resolution_adapter = None
        self.single_global_group_projection = None
        self.single_global_fusion = None
        self.group_size_slope_raw = None
        self.group_size_bias = None
        self.last_group_writeback_stats = {}
        if self.enable_group_auxiliary:
            self.dual_group_encoder = (
                TimeSynchronousSetEncoder(hidden_dim, num_vars)
                if group_encoder_mode == "deepsets"
                else CompositeTimeGroupEncoder(
                    hidden_dim, num_vars, mode=group_encoder_mode
                )
            )
            self.group_global_scan = _build_scan_block(
                scan_backend,
                hidden_dim,
                d_state=d_state,
                dropout=dropout,
                use_ct_decay=use_ct_decay,
                scan_delta_mode=scan_delta_mode,
            )
            if representation_flow == "unified_global":
                if group_writeback_mode != "existing":
                    raise ValueError(
                        "unified_global representation requires group_writeback_mode=existing"
                    )
                self.unified_global_gate = nn.Linear(hidden_dim * 3, hidden_dim * 2)
                self.unified_group_projection = nn.Linear(hidden_dim, hidden_dim)
                nn.init.zeros_(self.unified_global_gate.weight)
                nn.init.zeros_(self.unified_global_gate.bias)
                # A near-zero identity keeps the initial carrier event-dominant
                # without blocking first-step gradients into the group scan.
                with torch.no_grad():
                    self.unified_group_projection.weight.copy_(
                        torch.eye(hidden_dim) * 1e-3
                    )
                nn.init.zeros_(self.unified_group_projection.bias)
            elif representation_flow == "cross_resolution_adapter":
                self.cross_resolution_event_norm = nn.LayerNorm(hidden_dim)
                self.cross_resolution_group_norm = nn.LayerNorm(hidden_dim)
                self.cross_resolution_adapter = nn.Sequential(
                    nn.Linear(hidden_dim * 4, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                with torch.no_grad():
                    self.cross_resolution_adapter[-1].weight.copy_(
                        torch.eye(hidden_dim) * 1e-3
                    )
                nn.init.zeros_(self.cross_resolution_adapter[-1].bias)
            elif representation_flow == "single_global_projection":
                self.single_global_group_projection = nn.Linear(
                    hidden_dim, hidden_dim
                )
                self.single_global_fusion = nn.Linear(hidden_dim * 3, hidden_dim)
                with torch.no_grad():
                    self.single_global_group_projection.weight.copy_(
                        torch.eye(hidden_dim)
                    )
                    self.single_global_fusion.weight.zero_()
                    self.single_global_fusion.weight[:, :hidden_dim].copy_(
                        torch.eye(hidden_dim)
                    )
                    self.single_global_fusion.weight[
                        :, hidden_dim : hidden_dim * 2
                    ].copy_(torch.eye(hidden_dim) * 1e-3)
                nn.init.zeros_(self.single_global_group_projection.bias)
                nn.init.zeros_(self.single_global_fusion.bias)
            elif group_writeback_mode == "size_prior_enhanced_gate":
                self.group_context_event_norm = nn.LayerNorm(hidden_dim)
                self.group_context_group_norm = nn.LayerNorm(hidden_dim)
                self.group_context_enhanced_gate = nn.Sequential(
                    nn.Linear(hidden_dim * 4 + 1, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
            else:
                self.group_context_gate = nn.Linear(hidden_dim * 3, hidden_dim)
            if group_writeback_mode != "existing":
                # sigmoid(logit(0.2) + softplus(raw_slope) * z) starts with a
                # weak singleton prior and a moderate monotone positive slope.
                self.group_size_slope_raw = nn.Parameter(
                    torch.tensor(inverse_softplus_scalar(1.0), dtype=torch.float32)
                )
                self.group_size_bias = nn.Parameter(
                    torch.tensor(math.log(0.2 / 0.8), dtype=torch.float32)
                )
            if representation_flow in {"legacy", "event_primary_corrective"}:
                self.group_context_out = nn.Linear(hidden_dim, hidden_dim)
                if representation_flow == "legacy":
                    # The canonical auxiliary branch starts as an exact zero residual.
                    nn.init.zeros_(self.group_context_out.weight)
                else:
                    # Stay close to the event-primary carrier without blocking
                    # first-step gradients into the group scan.
                    with torch.no_grad():
                        self.group_context_out.weight.copy_(
                            torch.eye(hidden_dim) * 1e-3
                        )
                nn.init.zeros_(self.group_context_out.bias)
        self.dropout = nn.Dropout(dropout)
        self.fusion_gate = None
        if use_gated_fusion:
            self.fusion_gate = nn.Linear(hidden_dim * 3, hidden_dim * 2)
            # q = 1 + tanh(a), so zero logits reproduce the residual baseline.
            nn.init.zeros_(self.fusion_gate.weight)
            nn.init.zeros_(self.fusion_gate.bias)
        if attention_mode == "none":
            self.var_attn = None
            self.var_attn_norm = nn.Identity()
        elif attention_mode == "variable":
            num_heads = 4 if hidden_dim % 4 == 0 else 1
            self.var_attn = nn.MultiheadAttention(
                hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.var_attn_norm = nn.LayerNorm(hidden_dim)
        else:
            raise ValueError(f"Unknown interleaved attention mode: {attention_mode}")

    def _transform_local_dt(self, dt_var, mask):
        if self.time_information != "full":
            return mask.to(dt_var.dtype)
        if self.local_dt_mode == "original":
            return dt_var

        transformed = dt_var.new_zeros(dt_var.shape)
        valid = mask.bool()
        if not valid.any():
            return transformed

        if self.local_dt_mode == "constant":
            transformed[valid] = float(self.constant_local_dt)
            return transformed

        values = dt_var[valid]
        if values.numel() > 1:
            values = torch.roll(values, shifts=1, dims=0)
        transformed[valid] = values
        return transformed

    def _transform_scan_dt(self, delta_t, mask):
        if self.time_information == "full":
            return delta_t
        return mask.to(delta_t.dtype)

    def _local_variable_scan(self, hidden_states, var, time, dt_var, mask):
        batch_size, seq_len, hidden_dim = hidden_states.shape
        local_dt = self._transform_local_dt(dt_var, mask)
        scan_time = time if self.time_information == "full" else torch.zeros_like(time)
        packed, packed_dt, packed_mask, scatter, packed_time = pack_variable_sequences(
            hidden_states,
            var,
            local_dt,
            mask,
            self.num_vars,
            time=scan_time,
        )
        packed_states = self.local_scan(
            packed,
            packed_dt,
            packed_mask,
            var_ids=scatter["row_var"],
            event_time=packed_time,
        )

        local_out = hidden_states.new_zeros(batch_size, seq_len, hidden_dim)
        if scatter["event_flat"].numel() > 0:
            local_out.view(-1, hidden_dim)[scatter["event_flat"]] = (
                packed_states.view(-1, hidden_dim)[scatter["packed_flat"]]
            )

        counts = scatter["counts"]
        final_pos = counts.clamp_min(1) - 1
        row_ids = torch.arange(counts.numel(), device=hidden_states.device)
        final_states = packed_states[row_ids, final_pos]
        final_states = final_states * (counts > 0).unsqueeze(-1).float()
        var_states = final_states.view(batch_size, self.num_vars, hidden_dim)
        var_seen = (counts > 0).view(batch_size, self.num_vars)
        return local_out, var_states, var_seen

    def _gated_residual_fusion(self, base_states, local_increment, global_increment):
        if self.fusion_gate is None:
            ones = torch.ones_like(base_states)
            return base_states + local_increment + global_increment, ones, ones
        gate_logits = self.fusion_gate(
            torch.cat([base_states, local_increment, global_increment], dim=-1)
        )
        local_logits, global_logits = torch.tanh(gate_logits).chunk(2, dim=-1)
        local_gate = 1.0 + local_logits
        global_gate = 1.0 + global_logits
        fused = base_states + local_gate * local_increment + global_gate * global_increment
        return fused, local_gate, global_gate

    def _unified_global_fusion(
        self,
        local_states,
        event_increment,
        group_increment,
        group_valid_mask,
        event_mask,
    ):
        """Fuse event and synchronous-group increments once over the local carrier."""

        if self.unified_global_gate is None:
            raise RuntimeError("unified global fusion is not enabled for this block")
        gate_logits = self.unified_global_gate(
            torch.cat([local_states, event_increment, group_increment], dim=-1)
        ).view(*local_states.shape, 2)
        branch_weights = 2.0 * torch.softmax(gate_logits, dim=-1)
        event_weight = branch_weights[..., 0]
        group_weight = branch_weights[..., 1]
        valid_group = group_valid_mask.unsqueeze(-1)
        event_weight = torch.where(
            valid_group, event_weight, torch.ones_like(event_weight)
        )
        group_weight = torch.where(
            valid_group, group_weight, torch.zeros_like(group_weight)
        )
        event_valid = event_mask.unsqueeze(-1).to(local_states.dtype)
        fused = (
            local_states
            + event_weight * event_increment
            + group_weight * group_increment
        ) * event_valid
        return fused, event_weight * event_valid, group_weight * event_valid

    def _variable_attention(self, hidden_states, var_states, var_seen, var, mask):
        if self.attention_mode == "none":
            return hidden_states, var_states

        key_padding_mask = ~var_seen
        all_masked = key_padding_mask.all(dim=1)
        if all_masked.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_masked, 0] = False

        attn_out, _ = self.var_attn(
            var_states,
            var_states,
            var_states,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        interacted_vars = self.var_attn_norm(var_states + self.dropout(attn_out))
        interacted_vars = torch.where(
            var_seen.unsqueeze(-1),
            interacted_vars,
            var_states,
        )

        gather_index = var.unsqueeze(-1).expand(-1, -1, interacted_vars.size(-1))
        event_context = torch.gather(interacted_vars, dim=1, index=gather_index)
        event_context = event_context * mask.unsqueeze(-1).to(event_context.dtype)
        hidden_states = hidden_states + self.dropout(event_context)
        return hidden_states, interacted_vars

    def _group_global_inputs(self, global_input, var, time, mask):
        if self.time_group_aggregation == "set_attention":
            return self.time_group_pooler(
                global_input,
                var,
                time,
                mask,
                time_group_eps=self.time_group_eps,
            )
        return group_events_by_time(
            global_input,
            time,
            mask,
            time_group_eps=self.time_group_eps,
        )

    def _global_time_group_scan(self, global_input, var, time, mask):
        # Global scan advances once per real timestamp; set pooling keeps the
        # simultaneous variable observations permutation-invariant.
        groups = self._group_global_inputs(global_input, var, time, mask)
        group_global_out = self.global_scan(
            groups["group_states"],
            self._transform_scan_dt(groups["group_dt"], groups["group_mask"]),
            groups["group_mask"],
        )
        gather_index = groups["event_group_index"].unsqueeze(-1).expand(
            -1, -1, group_global_out.size(-1)
        )
        event_global_out = torch.gather(group_global_out, dim=1, index=gather_index)
        return event_global_out * mask.unsqueeze(-1).to(event_global_out.dtype)

    def _time_synchronous_set_scan(self, global_input, local_states, var, time, mask):
        """Scan real timestamps once, then write group context back per event."""

        groups = self.time_set_encoder(
            global_input,
            var,
            time,
            mask,
            time_group_eps=self.time_group_eps,
        )
        group_global_states = self.global_scan(
            groups["group_states"],
            self._transform_scan_dt(groups["group_dt"], groups["group_mask"]),
            groups["group_mask"],
        )
        gather_index = groups["event_group_index"].unsqueeze(-1).expand(
            -1, -1, group_global_states.size(-1)
        )
        event_group_states = torch.gather(
            group_global_states, dim=1, index=gather_index
        )
        if hasattr(self.time_set_encoder, "variable_embedding"):
            variable_features = self.time_set_encoder.variable_embedding(var)
        else:
            variable_features = (
                self.time_set_encoder.attention_pool.variable_embedding(var)
            )
        gate = torch.sigmoid(
            self.time_set_writeback_gate(
                torch.cat(
                    [local_states, event_group_states, variable_features], dim=-1
                )
            )
        )
        context = self.time_set_writeback_out(gate * event_group_states)
        valid = mask.unsqueeze(-1).to(context.dtype)
        return event_group_states * valid, context * valid

    def _dual_path_group_inputs(self, global_input, var, time, mask):
        if self.dual_group_encoder is None:
            raise RuntimeError("dual-path group encoder is not enabled for this block")
        groups = self.dual_group_encoder(
            global_input,
            var,
            time,
            mask,
            time_group_eps=self.time_group_eps,
        )
        multi_event = _multi_event_group_layout(
            var,
            time,
            mask,
            self.num_vars,
            time_group_eps=self.time_group_eps,
        )
        groups.update(multi_event)
        if self.global_scan_mode in {
            "dual_path_multi_event_only",
            STRICT_GROUP_ONLY_SCAN_MODE,
        }:
            selected = _compact_selected_time_groups(groups, multi_event["multi_group_mask"])
            selected["multi_group_mask"] = multi_event["multi_group_mask"]
            selected["writeback_mask"] = multi_event["writeback_mask"]
            selected["unique_variable_counts"] = multi_event["unique_variable_counts"]
            return selected
        if self.global_scan_mode == "dual_path_writeback_masked":
            groups["writeback_mask"] = multi_event["writeback_mask"]
        else:
            groups["writeback_mask"] = mask
        return groups

    def _group_size_prior(self, unique_variable_counts, group_mask):
        """Build a monotone prior from distinct variables in each time group."""

        if self.group_size_slope_raw is None or self.group_size_bias is None:
            raise RuntimeError("group size prior is not enabled for this block")
        denominator = math.log(max(self.num_vars, 2))
        size_feature = torch.log(unique_variable_counts.clamp_min(1).to(torch.float32))
        size_feature = size_feature.to(dtype=self.group_size_bias.dtype) / denominator
        size_feature = size_feature * group_mask.to(size_feature.dtype)
        slope = F.softplus(self.group_size_slope_raw)
        prior = torch.sigmoid(self.group_size_bias + slope * size_feature)
        prior = prior * group_mask.to(prior.dtype)
        return size_feature, prior

    def _event_specific_group_context(
        self,
        local_states,
        event_global_states,
        var=None,
        group_global_states=None,
        event_group_index=None,
        writeback_mask=None,
        group_size_feature=None,
        group_size_prior=None,
    ):
        # Support the former five-argument helper contract for existing tests.
        if writeback_mask is None:
            writeback_mask = event_group_index
            event_group_index = group_global_states
            group_global_states = var
            var = event_global_states
            event_global_states = local_states
        if self.group_context_out is None:
            raise RuntimeError("dual-path group writeback is not enabled for this block")
        gather_index = event_group_index.unsqueeze(-1).expand(
            -1, -1, group_global_states.size(-1)
        )
        event_group_states = torch.gather(group_global_states, dim=1, index=gather_index)
        if hasattr(self.dual_group_encoder, "variable_embedding"):
            variable_features = self.dual_group_encoder.variable_embedding(var)
        else:
            variable_features = (
                self.dual_group_encoder.attention_pool.variable_embedding(var)
            )
        if self.group_writeback_mode == "size_prior_enhanced_gate":
            event_size_feature = torch.gather(
                group_size_feature,
                dim=1,
                index=event_group_index,
            ).unsqueeze(-1)
            normalized_event = self.group_context_event_norm(event_global_states)
            normalized_group = self.group_context_group_norm(event_group_states)
            gate_inputs = torch.cat(
                [
                    normalized_event,
                    normalized_group,
                    variable_features,
                    normalized_event * normalized_group,
                    event_size_feature,
                ],
                dim=-1,
            )
            gate = torch.sigmoid(self.group_context_enhanced_gate(gate_inputs))
        else:
            gate = torch.sigmoid(
                self.group_context_gate(
                    torch.cat([local_states, event_group_states, variable_features], dim=-1)
                )
            )
        context = self.group_context_out(gate * event_group_states)
        if group_size_prior is not None:
            event_prior = torch.gather(
                group_size_prior,
                dim=1,
                index=event_group_index,
            )
            context = context * event_prior.unsqueeze(-1)
        self._last_group_gate = gate
        return context * writeback_mask.unsqueeze(-1).to(context.dtype)

    def _record_group_writeback_stats(
        self,
        groups,
        group_size_prior,
        gate,
        context,
        global_increment,
        writeback_mask,
    ):
        if self.group_writeback_mode == "existing":
            self.last_group_writeback_stats = {}
            return

        def masked_mean(values, valid):
            if not valid.any():
                return 0.0
            return float(values[valid].detach().mean().item())

        group_mask = groups["group_mask"]
        unique_counts = groups["unique_variable_counts"]
        singleton = group_mask & (unique_counts == 1)
        multi = group_mask & (unique_counts >= 2)
        buckets = {
            "u1": singleton,
            "u2": group_mask & (unique_counts == 2),
            "u3": group_mask & (unique_counts == 3),
            "u4plus": group_mask & (unique_counts >= 4),
        }
        valid_events = writeback_mask
        group_norm = torch.linalg.vector_norm(context, dim=-1)
        event_norm = torch.linalg.vector_norm(global_increment, dim=-1)
        gate_values = gate[valid_events]
        stats = {
            "group_size_prior_singleton": masked_mean(group_size_prior, singleton),
            "group_size_prior_multi": masked_mean(group_size_prior, multi),
            "group_gate_mean": masked_mean(gate, valid_events),
            "group_gate_std": float(gate_values.detach().std(unbiased=False).item())
            if gate_values.numel()
            else 0.0,
            "group_residual_norm": masked_mean(group_norm, valid_events),
            "event_global_residual_norm": masked_mean(event_norm, valid_events),
        }
        for name, bucket in buckets.items():
            stats[f"group_size_prior_{name}"] = masked_mean(group_size_prior, bucket)
        stats["group_to_event_global_residual_norm_ratio"] = (
            stats["group_residual_norm"]
            / max(stats["event_global_residual_norm"], 1e-8)
        )
        self.last_group_writeback_stats = stats

    def _dual_path_group_context(
        self,
        global_input,
        local_states,
        event_global_states=None,
        var=None,
        time=None,
        mask=None,
        global_increment=None,
    ):
        # Keep the old helper call shape for existing direct unit tests.
        if mask is None:
            mask = time
            time = var
            var = event_global_states
            event_global_states = local_states
        groups, group_global_states, _ = self._dual_path_group_features(
            global_input, var, time, mask
        )
        group_size_feature = group_size_prior = None
        if self.group_writeback_mode != "existing":
            group_size_feature, group_size_prior = self._group_size_prior(
                groups["unique_variable_counts"], groups["group_mask"]
            )
        context = self._event_specific_group_context(
            local_states,
            event_global_states,
            var,
            group_global_states,
            groups["event_group_index"],
            groups["writeback_mask"],
            group_size_feature,
            group_size_prior,
        )
        if group_size_prior is not None and global_increment is not None:
            self._record_group_writeback_stats(
                groups,
                group_size_prior,
                self._last_group_gate,
                context,
                global_increment,
                groups["writeback_mask"],
            )
        return context

    def _dual_path_group_features(self, global_input, var, time, mask):
        """Scan time groups and align each group state with its source events."""

        groups = self._dual_path_group_inputs(global_input, var, time, mask)
        group_global_states = self.group_global_scan(
            groups["group_states"],
            self._transform_scan_dt(groups["group_dt"], groups["group_mask"]),
            groups["group_mask"],
        )
        gather_index = groups["event_group_index"].unsqueeze(-1).expand(
            -1, -1, group_global_states.size(-1)
        )
        event_group_states = torch.gather(
            group_global_states, dim=1, index=gather_index
        )
        return groups, group_global_states, event_group_states

    def _group_variable_features(self, var):
        if hasattr(self.dual_group_encoder, "variable_embedding"):
            return self.dual_group_encoder.variable_embedding(var)
        return self.dual_group_encoder.attention_pool.variable_embedding(var)

    def _cross_resolution_context(
        self, event_states, event_group_states, var, writeback_mask
    ):
        normalized_event = self.cross_resolution_event_norm(event_states)
        normalized_group = self.cross_resolution_group_norm(event_group_states)
        adapter_input = torch.cat(
            [
                normalized_event,
                normalized_group,
                normalized_event * normalized_group,
                self._group_variable_features(var),
            ],
            dim=-1,
        )
        context = self.cross_resolution_adapter(adapter_input)
        return context * writeback_mask.unsqueeze(-1).to(context.dtype)

    def _single_global_increment(
        self, event_increment, event_group_states, writeback_mask
    ):
        group_increment = self.single_global_group_projection(event_group_states)
        group_increment = group_increment * writeback_mask.unsqueeze(-1).to(
            group_increment.dtype
        )
        return self.single_global_fusion(
            torch.cat(
                [
                    event_increment,
                    group_increment,
                    event_increment * group_increment,
                ],
                dim=-1,
            )
        )

    def forward(self, hidden_states, var, time, dt_var, dt_global, mask):
        base_states = hidden_states
        if self.scan_ablation_mode == "no_variable_scan":
            local_out = torch.zeros_like(hidden_states)
            var_states = torch.zeros(
                hidden_states.size(0), self.num_vars, self.hidden_dim,
                dtype=hidden_states.dtype, device=hidden_states.device,
            )
            var_seen = torch.zeros(
                hidden_states.size(0), self.num_vars,
                dtype=torch.bool, device=hidden_states.device,
            )
        else:
            local_input = self.local_norm(hidden_states)
            local_out, var_states, var_seen = self._local_variable_scan(
                local_input,
                var,
                time,
                dt_var,
                mask,
            )
        local_context = base_states + self.dropout(local_out)
        local_context, var_states = self._variable_attention(
            local_context,
            var_states,
            var_seen,
            var,
            mask,
        )

        # Global evolution sees the local update; fusion gates only branch increments.
        local_increment = local_context - base_states
        global_input = self.global_norm(local_context)
        if self.scan_ablation_mode == "no_global_scan":
            global_out = torch.zeros_like(local_context)
        elif self.global_scan_mode == "group_only":
            global_out = self._global_time_group_scan(global_input, var, time, mask)
        elif self.global_scan_mode == STRICT_GROUP_ONLY_SCAN_MODE:
            global_out = torch.zeros_like(local_context)
        elif self.global_scan_mode == TIME_SYNCHRONOUS_SET_SCAN_MODE:
            global_out, time_set_context = self._time_synchronous_set_scan(
                global_input, local_context, var, time, mask
            )
        else:
            global_out = self.global_scan(
                global_input,
                self._transform_scan_dt(dt_global, mask),
                mask,
            )
        global_increment = self.dropout(
            time_set_context
            if self.global_scan_mode == TIME_SYNCHRONOUS_SET_SCAN_MODE
            and self.scan_ablation_mode != "no_global_scan"
            else global_out
        )
        if (
            self.representation_flow == "unified_global"
            and self.enable_group_auxiliary
            and self.scan_ablation_mode != "no_global_scan"
        ):
            groups, _, event_group_states = self._dual_path_group_features(
                global_input, var, time, mask
            )
            group_increment = self.unified_group_projection(event_group_states)
            hidden_states, _, _ = self._unified_global_fusion(
                local_context,
                global_increment,
                group_increment,
                groups["writeback_mask"],
                mask,
            )
        elif (
            self.representation_flow in {
                "cross_resolution_adapter",
                "single_global_projection",
            }
            and self.enable_group_auxiliary
            and self.scan_ablation_mode != "no_global_scan"
        ):
            groups, _, event_group_states = self._dual_path_group_features(
                global_input, var, time, mask
            )
            event_states = local_context + global_increment
            if self.representation_flow == "cross_resolution_adapter":
                hidden_states = event_states + self._cross_resolution_context(
                    event_states,
                    event_group_states,
                    var,
                    groups["writeback_mask"],
                )
            else:
                hidden_states = local_context + self._single_global_increment(
                    global_increment,
                    event_group_states,
                    groups["writeback_mask"],
                )
            hidden_states = hidden_states * mask.unsqueeze(-1).to(hidden_states.dtype)
        else:
            hidden_states, _, _ = self._gated_residual_fusion(
                base_states,
                local_increment,
                global_increment,
            )
        if (
            self.representation_flow in {"legacy", "event_primary_corrective"}
            and self.enable_group_auxiliary
            and self.scan_ablation_mode != "no_global_scan"
        ):
            group_gate_states = (
                hidden_states
                if self.representation_flow == "event_primary_corrective"
                else local_context
            )
            hidden_states = hidden_states + self._dual_path_group_context(
                global_input,
                group_gate_states,
                hidden_states,
                var,
                time,
                mask,
                global_increment,
            )
        return hidden_states, global_out, var_states


class InterleavedCTMambaClassifier(ActiveCTMambaClassifierBase):
    """Deep interleaved local-global CT-Mamba classifier."""

    def __init__(
        self,
        *args,
        d_state=16,
        num_layers=3,
        interleaved_attention="none",
        time_group_global=False,
        time_group_eps=1e-6,
        time_group_aggregation="mean",
        global_scan_mode="event_only",
        dual_path_group_layers="last",
        group_writeback_mode="existing",
        group_encoder_mode="full",
        time_set_encoder_mode="deepsets",
        time_set_inducing_points=4,
        group_layer_ids=None,
        readout_mode="base",
        local_clock_mode="additive",
        local_clock_anchors=None,
        local_dt_mode="original",
        constant_local_dt=1.0,
        use_obs_rate=False,
        use_gated_fusion=False,
        representation_flow="legacy",
        scan_ablation_mode="full",
        scan_delta_mode="continuous_time",
        scan_backend="ct_mamba",
        time_information="full",
        **kwargs,
    ):
        kwargs.pop("var_interaction", None)
        super().__init__(
            *args,
            var_interaction="none",
            time_information=time_information,
            **kwargs,
        )
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if dual_path_group_layers not in {"last", "all"}:
            raise ValueError(
                f"Unknown dual_path_group_layers: {dual_path_group_layers}"
            )
        global_scan_mode = _canonical_global_scan_mode(global_scan_mode)
        if time_group_global:
            if global_scan_mode != "event_only":
                raise ValueError(
                    "time_group_global is a legacy group_only alias and cannot be combined "
                    "with an explicit global_scan_mode"
                )
            global_scan_mode = "group_only"
        if global_scan_mode not in {
            "event_only",
            "group_only",
            STRICT_GROUP_ONLY_SCAN_MODE,
            TIME_SYNCHRONOUS_SET_SCAN_MODE,
            *DUAL_PATH_SCAN_MODES,
        }:
            raise ValueError(f"Unknown global_scan_mode: {global_scan_mode}")
        if time_information == "order_only" and global_scan_mode != "event_only":
            raise ValueError(
                "time_information=order_only cannot use timestamp-derived group paths"
            )
        if scan_backend == "mamba_ssm" and use_obs_rate:
            raise ValueError("use_obs_rate is unavailable with scan_backend=mamba_ssm")
        if time_information != "full" and use_obs_rate:
            raise ValueError("use_obs_rate requires time_information=full")
        self.scan_backend = scan_backend
        self.time_information = time_information
        if group_writeback_mode not in GROUP_WRITEBACK_MODES:
            raise ValueError(f"Unknown group_writeback_mode: {group_writeback_mode}")
        if (
            group_writeback_mode != "existing"
            and global_scan_mode != "dual_path_all_groups"
        ):
            raise ValueError(
                "size-prior group writeback requires global_scan_mode=dual_path_all_groups"
            )
        if readout_mode not in {"base", "residual_risk"}:
            raise ValueError(f"Unknown readout_mode: {readout_mode}")
        if representation_flow not in REPRESENTATION_FLOWS:
            raise ValueError(f"Unknown representation_flow: {representation_flow}")
        if representation_flow == "unified_global" and readout_mode != "base":
            raise ValueError("unified_global representation requires readout_mode=base")
        self.global_scan_mode = global_scan_mode
        self.time_group_eps = time_group_eps
        if scan_ablation_mode not in {"full", "no_variable_scan", "no_global_scan"}:
            raise ValueError(f"Unknown scan_ablation_mode: {scan_ablation_mode}")
        self.scan_ablation_mode = scan_ablation_mode
        self.dual_path_group_layers = dual_path_group_layers
        self.group_writeback_mode = group_writeback_mode
        if group_encoder_mode not in {
            "mean", "attention", "mean_max_count", "full", "deepsets"
        }:
            raise ValueError(f"Unknown group_encoder_mode: {group_encoder_mode}")
        self.group_encoder_mode = group_encoder_mode
        if time_set_encoder_mode not in {
            "deepsets", "composite_full", "induced_set"
        }:
            raise ValueError(
                f"Unknown time_set_encoder_mode: {time_set_encoder_mode}"
            )
        self.time_set_encoder_mode = time_set_encoder_mode
        self.time_set_inducing_points = int(time_set_inducing_points)
        if global_scan_mode in DUAL_PATH_SCAN_MODES:
            self.group_layer_ids = _resolve_group_layer_ids(
                group_layer_ids, num_layers, dual_path_group_layers
            )
        else:
            if group_layer_ids not in (None, ""):
                raise ValueError("group_layer_ids requires a dual_path global_scan_mode")
            self.group_layer_ids = ()
        self.readout_mode = readout_mode
        self.representation_flow = representation_flow
        if hasattr(self, "local_scan"):
            del self.local_scan
        if hasattr(self, "global_scan"):
            del self.global_scan
        if hasattr(self, "var_interaction"):
            del self.var_interaction
        self.layers = nn.ModuleList(
            [
                InterleavedCTMambaBlock(
                    self.hidden_dim,
                    self.num_vars,
                    d_state=d_state,
                    dropout=kwargs.get("dropout", 0.1),
                    use_ct_decay=self.use_ct_decay,
                    attention_mode=interleaved_attention,
                    time_group_global=False,
                    time_group_eps=time_group_eps,
                    time_group_aggregation=time_group_aggregation,
                    global_scan_mode=(
                        global_scan_mode
                        if global_scan_mode == STRICT_GROUP_ONLY_SCAN_MODE
                        else
                        global_scan_mode
                        if global_scan_mode in DUAL_PATH_SCAN_MODES
                        and (layer_index + 1 in self.group_layer_ids)
                        else global_scan_mode
                        if global_scan_mode not in DUAL_PATH_SCAN_MODES
                        else "event_only"
                    ),
                    enable_group_auxiliary=(
                        global_scan_mode == STRICT_GROUP_ONLY_SCAN_MODE
                        or (
                            global_scan_mode in DUAL_PATH_SCAN_MODES
                            and (layer_index + 1 in self.group_layer_ids)
                        )
                    ),
                    group_writeback_mode=(
                        group_writeback_mode
                        if global_scan_mode in DUAL_PATH_SCAN_MODES
                        and (layer_index + 1 in self.group_layer_ids)
                        else "existing"
                    ),
                    group_encoder_mode=group_encoder_mode,
                    time_set_encoder_mode=time_set_encoder_mode,
                    time_set_inducing_points=time_set_inducing_points,
                    local_clock_mode=local_clock_mode,
                    local_clock_anchors=local_clock_anchors,
                    local_dt_mode=local_dt_mode,
                    constant_local_dt=constant_local_dt,
                    use_obs_rate=use_obs_rate,
                    use_gated_fusion=use_gated_fusion,
                    representation_flow=representation_flow,
                    scan_ablation_mode=scan_ablation_mode,
                    scan_delta_mode=scan_delta_mode,
                    scan_backend=scan_backend,
                    time_information=time_information,
                )
                for layer_index in range(num_layers)
            ]
        )
        self.risk_event_score = None
        self.risk_variable_score = None
        self.risk_classifier = None
        self.last_risk_readout_details = {}
        if representation_flow == "unified_global":
            self.classifier = nn.Sequential(
                nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(kwargs.get("dropout", 0.1)),
                nn.Linear(self.hidden_dim, 1),
            )
        if readout_mode == "residual_risk":
            risk_hidden_dim = max(self.hidden_dim // 2, 1)
            self.risk_event_score = nn.Sequential(
                nn.Linear(self.hidden_dim + 3, risk_hidden_dim),
                nn.GELU(),
                nn.Linear(risk_hidden_dim, 1),
            )
            self.risk_variable_score = nn.Sequential(
                nn.Linear(self.hidden_dim + self.var_emb.embedding_dim, risk_hidden_dim),
                nn.GELU(),
                nn.Linear(risk_hidden_dim, 1),
            )
            self.risk_classifier = nn.Sequential(
                nn.Linear(self.hidden_dim * 4, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(kwargs.get("dropout", 0.1)),
                nn.Linear(self.hidden_dim, 1),
            )
            nn.init.zeros_(self.risk_classifier[-1].weight)
            nn.init.zeros_(self.risk_classifier[-1].bias)

    def get_group_writeback_stats(self):
        """Return detached diagnostics from the last auxiliary group block."""

        for layer in reversed(self.layers):
            if layer.last_group_writeback_stats:
                return dict(layer.last_group_writeback_stats)
        return {}

    @staticmethod
    def _safe_masked_softmax(scores, valid_mask):
        """Softmax on valid entries only, with an all-padding zero fallback."""

        has_valid = valid_mask.any(dim=1, keepdim=True)
        masked_scores = scores.masked_fill(
            ~valid_mask, torch.finfo(scores.dtype).min
        )
        max_scores = masked_scores.max(dim=1, keepdim=True).values
        max_scores = torch.where(has_valid, max_scores, torch.zeros_like(max_scores))
        shifted = torch.where(valid_mask, scores - max_scores, torch.zeros_like(scores))
        weights = torch.exp(shifted) * valid_mask.to(scores.dtype)
        return weights / weights.sum(dim=1, keepdim=True).clamp_min(
            torch.finfo(scores.dtype).eps
        )

    def _risk_event_pool(self, event_states, time, dt_global, dt_var, mask):
        features = torch.cat(
            [
                event_states,
                self._time_features(time, dt_global, dt_var),
            ],
            dim=-1,
        )
        scores = self.risk_event_score(features).squeeze(-1)
        weights = self._safe_masked_softmax(scores, mask)
        return torch.sum(event_states * weights.unsqueeze(-1), dim=1), weights

    def _risk_variable_pool(self, var_states, seen_variables):
        batch_size = var_states.size(0)
        variable_features = self.var_emb.weight.unsqueeze(0).expand(
            batch_size, -1, -1
        )
        scores = self.risk_variable_score(
            torch.cat([var_states, variable_features], dim=-1)
        ).squeeze(-1)
        weights = self._safe_masked_softmax(scores, seen_variables)
        return torch.sum(var_states * weights.unsqueeze(-1), dim=1), weights

    def _seen_variable_mask(self, var, mask):
        seen_counts = torch.zeros(
            var.size(0), self.num_vars, dtype=torch.long, device=var.device
        )
        seen_counts.scatter_add_(1, var, mask.to(torch.long))
        return seen_counts > 0

    def _risk_residual_readout(
        self,
        event_states,
        var_states,
        global_final,
        static_repr,
        var,
        time,
        dt_global,
        dt_var,
        mask,
        base_logits,
    ):
        risk_event, event_weights = self._risk_event_pool(
            event_states, time, dt_global, dt_var, mask
        )
        seen_variables = self._seen_variable_mask(var, mask)
        risk_variables, variable_weights = self._risk_variable_pool(
            var_states, seen_variables
        )
        risk_input = torch.cat(
            [
                risk_event,
                risk_variables,
                self.global_norm(global_final),
                static_repr,
            ],
            dim=-1,
        )
        risk_logits = self.risk_classifier(risk_input).squeeze(-1)
        self.last_risk_readout_details = {
            "event_weights": event_weights.detach(),
            "variable_weights": variable_weights.detach(),
            "seen_variables": seen_variables.detach(),
            "risk_logits": risk_logits.detach(),
            "base_logits": base_logits.detach(),
        }
        return risk_logits

    def get_risk_readout_details(self):
        return dict(self.last_risk_readout_details)

    def forward(
        self,
        value,
        var,
        time,
        dt_global,
        dt_var,
        mask,
        static,
    ):
        model_dt_global = (
            broadcast_time_group_deltas(
                time, mask, time_group_eps=self.time_group_eps
            )
            if self.global_scan_mode == TIME_SYNCHRONOUS_SET_SCAN_MODE
            else dt_global
        )
        hidden_states = self._encode_events(
            value,
            var,
            time,
            model_dt_global,
            dt_var,
        )

        global_out = hidden_states.new_zeros(hidden_states.shape)
        var_states = hidden_states.new_zeros(
            hidden_states.size(0),
            self.num_vars,
            self.hidden_dim,
        )
        for layer in self.layers:
            hidden_states, global_out, var_states = layer(
                hidden_states,
                var,
                time,
                dt_var,
                model_dt_global,
                mask,
            )

        event_states = self.event_norm(hidden_states)
        if self.use_time_pooling:
            pool_inputs = torch.cat(
                [
                    event_states,
                    self._time_features(time, model_dt_global, dt_var),
                ],
                dim=-1,
            )
            scores = self.pool_score(pool_inputs).squeeze(-1)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, dim=1)
            pooled = torch.sum(event_states * weights.unsqueeze(-1), dim=1)
        else:
            mask_float = mask.float().unsqueeze(-1)
            pooled = (event_states * mask_float).sum(dim=1) / mask_float.sum(
                dim=1
            ).clamp_min(1.0)

        valid_last = mask.long().sum(dim=1).sub(1).clamp_min(0)
        batch_ids = torch.arange(value.size(0), device=value.device)
        global_final = global_out[batch_ids, valid_last]
        var_summary = var_states.mean(dim=1)
        static_repr = self.static_proj(static)
        if self.representation_flow == "unified_global":
            final = torch.cat([pooled, static_repr], dim=-1)
        else:
            final = torch.cat(
                [pooled, self.global_norm(global_final), var_summary + static_repr],
                dim=-1,
            )
        base_logits = self.classifier(final).squeeze(-1)
        if self.readout_mode == "base":
            self.last_risk_readout_details = {}
            return base_logits
        risk_logits = self._risk_residual_readout(
            event_states,
            var_states,
            global_final,
            static_repr,
            var,
            time,
            model_dt_global,
            dt_var,
            mask,
            base_logits,
        )
        return base_logits + risk_logits


class StandardCTMambaClassifier(ActiveCTMambaClassifierBase):
    """Flat local-global CT-Mamba classifier with learned A/B/C/D scan blocks."""

    def __init__(self, *args, d_state=16, **kwargs):
        super().__init__(*args, **kwargs)
        dropout = kwargs.get("dropout", 0.1)
        self.local_scan = StandardCTMambaScanBlock(
            self.hidden_dim,
            d_state=d_state,
            dropout=dropout,
            use_ct_decay=self.use_ct_decay,
        )
        self.global_scan = StandardCTMambaScanBlock(
            self.hidden_dim,
            d_state=d_state,
            dropout=dropout,
            use_ct_decay=self.use_ct_decay,
        )

    def _variable_scan(self, encoded, var, dt_var, mask):
        batch_size, seq_len, hidden_dim = encoded.shape
        packed, packed_dt, packed_mask, scatter = pack_variable_sequences(
            encoded, var, dt_var, mask, self.num_vars
        )
        packed_states = self.local_scan(packed, packed_dt, packed_mask)

        event_local = encoded.new_zeros(batch_size, seq_len, hidden_dim)
        if scatter["event_flat"].numel() > 0:
            event_local.view(-1, hidden_dim)[scatter["event_flat"]] = (
                packed_states.view(-1, hidden_dim)[scatter["packed_flat"]]
            )

        counts = scatter["counts"]
        final_pos = counts.clamp_min(1) - 1
        row_ids = torch.arange(counts.numel(), device=encoded.device)
        final_states = packed_states[row_ids, final_pos]
        final_states = final_states * (counts > 0).unsqueeze(-1).float()
        var_states = final_states.view(batch_size, self.num_vars, hidden_dim)
        return event_local, var_states

    def _global_scan(self, global_input, dt_global, mask):
        return self.global_scan(global_input, dt_global, mask)
