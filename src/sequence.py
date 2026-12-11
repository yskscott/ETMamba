import torch
from torch import nn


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
    batch_ids = torch.arange(batch_size, device=device).unsqueeze(1).expand(batch_size, seq_len)

    group_start = torch.zeros_like(mask)
    if seq_len > 0:
        group_start[:, 0] = mask[:, 0]
    if seq_len > 1:
        time_changed = (time[:, 1:] - time[:, :-1]).abs() > time_group_eps
        group_start[:, 1:] = mask[:, 1:] & ((~mask[:, :-1]) | time_changed)

    group_counts = group_start.long().sum(dim=1)
    max_groups = max(int(group_counts.max().item()), 1)
    event_group_index = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
    if seq_len > 0:
        event_group_index = (group_start.long().cumsum(dim=1) - 1).clamp_min(0)
        event_group_index = event_group_index * mask.long()

    group_ids = torch.arange(max_groups, device=device).unsqueeze(0)
    group_mask = group_ids < group_counts.unsqueeze(1)

    group_times_out = time.new_zeros(batch_size, max_groups)
    flat_start_rows = batch_ids[group_start] * max_groups + event_group_index[group_start]
    if flat_start_rows.numel() > 0:
        group_times_out.view(-1).index_copy_(0, flat_start_rows, time[group_start])

    group_dt = time.new_zeros(batch_size, max_groups)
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
        group_variable_pairs = layout["flat_group_rows"] * num_vars + var[mask].long()
        unique_pairs = torch.unique(group_variable_pairs)
        unique_group_rows = torch.div(unique_pairs, num_vars, rounding_mode="floor")
        unique_variable_counts.index_add_(
            0,
            unique_group_rows,
            torch.ones_like(unique_group_rows, dtype=torch.long),
        )
    unique_variable_counts = unique_variable_counts.view(time.size(0), layout["max_groups"])
    multi_group_mask = (unique_variable_counts >= 2) & layout["group_mask"]
    writeback_mask = (
        torch.gather(
            multi_group_mask,
            dim=1,
            index=layout["event_group_index"],
        )
        & mask
    )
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
    selected_index = (selected_group_mask.long().cumsum(dim=1) - 1).clamp_min(0)
    selected_index = selected_index * selected_group_mask.long()
    batch_ids = torch.arange(batch_size, device=device).unsqueeze(1).expand_as(selected_group_mask)
    flat_compact = (
        batch_ids[selected_group_mask] * max_selected + selected_index[selected_group_mask]
    )

    compact_states = groups["group_states"].new_zeros(batch_size * max_selected, hidden_dim)
    compact_times = groups["group_times"].new_zeros(batch_size * max_selected)
    if flat_compact.numel() > 0:
        compact_states.index_copy_(0, flat_compact, groups["group_states"][selected_group_mask])
        compact_times.index_copy_(0, flat_compact, groups["group_times"][selected_group_mask])
    compact_states = compact_states.view(batch_size, max_selected, hidden_dim)
    compact_times = compact_times.view(batch_size, max_selected)
    compact_group_ids = torch.arange(max_selected, device=device).unsqueeze(0)
    compact_mask = compact_group_ids < selected_counts.unsqueeze(1)
    compact_dt = compact_times.new_zeros(batch_size, max_selected)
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


class VariableAwareTimeGroupPooler(nn.Module):
    """Permutation-invariant, single-query pooling for simultaneous events."""

    def __init__(self, hidden_dim, num_vars):
        super().__init__()
        self.variable_embedding = nn.Embedding(num_vars, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.query = nn.Parameter(torch.empty(hidden_dim))
        self.output_norm = nn.LayerNorm(hidden_dim)
        nn.init.normal_(self.query, mean=0.0, std=hidden_dim**-0.5)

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

        group_states = self.output_norm(group_states.view(batch_size, max_groups, hidden_dim))
        group_states = group_states * layout["group_mask"].unsqueeze(-1).to(group_states.dtype)
        return group_states

    def forward(self, hidden_states, var, time, mask, time_group_eps=1e-6):
        layout = _time_group_layout(time, mask, time_group_eps=time_group_eps)
        layout["group_states"] = self._pool_from_layout(hidden_states, var, mask, layout)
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
