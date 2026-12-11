"""ETMamba: variable-specific and dual-resolution time-aware state scans."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .sequence import (
    VariableAwareTimeGroupPooler,
    _compact_selected_time_groups,
    _group_mean_max_count,
    _multi_event_group_layout,
    _time_group_layout,
    pack_variable_sequences,
)


def selective_scan(*args, **kwargs):
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    except ImportError as error:
        raise ImportError("ETMamba requires a compatible mamba-ssm CUDA build.") from error
    return selective_scan_fn(*args, **kwargs)


class TimeAwareScan(nn.Module):
    """Equations (10)-(12); inputs are normalized by the calling pathway."""

    def __init__(self, hidden_dim, d_state, dropout, num_vars=None, anchors=None):
        super().__init__()
        self.base_step = nn.Linear(hidden_dim, hidden_dim)
        self.time_rate = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.u_proj = nn.Linear(hidden_dim, hidden_dim)
        self.b_proj = nn.Linear(hidden_dim, d_state)
        self.c_proj = nn.Linear(hidden_dim, d_state)
        rates = torch.linspace(0.1, 1.0, d_state)
        self.a_log = nn.Parameter(rates.log().repeat(hidden_dim, 1))
        self.skip = nn.Parameter(torch.ones(hidden_dim))
        self.output = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Dropout(dropout))
        self.delta_min, self.delta_max = 1e-4, 5.0
        self.register_buffer("anchors", torch.empty(0) if anchors is None else anchors.clone())
        self.clock_logits = (
            nn.Parameter(torch.zeros(num_vars, len(anchors))) if anchors is not None else None
        )
        nn.init.normal_(self.base_step.weight, std=0.01)
        nn.init.constant_(self.base_step.bias, math.log(math.expm1(0.1)))
        nn.init.normal_(self.time_rate.weight, std=0.01)
        for projection in (self.b_proj, self.c_proj):
            nn.init.xavier_uniform_(projection.weight, gain=0.1)
            nn.init.zeros_(projection.bias)

    def effective_step(self, inputs, intervals, variable_ids=None):
        base = F.softplus(self.base_step(inputs))
        rate = F.softplus(self.time_rate(inputs))
        if self.clock_logits is None:
            clock = torch.log1p(intervals.clamp_min(0))
        else:
            weights = self.clock_logits[variable_ids].softmax(dim=-1).unsqueeze(1)
            basis = torch.log1p(intervals.clamp_min(0).unsqueeze(-1) / self.anchors)
            clock = (weights * basis).sum(dim=-1)
        return (base + rate * clock.unsqueeze(-1)).clamp(self.delta_min, self.delta_max)

    def forward(self, inputs, intervals, mask, variable_ids=None):
        active = mask.unsqueeze(-1).to(inputs.dtype)
        delta = self.effective_step(inputs, intervals, variable_ids)
        delta = torch.where(mask.unsqueeze(-1), delta, self.delta_min)
        u = self.u_proj(inputs).tanh() * active
        b = self.b_proj(inputs).tanh() * active
        c = self.c_proj(inputs).tanh() * active
        states = selective_scan(
            u.transpose(1, 2).contiguous().float(),
            delta.transpose(1, 2).contiguous().float(),
            -self.a_log.float().exp(),
            b.transpose(1, 2).contiguous().float(),
            c.transpose(1, 2).contiguous().float(),
            D=self.skip.float().tanh(),
            delta_softplus=False,
        )
        return self.output(states.transpose(1, 2).to(inputs.dtype)) * active


class TimestampGroupEncoder(nn.Module):
    """Equation (14): attention, mean, maximum, and log group size."""

    def __init__(self, hidden_dim, num_vars):
        super().__init__()
        self.attention = VariableAwareTimeGroupPooler(hidden_dim, num_vars)
        self.fusion = nn.Sequential(
            nn.Linear(3 * hidden_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, inputs, var, time, mask):
        groups = _time_group_layout(time, mask, time_group_eps=0.0)
        attention = self.attention._pool_from_layout(inputs, var, mask, groups)
        mean, maximum, count = _group_mean_max_count(inputs, mask, groups)
        groups["group_states"] = self.fusion(torch.cat([attention, mean, maximum, count], -1))
        eligible = _multi_event_group_layout(
            var, time, mask, self.attention.variable_embedding.num_embeddings, time_group_eps=0.0
        )
        compact = _compact_selected_time_groups(groups, eligible["multi_group_mask"])
        compact["writeback_mask"] = eligible["writeback_mask"]
        return compact


class ETMamba(nn.Module):
    """One variable-specific stage followed by event/group global fusion."""

    def __init__(self, num_vars, static_dim, anchors, hidden_dim=96, d_state=16, dropout=0.1):
        super().__init__()
        if anchors.ndim != 1 or anchors.numel() != 3 or not torch.all(anchors > 0):
            raise ValueError("ETMamba requires three positive temporal anchors.")
        self.num_vars = num_vars
        self.variable_embedding = nn.Embedding(num_vars, 32)
        self.value_encoder = nn.Sequential(
            nn.Linear(1, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 32),
        )
        self.event_encoder = nn.Sequential(
            nn.Linear(67, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.local_norm = nn.LayerNorm(hidden_dim)
        self.global_norm = nn.LayerNorm(hidden_dim)
        self.local_scan = TimeAwareScan(hidden_dim, d_state, dropout, num_vars, anchors)
        self.event_scan = TimeAwareScan(hidden_dim, d_state, dropout)
        self.group_scan = TimeAwareScan(hidden_dim, d_state, dropout)
        self.group_encoder = TimestampGroupEncoder(hidden_dim, num_vars)
        self.group_projection = nn.Linear(hidden_dim, hidden_dim)
        self.global_fusion = nn.Linear(3 * hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.pool_score = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.static_encoder = nn.Sequential(
            nn.Linear(static_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.classifier = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, value, var, time, dt_global, dt_var, mask, static):
        batch_size, length = value.shape
        temporal = torch.stack([time, dt_global, dt_var], dim=-1).clamp_min(0).log1p()
        embeddings = self.event_encoder(
            torch.cat(
                [
                    self.value_encoder(value.unsqueeze(-1)),
                    self.variable_embedding(var),
                    temporal,
                ],
                dim=-1,
            )
        )
        packed, intervals, packed_mask, layout = pack_variable_sequences(
            self.local_norm(embeddings),
            var,
            dt_var,
            mask,
            self.num_vars,
        )
        local = self.local_scan(packed, intervals, packed_mask, layout["row_var"])
        local_events = embeddings.new_zeros(embeddings.shape)
        local_events.view(-1, embeddings.size(-1))[layout["event_flat"]] = local.reshape(
            -1, local.size(-1)
        )[layout["packed_flat"]]
        row_ids = torch.arange(local.size(0), device=value.device)
        terminal = local[row_ids, layout["counts"].clamp_min(1) - 1]
        terminal = terminal * (layout["counts"] > 0).unsqueeze(-1)
        variable_summary = terminal.view(batch_size, self.num_vars, -1).mean(dim=1)

        enhanced = embeddings + self.dropout(local_events)
        global_input = self.global_norm(enhanced)
        event_states = self.event_scan(global_input, dt_global, mask)
        groups = self.group_encoder(global_input, var, time, mask)
        group_states = self.group_scan(
            groups["group_states"], groups["group_dt"], groups["group_mask"]
        )
        indices = groups["event_group_index"].unsqueeze(-1).expand(-1, -1, group_states.size(-1))
        group_events = self.group_projection(group_states.gather(1, indices))
        group_events = group_events * groups["writeback_mask"].unsqueeze(-1)
        fused = enhanced + self.global_fusion(
            torch.cat(
                [
                    event_states,
                    group_events,
                    event_states * group_events,
                ],
                dim=-1,
            )
        )
        normalized = self.output_norm(fused)
        scores = self.pool_score(torch.cat([normalized, temporal], dim=-1)).squeeze(-1)
        scores = scores.masked_fill(~mask, -torch.inf)
        pooled = (normalized * scores.softmax(dim=1).unsqueeze(-1)).sum(dim=1)
        final_index = mask.sum(dim=1) - 1
        final_event = event_states[torch.arange(batch_size, device=value.device), final_index]
        patient = torch.cat(
            [
                pooled,
                self.final_norm(final_event),
                variable_summary + self.static_encoder(static),
            ],
            dim=-1,
        )
        return self.classifier(patient).squeeze(-1)
