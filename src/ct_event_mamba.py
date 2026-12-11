import torch
from torch import nn


class CTSelectiveBackbone(nn.Module):
    """Shared event encoder, pooling, and classifier components."""

    def __init__(
        self,
        num_vars,
        static_dim,
        hidden_dim=96,
        var_emb_dim=32,
        value_emb_dim=None,
        dropout=0.1,
        use_ct_decay=True,
        use_var_memory=True,
        use_time_pooling=True,
        use_dt_features=True,
        use_var_value=False,
        time_information="full",
    ):
        super().__init__()
        self.num_vars = num_vars
        self.hidden_dim = hidden_dim
        self.value_emb_dim = value_emb_dim or var_emb_dim
        self.use_ct_decay = use_ct_decay
        self.use_var_memory = use_var_memory
        self.use_time_pooling = use_time_pooling
        self.use_dt_features = use_dt_features
        self.use_var_value = use_var_value
        if time_information not in {"full", "intervals_off", "order_only"}:
            raise ValueError(f"Unknown time_information: {time_information}")
        self.time_information = time_information

        self.var_emb = nn.Embedding(num_vars, var_emb_dim)
        self.value_encoder = nn.Sequential(
            nn.Linear(1, max(self.value_emb_dim, hidden_dim // 4)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(self.value_emb_dim, hidden_dim // 4), self.value_emb_dim),
        )
        self.value_conditioner = None
        if use_var_value:
            self.value_conditioner = nn.Linear(var_emb_dim, self.value_emb_dim * 2)
            # Residual FiLM starts as the existing shared value representation.
            nn.init.zeros_(self.value_conditioner.weight)
            nn.init.zeros_(self.value_conditioner.bias)
        time_dim = 3 if use_dt_features else 0
        self.event_encoder = nn.Sequential(
            nn.Linear(var_emb_dim + self.value_emb_dim + time_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.local_decay = nn.Linear(hidden_dim, hidden_dim)
        self.local_write = nn.Linear(hidden_dim, hidden_dim)
        self.local_gate = nn.Linear(hidden_dim, hidden_dim)

        self.global_decay = nn.Linear(hidden_dim, hidden_dim)
        self.global_write = nn.Linear(hidden_dim, hidden_dim)
        self.global_gate = nn.Linear(hidden_dim, hidden_dim)

        self.event_fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.event_norm = nn.LayerNorm(hidden_dim)
        self.global_norm = nn.LayerNorm(hidden_dim)
        self.static_proj = nn.Sequential(
            nn.Linear(static_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.pool_score = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _encode_value_tokens(self, value, var):
        var_emb = self.var_emb(var)
        value_token = self.value_encoder(value.unsqueeze(-1))
        if self.value_conditioner is not None:
            gamma, beta = self.value_conditioner(var_emb).chunk(2, dim=-1)
            value_token = (1.0 + gamma) * value_token + beta
        return value_token

    def _time_features(self, time, dt_global, dt_var):
        """Return fixed-width physical-time channels for matched ablations."""

        if self.time_information != "full":
            return time.new_zeros(*time.shape, 3)
        return torch.stack(
            [
                torch.log1p(time.clamp_min(0.0)),
                torch.log1p(dt_global.clamp_min(0.0)),
                torch.log1p(dt_var.clamp_min(0.0)),
            ],
            dim=-1,
        )

    def _encode_events(self, value, var, time, dt_global, dt_var):
        var_emb = self.var_emb(var)
        value_token = self._encode_value_tokens(value, var)
        if self.use_dt_features:
            time_features = self._time_features(time, dt_global, dt_var)
            event_inputs = torch.cat([value_token, time_features, var_emb], dim=-1)
        else:
            event_inputs = torch.cat([value_token, var_emb], dim=-1)
        return self.event_encoder(event_inputs)

    def _transition_decay(self, decay_layer, state_input, delta_t):
        raw_decay = torch.nn.functional.softplus(decay_layer(state_input))
        if self.use_ct_decay:
            return torch.exp(-raw_decay * delta_t.clamp_min(0.0).unsqueeze(-1))
        return torch.sigmoid(-raw_decay)

    def _variable_scan(self, encoded, var, dt_var, mask):
        raise NotImplementedError

    def _global_scan(self, global_input, dt_global, mask):
        raise NotImplementedError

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
