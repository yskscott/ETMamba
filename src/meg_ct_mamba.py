"""Canonical MEG-CTMamba configuration.

MEG-CTMamba is the publication-facing name for the already validated
Multi-All-L1 implementation.  The neural network remains the existing
``InterleavedCTMambaClassifier``; this module freezes the architecture choices
that define the method so public runs cannot silently drift into a research
variant.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence


MEG_CTMAMBA_NAME = "MEG-CTMamba"
MEG_CTMAMBA_MODEL_TYPE = "meg_ct_mamba"

# This is intentionally architecture-only. Dataset, optimization, and width
# remain explicit experiment parameters rather than hidden model defaults.
MEG_CTMAMBA_KWARGS = {
    "num_layers": 1,
    "var_interaction": "none",
    "interleaved_attention": "none",
    "time_group_global": False,
    "time_group_eps": 1e-6,
    "time_group_aggregation": "mean",
    "global_scan_mode": "dual_path_multi_event_only",
    "dual_path_group_layers": "last",
    "group_layer_ids": "1",
    "group_writeback_mode": "existing",
    "readout_mode": "base",
    "local_clock_mode": "variable_multiscale",
    "local_clock_anchors": 3,
    "local_clock_q_low": 0.05,
    "local_clock_q_high": 0.95,
    "local_dt_mode": "original",
    "constant_local_dt": 1.0,
    "scan_delta_mode": "continuous_time",
    "obs_rate": False,
    "var_value": False,
    "gated_fusion": False,
    "representation_flow": "legacy",
}

_ARCHITECTURE_FLAG_TO_KEY = {
    "--num-layers": "num_layers",
    "--var-interaction": "var_interaction",
    "--interleaved-attention": "interleaved_attention",
    "--time-group-global": "time_group_global",
    "--time-group-eps": "time_group_eps",
    "--time-group-aggregation": "time_group_aggregation",
    "--global-scan-mode": "global_scan_mode",
    "--dual-path-group-layers": "dual_path_group_layers",
    "--group-layer-ids": "group_layer_ids",
    "--group-writeback-mode": "group_writeback_mode",
    "--readout-mode": "readout_mode",
    "--local-clock-mode": "local_clock_mode",
    "--local-clock-anchors": "local_clock_anchors",
    "--local-clock-q-low": "local_clock_q_low",
    "--local-clock-q-high": "local_clock_q_high",
    "--local-dt-mode": "local_dt_mode",
    "--constant-local-dt": "constant_local_dt",
    "--scan-delta-mode": "scan_delta_mode",
    "--obs-rate": "obs_rate",
    "--var-value": "var_value",
    "--gated-fusion": "gated_fusion",
    "--representation-flow": "representation_flow",
}


def resolve_meg_ct_mamba_args(overrides: Mapping[str, object] | None = None) -> dict:
    """Return the canonical kwargs and reject conflicting explicit overrides."""

    overrides = overrides or {}
    unknown = set(overrides) - set(MEG_CTMAMBA_KWARGS)
    if unknown:
        raise ValueError(f"Unknown MEG-CTMamba architecture keys: {sorted(unknown)}")

    conflicts = {
        key: (value, MEG_CTMAMBA_KWARGS[key])
        for key, value in overrides.items()
        if value != MEG_CTMAMBA_KWARGS[key]
    }
    if conflicts:
        details = ", ".join(
            f"{key}={received!r} (requires {expected!r})"
            for key, (received, expected) in sorted(conflicts.items())
        )
        raise ValueError(f"{MEG_CTMAMBA_NAME} architecture is fixed: {details}")
    return dict(MEG_CTMAMBA_KWARGS)


def meg_ct_mamba_explicit_overrides(args, argv: Sequence[str]) -> dict:
    """Extract only architecture flags explicitly supplied on the command line."""

    supplied = set()
    for token in argv:
        option = token.split("=", 1)[0]
        key = _ARCHITECTURE_FLAG_TO_KEY.get(option)
        if key is not None:
            supplied.add(key)
    return {key: getattr(args, key) for key in supplied}


def apply_meg_ct_mamba_preset(args, argv: Sequence[str]) -> dict:
    """Validate explicit CLI choices and overwrite parser defaults with MEG values."""

    canonical = resolve_meg_ct_mamba_args(meg_ct_mamba_explicit_overrides(args, argv))
    for key, value in canonical.items():
        setattr(args, key, value)
    return canonical
