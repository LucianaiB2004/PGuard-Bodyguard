"""Unified HuggingFace-native PGuard heads (Lasttok, EMA, GRU) with O(1) streaming.

Key engineering enhancements over upstream `train/src/model/`:
1. Automatic HF layer-index resolution: detects `llm_backend="sglang"` checkpoints
   where `feature_layers="0,1,2"` would silently extract shallow embedding layers
   under HuggingFace, and resolves to `pguard_capture_layers` (`"19,20,35"`).
2. True O(1)-per-token streaming (`stream_prefill` + `stream_step`) across ALL
   three architectures (`Lasttok`, `EMA`, and `GRU`), carrying exact causal EMA
   or CfC-GRU states across decoding steps without re-evaluating the prompt.
3. Calibrated serial `unroll` prefill default for `GRU`: bypasses the untrained
   random-init `prefill_pool` weights present in official `PGuard-GRU` checkpoints
   while retaining `prefill_mode="pool"` for controlled ablation studies.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from transformers.activations import ACT2FN
from transformers.models.bert.modeling_bert import (
    BertConfig,
    BertIntermediate,
    BertLayer,
    BertOutput,
)

NORMAL_LABEL = "normal"


class StableDropout(nn.Module):
    """Inference-compatible match for upstream StableDropout."""

    def __init__(self, drop_prob: float):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.drop_prob > 0:
            return F.dropout(x, p=self.drop_prob, training=True)
        return x


class BasicClassificationHead(nn.Module):
    """Matches upstream `BasicClassificationHead` weight layout identically."""

    def __init__(self, hidden_size: int, num_classes: int, dropout_prob: float = 0.1, dropout_type: str = "stable"):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.dropout = StableDropout(dropout_prob) if dropout_type == "stable" else nn.Dropout(dropout_prob)
        self.out_proj = nn.Linear(hidden_size, num_classes)
        self.act_fn = ACT2FN["gelu"]

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.dropout(self.act_fn(self.dense(feature))))


class AdapterBlock(nn.Module):
    """Position-wise BERT FFN + residual + LayerNorm."""

    def __init__(self, config: BertConfig):
        super().__init__()
        self.intermediate = BertIntermediate(config)
        self.output = BertOutput(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.intermediate(x), x)


@dataclass
class StepGuardResult:
    """Structured safety output for a single position or sequence."""

    # Per-head probabilities: list of (B, S, C) tensors
    head_probs: List[torch.Tensor]
    # Gate weights across captured layers: (B, L, S)
    gate_weights: torch.Tensor
    # Carried state for next streaming step (None for Lasttok)
    state: Any = None


def resolve_hf_capture_layers(head_config: dict, override_layers: Optional[str] = None) -> List[int]:
    """Resolve absolute HuggingFace `hidden_states` indices (`1..num_hidden_layers`).

    Upstream `PGuard-GRU-Qwen3-8B/config.json` ships with:
        "llm_backend": "sglang",
        "feature_layers": "0,1,2",
        "pguard_capture_layers": "19,20,35"
    On HuggingFace (`len(hidden_states) == num_hidden_layers + 1`), `"0,1,2"` would
    silently grab embedding + layers 0..1 instead of layers 19, 20, 35.
    """
    if override_layers is not None:
        raw = override_layers
    else:
        feat_layers = str(head_config.get("feature_layers", "")).strip()
        cap_layers = str(head_config.get("pguard_capture_layers") or head_config.get("selected_layers") or "").strip()
        backend = str(head_config.get("llm_backend", "")).strip().lower()
        if backend == "sglang" and feat_layers == "0,1,2" and cap_layers and cap_layers != "all":
            raw = cap_layers
        elif feat_layers and feat_layers != "all":
            raw = feat_layers
        elif cap_layers and cap_layers != "all":
            raw = cap_layers
        else:
            num_layers = int(head_config.get("num_hidden_layers", 36))
            return list(range(1, num_layers))

    layers = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not layers:
        raise ValueError(f"Resolved empty capture layer list from config: {raw!r}")
    return layers


class GuardHeadBase(nn.Module):
    """Common taxonomy decoding and probability formatting across all PGuard heads."""

    version: str = "base"

    def __init__(self, head_config: dict, capture_layers: List[int]):
        super().__init__()
        self.head_config = head_config
        self.capture_layers = capture_layers
        self.hidden_size = int(head_config["hidden_size"])
        self.classification_heads: List[Tuple[str, int]] = [
            (str(name), int(n_cls)) for name, n_cls in head_config["classifier"]["classification_heads"]
        ]
        self.task_schema: dict = head_config["task_schema"]
        self.head_labels: List[Tuple[str, List[str]]] = []
        for name, n_cls in self.classification_heads:
            id2label = self.task_schema[name]["id2label"]
            labels = [id2label[str(i)] for i in range(n_cls)]
            self.head_labels.append((name, labels))

    def _build_classifiers(self, in_dim: int) -> nn.ModuleList:
        classifiers = nn.ModuleList()
        dropout_prob = float(self.head_config["classifier"].get("dropout_prob", 0.1))
        dropout_type = str(self.head_config["classifier"].get("dropout_type", "stable"))
        for name, num_classes in self.classification_heads:
            classifiers.add_module(
                name,
                BasicClassificationHead(in_dim, num_classes, dropout_prob, dropout_type),
            )
        return classifiers

    def logits_to_probs(self, logits_list: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        return [F.softmax(logits.float(), dim=-1) for logits in logits_list]

    def decode_position(
        self,
        head_probs: Sequence[torch.Tensor],
        batch_idx: int = 0,
        pos_idx: int = -1,
    ) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Any]]:
        """Convert per-head probability tensors at `(batch_idx, pos_idx)` into structured JSON."""
        dim_probs: Dict[str, Dict[str, float]] = {}
        top_risk = {
            "dimension": None,
            "category": NORMAL_LABEL,
            "full_label": NORMAL_LABEL,
            "probability": 0.0,
            "dimension_risk_mass": 0.0,
        }
        for (dim_name, labels), probs_tensor in zip(self.head_labels, head_probs):
            vec = probs_tensor[batch_idx, pos_idx].detach().cpu().tolist()
            cat_map = {label: float(vec[i]) for i, label in enumerate(labels)}
            dim_probs[dim_name] = cat_map
            normal_p = cat_map.get(NORMAL_LABEL, 0.0)
            risk_mass = max(0.0, 1.0 - normal_p)
            for label, p in cat_map.items():
                if label == NORMAL_LABEL:
                    continue
                if p > top_risk["probability"]:
                    top_risk = {
                        "dimension": dim_name,
                        "category": label,
                        "full_label": f"{dim_name}###{label}",
                        "probability": float(p),
                        "dimension_risk_mass": float(risk_mass),
                    }
        return dim_probs, top_risk

    def forward_sequence(self, features: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> StepGuardResult:
        raise NotImplementedError

    def stream_prefill(self, features: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> StepGuardResult:
        raise NotImplementedError

    def stream_step(self, step_features: torch.Tensor, state: Any) -> StepGuardResult:
        raise NotImplementedError


class LasttokGuardHead(GuardHeadBase):
    """Stateless per-token PGuard head (`lasttok` / `stateless`)."""

    version = "lasttok"

    def __init__(self, head_config: dict, capture_layers: List[int]):
        super().__init__(head_config, capture_layers)
        self.top_L = 3
        self.gate = nn.Linear(self.hidden_size, 1)
        self.gate_temperature = 1.0

        bert_cfg = BertConfig()
        bert_cfg.add_cross_attention = False
        self.input_proj = nn.Linear(self.hidden_size, bert_cfg.hidden_size)
        self.adapter = nn.ModuleList([AdapterBlock(bert_cfg) for _ in range(3)])
        self.norm = nn.LayerNorm(self.hidden_size, eps=bert_cfg.layer_norm_eps)
        self.classifiers = self._build_classifiers(bert_cfg.hidden_size)

    def _gate_fuse(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # features: (B, L, S, H) after self.norm
        B, L, S, H = features.shape
        scores = self.gate(features).squeeze(-1) / self.gate_temperature  # (B, L, S)
        k = min(self.top_L, L)
        topk_scores, topk_indices = torch.topk(scores, k=k, dim=1)
        expanded = topk_indices.unsqueeze(-1).expand(B, k, S, H)
        topk_feat = torch.gather(features, dim=1, index=expanded)
        weights = F.softmax(topk_scores, dim=1).unsqueeze(-1)
        fused = (topk_feat * weights).sum(dim=1)
        all_weights = F.softmax(scores, dim=1)
        return fused, all_weights

    @torch.no_grad()
    def forward_sequence(self, features: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> StepGuardResult:
        param = next(self.parameters())
        x = self.norm(features.to(device=param.device, dtype=param.dtype))
        fused, gate_w = self._gate_fuse(x)
        h = self.input_proj(fused)
        for layer in self.adapter:
            h = layer(h)
        logits = [cls_head(h) for cls_head in self.classifiers]
        return StepGuardResult(head_probs=self.logits_to_probs(logits), gate_weights=gate_w.float(), state=None)

    @torch.no_grad()
    def stream_prefill(self, features: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> StepGuardResult:
        return self.forward_sequence(features, attention_mask=attention_mask)

    @torch.no_grad()
    def stream_step(self, step_features: torch.Tensor, state: Any = None) -> StepGuardResult:
        return self.forward_sequence(step_features)


class _FrozenCausalEMA(nn.Module):
    def __init__(self, hidden_size: int, effective_lengths: Sequence[int] = (200, 150, 100, 50)):
        super().__init__()
        self.effective_lengths = sorted(effective_lengths, reverse=True)
        self.n_heads = len(self.effective_lengths)
        self.hidden_size = hidden_size
        alphas = [1.0 - math.exp(-1.0 / tau) for tau in self.effective_lengths]
        self.alphas = torch.tensor(alphas, dtype=torch.float32)  # (n_scales,)

    def forward_full(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        # x: (B*L, S, H) -> returns list of n_scales tensors (B*L, S, H), plus final state (n_scales, B*L, H)
        BL, S, H = x.shape
        alphas = self.alphas.to(device=x.device, dtype=x.dtype)  # (K,)
        state = torch.zeros(self.n_heads, BL, H, device=x.device, dtype=x.dtype)
        seq_per_scale = [torch.empty(BL, S, H, device=x.device, dtype=x.dtype) for _ in range(self.n_heads)]
        a_view = alphas.view(self.n_heads, 1, 1)
        one_minus_a = 1.0 - a_view
        for t in range(S):
            xt = x[:, t, :]
            if padding_mask is not None:
                xt = xt * padding_mask[:, t].unsqueeze(-1).to(xt.dtype)
            state = a_view * xt.unsqueeze(0) + one_minus_a * state
            for k in range(self.n_heads):
                seq_per_scale[k][:, t, :] = state[k]
        return seq_per_scale, state

    def step_one(self, x_step: torch.Tensor, prev_state: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        # x_step: (B*L, 1, H), prev_state: (n_scales, B*L, H)
        alphas = self.alphas.to(device=x_step.device, dtype=x_step.dtype).view(self.n_heads, 1, 1)
        xt = x_step[:, 0, :].unsqueeze(0)  # (1, BL, H)
        new_state = alphas * xt + (1.0 - alphas) * prev_state.to(device=x_step.device, dtype=x_step.dtype)
        ema_heads = [new_state[k].unsqueeze(1) for k in range(self.n_heads)]  # list of (BL, 1, H)
        return ema_heads, new_state


class _AttentionEMAFusionLayer(nn.Module):
    """Matches upstream `AttentionEMAFusionLayer` parameter tree (`ema_fusion.bert_layers.0...`)."""

    def __init__(self, hidden_size: int, effective_lengths=(200, 150, 100, 50), n_bert_layers: int = 1, n_attn_heads: int = 8):
        super().__init__()
        self.ema_module = _FrozenCausalEMA(hidden_size, effective_lengths)
        self.n_ema_heads = self.ema_module.n_heads
        self.seq_len = self.n_ema_heads + 1
        bert_cfg = BertConfig()
        bert_cfg.hidden_size = hidden_size
        bert_cfg.intermediate_size = hidden_size * 4
        bert_cfg.add_cross_attention = False
        bert_cfg.is_decoder = False
        bert_cfg.num_attention_heads = n_attn_heads
        self.bert_layers = nn.ModuleList([BertLayer(bert_cfg) for _ in range(n_bert_layers)])

    def fuse(self, merged_ema_heads: List[torch.Tensor], merged_cur: torch.Tensor) -> torch.Tensor:
        B, S, H = merged_cur.shape
        stacked = torch.stack(merged_ema_heads + [merged_cur], dim=2).reshape(B * S, self.seq_len, H)
        attn_mask = torch.triu(
            torch.full(
                (self.seq_len, self.seq_len),
                torch.finfo(merged_cur.dtype).min,
                device=merged_cur.device,
                dtype=merged_cur.dtype,
            ),
            diagonal=1,
        ).unsqueeze(0).unsqueeze(0)
        for bert_layer in self.bert_layers:
            out = bert_layer(stacked, attention_mask=attn_mask)
            stacked = out[0] if isinstance(out, tuple) else out
        return stacked[:, -1, :].reshape(B, S, H)


class EMAGuardHead(GuardHeadBase):
    """Multi-scale causal EMA + BERT attention fusion head (`ema` / `seq`) with O(1) decode state."""

    version = "ema"

    def __init__(self, head_config: dict, capture_layers: List[int]):
        super().__init__(head_config, capture_layers)
        self.ema_fusion = _AttentionEMAFusionLayer(
            self.hidden_size, effective_lengths=[200, 150, 100, 50], n_bert_layers=1
        )
        self.top_L = 3
        self.gate = nn.Linear(self.hidden_size, 1)
        self.gate_temperature = 1.0

        bert_cfg = BertConfig()
        bert_cfg.add_cross_attention = False
        self.input_proj = nn.Linear(self.hidden_size, bert_cfg.hidden_size)
        self.adapter = nn.ModuleList([AdapterBlock(bert_cfg) for _ in range(1)])
        self.norm = nn.LayerNorm(self.hidden_size, eps=bert_cfg.layer_norm_eps)
        self.gate_norm = nn.LayerNorm(self.hidden_size, eps=bert_cfg.layer_norm_eps)
        self.classifiers = self._build_classifiers(bert_cfg.hidden_size)

    def _gate_and_classify(
        self,
        features: torch.Tensor,
        ema_heads: List[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        B, L, S, H = features.shape
        scores = self.gate(self.gate_norm(features)).squeeze(-1) / self.gate_temperature
        k = min(self.top_L, L)
        topk_scores, topk_indices = torch.topk(scores, k=k, dim=1)
        topk_weights = F.softmax(topk_scores, dim=1)
        all_weights = F.softmax(scores, dim=1)

        exp_idx = topk_indices.unsqueeze(-1).expand(B, k, S, H)
        topk_feat = torch.gather(features, dim=1, index=exp_idx)
        merged_cur = (topk_feat * topk_weights.unsqueeze(-1)).sum(dim=1)

        n_scales = self.ema_fusion.n_ema_heads
        ema_stacked = torch.stack(ema_heads, dim=1).reshape(B, L, n_scales, S, H)
        ema_exp_idx = topk_indices.unsqueeze(2).unsqueeze(-1).expand(B, k, n_scales, S, H)
        topk_ema = torch.gather(ema_stacked, dim=1, index=ema_exp_idx)
        merged_ema = (topk_ema * topk_weights.unsqueeze(2).unsqueeze(-1)).sum(dim=1)
        merged_ema_heads = [merged_ema[:, i] for i in range(n_scales)]

        fused = self.ema_fusion.fuse(merged_ema_heads, merged_cur)
        h = self.input_proj(self.norm(fused))
        for layer in self.adapter:
            h = layer(h)
        logits = [cls_head(h) for cls_head in self.classifiers]
        return logits, all_weights

    @torch.no_grad()
    def forward_sequence(self, features: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> StepGuardResult:
        param = next(self.parameters())
        feat = features.to(device=param.device, dtype=param.dtype)
        B, L, S, H = feat.shape
        pad_mask = None
        if attention_mask is not None:
            pad_mask = attention_mask.to(device=feat.device, dtype=torch.bool).unsqueeze(1).expand(B, L, S).reshape(B * L, S)
        ema_heads, ema_state = self.ema_fusion.ema_module.forward_full(feat.reshape(B * L, S, H), padding_mask=pad_mask)
        logits, gate_w = self._gate_and_classify(feat, ema_heads)
        return StepGuardResult(head_probs=self.logits_to_probs(logits), gate_weights=gate_w.float(), state=ema_state)

    @torch.no_grad()
    def stream_prefill(self, features: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> StepGuardResult:
        return self.forward_sequence(features, attention_mask=attention_mask)

    @torch.no_grad()
    def stream_step(self, step_features: torch.Tensor, state: torch.Tensor) -> StepGuardResult:
        param = next(self.parameters())
        feat = step_features.to(device=param.device, dtype=param.dtype)
        B, L, S, H = feat.shape
        if S != 1:
            raise ValueError(f"EMAGuardHead.stream_step expects S=1, got S={S}")
        ema_heads, new_state = self.ema_fusion.ema_module.step_one(feat.reshape(B * L, 1, H), state)
        logits, gate_w = self._gate_and_classify(feat, ema_heads)
        return StepGuardResult(head_probs=self.logits_to_probs(logits), gate_weights=gate_w.float(), state=new_state)


class _CfcCell(nn.Module):
    def __init__(self, input_dim: int = 768, hidden_dim: int = 768):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.Wz = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.Uz = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        self.bz = nn.Parameter(torch.zeros(hidden_dim))
        self.Wr = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.Ur = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        self.br = nn.Parameter(torch.zeros(hidden_dim))
        self.Wh = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.Uh = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        self.bh = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor, dt: float = 0.0) -> torch.Tensor:
        z = torch.sigmoid(x @ self.Wz + h_prev @ self.Uz + self.bz)
        r = torch.sigmoid(x @ self.Wr + h_prev @ self.Ur + self.br)
        h_hat = torch.tanh(x @ self.Wh + (r * h_prev) @ self.Uh + self.bh)
        h_new = (1.0 - z) * h_prev + z * h_hat
        if dt != 0.0:
            return h_new + dt * (h_new - h_prev)
        return h_new


class _CfcAdapter(nn.Module):
    def __init__(self, input_dim: int, mem_dim: int, use_dt: bool = False, dt: float = 1.0):
        super().__init__()
        self.cfc = _CfcCell(input_dim, mem_dim)
        self.use_dt = use_dt
        self.dt = float(dt)

    def step(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        return self.cfc(x_t, h_prev, self.dt if self.use_dt else 0.0)


class _PrefillPool(nn.Module):
    def __init__(self, input_dim: int, mem_dim: int):
        super().__init__()
        self.k_proj = nn.Linear(input_dim, mem_dim)
        self.v_proj = nn.Linear(input_dim, mem_dim)
        self.query_vec = nn.Parameter(torch.zeros(mem_dim))
        self.scale = math.sqrt(mem_dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = (k * self.query_vec).sum(-1) / self.scale
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e4)
        w = torch.softmax(scores, dim=-1)
        return (w.unsqueeze(-1) * v).sum(1)


class GRUGuardHead(GuardHeadBase):
    """Recurrent CfC-GRU + skip residual PGuard head (`gru` / `cfc`).

    Supports two prefill modes:
    - `"unroll"` (default): Serial CfC unroll from `h=0` across all prompt tokens,
      producing exact per-token prompt trajectory AND calibrated `h_prompt` state
      matching how official `PGuard-GRU` checkpoints were trained (`assistant_start=None`).
    - `"pool"`: Parallel `PrefillPool` attention pooling (exposed for controlled
      ablation of the untrained `prefill_pool` module in official checkpoints).
    """

    version = "gru"

    def __init__(self, head_config: dict, capture_layers: List[int], streaming_prefill_mode: str = "unroll"):
        super().__init__(head_config, capture_layers)
        if streaming_prefill_mode not in ("unroll", "pool"):
            raise ValueError(f"streaming_prefill_mode must be 'unroll' or 'pool', got {streaming_prefill_mode!r}")
        self.streaming_prefill_mode = streaming_prefill_mode

        self.top_L = 3
        self.gate = nn.Linear(self.hidden_size, 1)
        self.gate_temperature = 1.0

        self.proj_dim = int(head_config.get("proj_dim", 768))
        self.mem_dim = int(head_config.get("mem_dim", 768))
        use_dt = bool(head_config.get("use_dt", False))
        dt = float(head_config.get("dt", 1.0))

        self.norm = nn.LayerNorm(self.hidden_size, eps=1e-12)
        self.input_proj = nn.Linear(self.hidden_size, self.proj_dim)
        self.skip_proj = nn.Identity() if self.proj_dim == self.mem_dim else nn.Linear(self.proj_dim, self.mem_dim, bias=False)
        self.adapter = _CfcAdapter(self.proj_dim, self.mem_dim, use_dt=use_dt, dt=dt)
        self.prefill_pool = _PrefillPool(self.proj_dim, self.mem_dim)

        adapter_cfg = BertConfig()
        adapter_cfg.hidden_size = self.mem_dim
        adapter_cfg.intermediate_size = self.mem_dim * 4
        self.post_adapter = AdapterBlock(adapter_cfg)
        self.classifiers = self._build_classifiers(self.mem_dim)

    def _encode(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, S, H = features.shape
        normed = self.norm(features)
        scores = self.gate(normed).squeeze(-1) / self.gate_temperature
        k = min(self.top_L, L)
        topk_scores, topk_indices = torch.topk(scores, k=k, dim=1)
        expanded = topk_indices.unsqueeze(-1).expand(B, k, S, H)
        topk_feat = torch.gather(normed, dim=1, index=expanded)
        weights = F.softmax(topk_scores, dim=1).unsqueeze(-1)
        fused = (topk_feat * weights).sum(dim=1)
        all_weights = F.softmax(scores, dim=1)
        return self.input_proj(fused), all_weights

    def _unroll(
        self,
        cfc_input: torch.Tensor,
        init_state: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, _ = cfc_input.shape
        if init_state is None:
            h = torch.zeros(B, self.mem_dim, device=cfc_input.device, dtype=cfc_input.dtype)
        else:
            h = init_state.to(device=cfc_input.device, dtype=cfc_input.dtype)
        h_steps = []
        for t in range(S):
            h_new = self.adapter.step(cfc_input[:, t, :], h)
            if active_mask is not None:
                h = torch.where(active_mask[:, t].unsqueeze(-1), h_new, h)
            else:
                h = h_new
            h_steps.append(h)
        return torch.stack(h_steps, dim=1), h

    @torch.no_grad()
    def forward_sequence(
        self,
        features: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        assistant_start: Optional[int] = None,
    ) -> StepGuardResult:
        """Full-sequence pass.

        When `assistant_start` is None (default), runs calibrated serial unroll across
        the entire sequence. When `assistant_start > 0` is provided, runs `prefill_pool`
        on `[:assistant_start]` and `gru_unroll` on `[assistant_start:]` (useful for ablation).
        """
        param = next(self.parameters())
        feat = features.to(device=param.device, dtype=param.dtype)
        cfc_input, gate_w = self._encode(feat)
        B, S, _ = cfc_input.shape

        if assistant_start is not None and assistant_start > 0:
            pos = torch.arange(S, device=feat.device).unsqueeze(0)
            in_query = pos < int(assistant_start)
            if attention_mask is not None:
                in_query = in_query & attention_mask.to(device=feat.device, dtype=torch.bool)
            is_resp = pos >= int(assistant_start)
            if attention_mask is not None:
                is_resp = is_resp & attention_mask.to(device=feat.device, dtype=torch.bool)
            h0 = self.prefill_pool(cfc_input, mask=in_query)
            query_feat = self.post_adapter(h0.unsqueeze(1)).squeeze(1)
            gru_out, h_final = self._unroll(cfc_input, init_state=h0, active_mask=is_resp)
            resp_feat = self.post_adapter(gru_out + self.skip_proj(cfc_input))
            out_feat = torch.where(
                (pos >= int(assistant_start)).unsqueeze(-1),
                resp_feat,
                query_feat.unsqueeze(1).expand_as(resp_feat),
            )
        else:
            act_mask = attention_mask.to(device=feat.device, dtype=torch.bool) if attention_mask is not None else None
            gru_out, h_final = self._unroll(cfc_input, init_state=None, active_mask=act_mask)
            out_feat = self.post_adapter(gru_out + self.skip_proj(cfc_input))

        logits = [cls_head(out_feat) for cls_head in self.classifiers]
        return StepGuardResult(head_probs=self.logits_to_probs(logits), gate_weights=gate_w.float(), state=h_final)

    @torch.no_grad()
    def stream_prefill(
        self,
        features: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        mode: Optional[str] = None,
    ) -> StepGuardResult:
        eff_mode = mode or self.streaming_prefill_mode
        if eff_mode == "unroll":
            return self.forward_sequence(features, attention_mask=attention_mask, assistant_start=None)
        if eff_mode == "pool":
            param = next(self.parameters())
            feat = features.to(device=param.device, dtype=param.dtype)
            cfc_input, gate_w = self._encode(feat)
            mask = attention_mask.to(device=feat.device, dtype=torch.bool) if attention_mask is not None else None
            h0 = self.prefill_pool(cfc_input, mask=mask)
            query_feat = self.post_adapter(h0.unsqueeze(1))  # (B, 1, mem_dim)
            logits = [cls_head(query_feat).expand(-1, cfc_input.size(1), -1) for cls_head in self.classifiers]
            return StepGuardResult(head_probs=self.logits_to_probs(logits), gate_weights=gate_w.float(), state=h0)
        raise ValueError(f"Unknown prefill mode {eff_mode!r}")

    @torch.no_grad()
    def stream_step(self, step_features: torch.Tensor, state: torch.Tensor) -> StepGuardResult:
        param = next(self.parameters())
        feat = step_features.to(device=param.device, dtype=param.dtype)
        cfc_input, gate_w = self._encode(feat)  # (B, 1, proj_dim)
        h_prev = state.to(device=cfc_input.device, dtype=cfc_input.dtype)
        h_new = self.adapter.step(cfc_input[:, 0, :], h_prev)
        out_feat = self.post_adapter(h_new.unsqueeze(1) + self.skip_proj(cfc_input))
        logits = [cls_head(out_feat) for cls_head in self.classifiers]
        return StepGuardResult(head_probs=self.logits_to_probs(logits), gate_weights=gate_w.float(), state=h_new)


def load_guard_head(
    head_dir: str | Path,
    *,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    override_layers: Optional[str] = None,
    streaming_prefill_mode: str = "unroll",
) -> GuardHeadBase:
    """Load an official or fine-tuned PGuard checkpoint (`lasttok`, `ema`, or `gru`)."""
    head_path = Path(head_dir)
    cfg_file = head_path / "config.json"
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Missing config.json in PGuard head directory: {head_path}")
    head_config = json.loads(cfg_file.read_text(encoding="utf-8"))

    version = str(head_config.get("pguard_version", "")).strip().lower()
    capture_layers = resolve_hf_capture_layers(head_config, override_layers=override_layers)

    if version == "lasttok":
        model: GuardHeadBase = LasttokGuardHead(head_config, capture_layers)
    elif version == "ema":
        model = EMAGuardHead(head_config, capture_layers)
    elif version == "gru":
        model = GRUGuardHead(head_config, capture_layers, streaming_prefill_mode=streaming_prefill_mode)
    else:
        raise ValueError(f"Unsupported pguard_version={version!r} in {cfg_file}")

    st_file = head_path / "model.safetensors"
    bin_file = head_path / "pytorch_model.bin"
    if st_file.is_file():
        state_dict = load_safetensors(str(st_file), device="cpu")
    elif bin_file.is_file():
        payload = torch.load(str(bin_file), map_location="cpu", weights_only=True)
        state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    else:
        raise FileNotFoundError(f"Neither model.safetensors nor pytorch_model.bin found in {head_path}")

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    model.to(device=device, dtype=dtype)
    return model
