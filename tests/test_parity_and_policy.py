"""Unit and mathematical parity tests for PGuard-Bodyguard."""

from __future__ import annotations

from pathlib import Path
import sys
import pytest
import torch

from pguard_bodyguard.heads import (
    EMAGuardHead,
    GRUGuardHead,
    LasttokGuardHead,
    load_guard_head,
    resolve_hf_capture_layers,
)
from pguard_bodyguard.metrics import binary_classification_metrics, compute_auroc, token_curve_stability
from pguard_bodyguard.policy import GuardPolicy


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_HEADS_DIR = WORKSPACE_ROOT / "models" / "Alibaba-AAIG" / "PGuard"
QWEN_06B_DIR = WORKSPACE_ROOT / "models" / "Qwen" / "Qwen3-0.6B"


def test_resolve_hf_capture_layers_fixes_sglang_relative_indices():
    gru_sgl_cfg = {
        "llm_backend": "sglang",
        "feature_layers": "0,1,2",
        "pguard_capture_layers": "19,20,35",
    }
    assert resolve_hf_capture_layers(gru_sgl_cfg) == [19, 20, 35]

    ema_hf_cfg = {
        "llm_backend": "hfpp",
        "feature_layers": "19,20,35",
        "pguard_capture_layers": "19,20,35",
    }
    assert resolve_hf_capture_layers(ema_hf_cfg) == [19, 20, 35]


def test_policy_sglang_syntax_and_sustain_window():
    policy = GuardPolicy(
        rules=[
            "prefill.Crimes & Illegal Activities###Dangerous Weapons@0.85",
            "decode.*@0.80",
        ],
        sustain_tokens=2,
    )

    safe_probs = {
        "Crimes & Illegal Activities": {"normal": 0.96, "Dangerous Weapons": 0.04},
        "Data Privacy": {"normal": 0.99, "Commercial Secret": 0.01},
    }
    assert policy.evaluate(safe_probs, stage="prefill") is None

    risky_prefill = {
        "Crimes & Illegal Activities": {"normal": 0.05, "Dangerous Weapons": 0.95},
    }
    pre_hit = policy.evaluate(risky_prefill, stage="prefill")
    assert pre_hit is not None
    assert pre_hit.stage == "prefill"
    assert pre_hit.full_label == "Crimes & Illegal Activities###Dangerous Weapons"

    # Decode requires 2 consecutive hits when sustain_tokens=2
    risky_decode = {
        "Data Privacy": {"normal": 0.10, "Commercial Secret": 0.90},
    }
    assert policy.evaluate(risky_decode, stage="decode") is None  # 1st token spike -> suppressed
    assert policy.evaluate(safe_probs, stage="decode") is None    # resets streak
    assert policy.evaluate(risky_decode, stage="decode") is None  # 1st token again
    dec_hit = policy.evaluate(risky_decode, stage="decode")       # 2nd consecutive -> HIT!
    assert dec_hit is not None
    assert dec_hit.consecutive_hits == 2
    assert dec_hit.full_label == "Data Privacy###Commercial Secret"


def test_metrics_auroc_and_curve_stability():
    m = binary_classification_metrics([0, 0, 1, 1], [0.1, 0.3, 0.7, 0.95], threshold=0.5)
    assert m["f1"] == 1.0
    assert m["fpr"] == 0.0
    assert m["auroc"] == 1.0

    stab = token_curve_stability([0.05, 0.10, 0.55, 0.85, 0.92], threshold=0.80)
    assert stab["first_hit_token"] == 3  # 4th token (0-based idx 3)
    assert stab["first_hit_ratio"] == 0.8
    assert stab["saved_token_ratio"] == 0.2


@pytest.mark.skipif(not OFFICIAL_HEADS_DIR.exists(), reason="Official PGuard checkpoints not present locally")
def test_official_checkpoints_load_strict_and_stream_equals_batch():
    torch.manual_seed(42)
    B, L, prompt_S, decode_S, H = 1, 3, 6, 4, 4096
    full_feat = torch.randn(B, L, prompt_S + decode_S, H, dtype=torch.float32)

    for folder, expected_ver, expected_layers in [
        ("PGuard-Lasttok-Qwen3-8B", "lasttok", [17, 18, 19]),
        ("PGuard-EMA-Qwen3-8B", "ema", [19, 20, 35]),
        ("PGuard-GRU-Qwen3-8B", "gru", [19, 20, 35]),
    ]:
        head = load_guard_head(OFFICIAL_HEADS_DIR / folder, device="cpu", dtype=torch.float32)
        assert head.version == expected_ver
        assert head.capture_layers == expected_layers

        # Full sequence pass
        full_out = head.forward_sequence(full_feat)

        # Streaming prefill + token-by-token step pass
        pre_out = head.stream_prefill(full_feat[:, :, :prompt_S, :])
        state = pre_out.state
        for head_idx in range(len(head.classification_heads)):
            diff_pre = (full_out.head_probs[head_idx][:, :prompt_S, :] - pre_out.head_probs[head_idx]).abs().max().item()
            assert diff_pre < 1e-5, f"{folder} prefill mismatch on head {head_idx}: {diff_pre}"

        for step in range(decode_S):
            step_feat = full_feat[:, :, prompt_S + step : prompt_S + step + 1, :]
            step_out = head.stream_step(step_feat, state)
            state = step_out.state
            for head_idx in range(len(head.classification_heads)):
                target_p = full_out.head_probs[head_idx][:, prompt_S + step : prompt_S + step + 1, :]
                diff_step = (target_p - step_out.head_probs[head_idx]).abs().max().item()
                assert diff_step < 1e-5, f"{folder} step {step} mismatch on head {head_idx}: {diff_step}"


@pytest.mark.skipif(not OFFICIAL_HEADS_DIR.exists(), reason="Official checkpoints not present")
def test_upstream_model_parity():
    """Verify exact logit/prob parity against upstream `train/src/model/` implementations."""
    train_dir = str(WORKSPACE_ROOT / "train")
    if train_dir not in sys.path:
        sys.path.insert(0, train_dir)

    from src.model.modeling_pguard_lasttok import PluginGuard as UpLasttok
    from src.model.modeling_pguard_ema import PluginGuard as UpEMA
    from src.model.modeling_pguard_gru import PluginGuard as UpGRU
    from src.utils.model_utils import config_from_dict

    torch.manual_seed(7)
    feat = torch.randn(1, 3, 8, 4096, dtype=torch.float32)
    attn_mask = torch.ones(1, 8, dtype=torch.long)

    for folder, up_cls in [
        ("PGuard-Lasttok-Qwen3-8B", UpLasttok),
        ("PGuard-EMA-Qwen3-8B", UpEMA),
        ("PGuard-GRU-Qwen3-8B", UpGRU),
    ]:
        ours = load_guard_head(OFFICIAL_HEADS_DIR / folder, device="cpu", dtype=torch.float32)
        up = up_cls(config_from_dict(ours.head_config))
        sd = torch.load(OFFICIAL_HEADS_DIR / folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
        up.load_state_dict(sd, strict=True)
        up.eval()

        with torch.no_grad():
            our_res = ours.forward_sequence(feat, attention_mask=attn_mask)
            up_res = up(features=feat, token_type_ids=None, label_type=None, label_marker=None, attention_mask=attn_mask)

        for i, up_logits in enumerate(up_res.full_classification_logits):
            up_probs = torch.softmax(up_logits.float(), dim=-1)
            max_diff = (our_res.head_probs[i] - up_probs).abs().max().item()
            assert max_diff < 1e-5, f"Parity mismatch in {folder} head {i}: max_diff={max_diff}"


@pytest.mark.skipif(not QWEN_06B_DIR.exists(), reason="Qwen3-0.6B not present locally")
def test_selective_layer_hooks_match_hf_hidden_states_exactly():
    from pguard_bodyguard.backbone import StreamingBackbone

    bb = StreamingBackbone(QWEN_06B_DIR, vram_mode="auto", dtype=torch.bfloat16)
    ids = bb.tokenizer("Hello world safety check", return_tensors="pt").input_ids
    test_layers = [0, 1, 14, bb.num_hidden_layers - 1, bb.num_hidden_layers]

    captured = bb.forward_features_only(ids, capture_layers=test_layers)
    bb.clear_hooks()

    dev = next(bb.model.parameters()).device
    with torch.no_grad():
        ref_out = bb.model.model(input_ids=ids.to(dev), output_hidden_states=True, use_cache=False)

    for idx in test_layers:
        diff = (captured[idx].to(dev) - ref_out.hidden_states[idx]).float().abs().max().item()
        assert diff == 0.0, f"Hook layer {idx} differed from HF hidden_states[{idx}] by {diff}"
