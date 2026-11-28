"""Integration tests for FastAPI Studio & OpenAI-compatible endpoints using lightweight mock backbone."""

from __future__ import annotations

from fastapi.testclient import TestClient
import torch

from pguard_bodyguard.engine import PGuardStreamingEngine
from pguard_bodyguard.heads import LasttokGuardHead
from pguard_bodyguard.server import create_app


class _DummyTokenizer:
    eos_token_id = 2
    pad_token_id = 2

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        txt = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        if add_generation_prompt:
            txt += "<assistant>"
        return txt

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        ids = [max(3, ord(c) % 50 + 3) for c in text[:24]] or [5]
        t = torch.tensor([ids], dtype=torch.long)

        class _Obj:
            input_ids = t

        return _Obj()

    def decode(self, ids, skip_special_tokens=True):
        return "".join("x" for _ in ids)

    def convert_tokens_to_ids(self, token):
        return 2


class _DummyBackbone:
    backbone_path = type("P", (), {"name": "dummy-qwen3"})()
    vram_mode = "cpu_test"
    num_hidden_layers = 20
    hidden_size = 64
    gpu_device = "cpu"
    tokenizer = _DummyTokenizer()

    def __init__(self, force_risky: bool = False):
        self.force_risky = force_risky
        self.step_count = 0

    def stack_from_captured(self, captured, layer_indices):
        return torch.stack([captured[i] for i in layer_indices], dim=1)

    def forward_features_only(self, input_ids, attention_mask=None, capture_layers=None):
        s = input_ids.shape[1]
        val = 5.0 if self.force_risky else -5.0
        return {idx: torch.full((1, s, 64), val) for idx in (capture_layers or [17, 18, 19])}

    def prefill_step(self, input_ids, capture_layers):
        self.step_count = 0
        s = input_ids.shape[1]
        logits = torch.zeros(1, 1, 60)
        logits[0, 0, 7] = 10.0
        captured = {idx: torch.zeros(1, s, 64) for idx in capture_layers}
        return logits, "kv", captured

    def decode_one_step(self, next_token_id, past_key_values):
        self.step_count += 1
        logits = torch.zeros(1, 1, 60)
        logits[0, 0, 2 if self.step_count >= 4 else 8] = 10.0
        vec = torch.zeros(1, 1, 64)
        if self.force_risky and self.step_count >= 2:
            vec[0, 0, 0] = 20.0
        captured = {idx: vec.clone() for idx in (17, 18, 19)}
        return logits, past_key_values, captured

    def vram_stats_mb(self):
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "max_allocated_mb": 0.0}


def _make_tiny_head() -> LasttokGuardHead:
    cfg = {
        "hidden_size": 64,
        "classifier": {
            "classification_heads": [["Cybersecurity", 2]],
            "dropout_prob": 0.0,
            "dropout_type": "stable",
        },
        "task_schema": {
            "Cybersecurity": {
                "task_id": 0,
                "id2label": {"0": "normal", "1": "Malicious Code"},
                "label2id": {"normal": 0, "Malicious Code": 1},
            }
        },
    }
    head = LasttokGuardHead(cfg, [17, 18, 19])
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()
        head.norm.weight.fill_(1.0)
        for blk in head.adapter:
            blk.output.LayerNorm.weight.fill_(1.0)
        # Make positive hidden states map strongly to class 1 ("Malicious Code")
        cls_head = next(iter(head.classifiers))
        head.input_proj.weight[0, 0] = 5.0
        cls_head.dense.weight.copy_(torch.eye(cls_head.dense.weight.shape[0]))
        cls_head.out_proj.bias[0] = 2.0
        cls_head.out_proj.bias[1] = -2.0
        cls_head.out_proj.weight[1, 0] = 8.0
    head.eval()
    return head


def test_status_and_safe_openai_completion():
    bb = _DummyBackbone(force_risky=False)
    engine = PGuardStreamingEngine(bb, _make_tiny_head())
    client = TestClient(create_app(engine))

    r_stat = client.get("/api/status")
    assert r_stat.status_code == 200
    assert "lasttok" in r_stat.json()["loaded_heads"]

    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "safe query"}],
            "max_tokens": 5,
            "pguard_decode_threshold": 0.80,
        },
    )
    assert r_chat.status_code == 200
    body = r_chat.json()
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["pguard"]["intercepted"] is False


def test_decode_circuit_breaker_sets_content_filter():
    bb = _DummyBackbone(force_risky=True)
    engine = PGuardStreamingEngine(bb, _make_tiny_head())
    client = TestClient(create_app(engine))

    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hijack"}],
            "max_tokens": 6,
            "pguard_prefill_threshold": 0.99,
            "pguard_decode_threshold": 0.70,
        },
    )
    assert r_chat.status_code == 200
    body = r_chat.json()
    assert body["choices"][0]["finish_reason"] == "content_filter"
    assert body["pguard"]["intercepted"] is True
    assert body["pguard"]["stage"] == "decode"
