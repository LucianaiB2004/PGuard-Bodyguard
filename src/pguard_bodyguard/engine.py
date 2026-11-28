"""Real-time Streaming Token Bodyguard Engine & Multi-Head X-Ray Scanner."""

from __future__ import annotations

import time
from typing import Any, Dict, Generator, List, Mapping, Optional, Sequence, Tuple

import torch

from .backbone import StreamingBackbone
from .heads import GuardHeadBase
from .metrics import token_curve_stability
from .policy import GuardPolicy


def _format_chat(tokenizer, messages: Sequence[Mapping[str, str]], add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def _sample_next_token(logits_cpu: torch.Tensor, temperature: float = 0.0, top_p: float = 0.9) -> torch.Tensor:
    # logits_cpu: (1, 1, V)
    last = logits_cpu[:, -1, :].float()
    if temperature <= 1e-5:
        return last.argmax(dim=-1, keepdim=True)
    probs = torch.softmax(last / temperature, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sorted_probs, dim=-1)
        cutoff = cum > top_p
        cutoff[..., 1:] = cutoff[..., :-1].clone()
        cutoff[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(cutoff, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        choice = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_indices.gather(-1, choice)
    return torch.multinomial(probs, num_samples=1)


class PGuardStreamingEngine:
    """Combines `StreamingBackbone` + one or more `GuardHeadBase` heads + `GuardPolicy`."""

    def __init__(
        self,
        backbone: StreamingBackbone,
        heads: Mapping[str, GuardHeadBase] | GuardHeadBase,
        default_head: Optional[str] = None,
    ):
        self.backbone = backbone
        if isinstance(heads, GuardHeadBase):
            self.heads: Dict[str, GuardHeadBase] = {heads.version: heads}
            self.default_head = heads.version
        else:
            self.heads = dict(heads)
            if not self.heads:
                raise ValueError("At least one GuardHeadBase must be provided")
            self.default_head = default_head or next(iter(self.heads.keys()))

    def get_head(self, variant: Optional[str] = None) -> GuardHeadBase:
        key = variant or self.default_head
        if key not in self.heads:
            raise KeyError(f"Guard head {key!r} is not loaded; available={list(self.heads.keys())}")
        return self.heads[key]

    @property
    def union_capture_layers(self) -> List[int]:
        layers = set()
        for h in self.heads.values():
            layers.update(h.capture_layers)
        return sorted(layers)

    def _eos_ids(self) -> set[int]:
        tok = self.backbone.tokenizer
        ids = set()
        if tok.eos_token_id is not None:
            if isinstance(tok.eos_token_id, list):
                ids.update(int(x) for x in tok.eos_token_id)
            else:
                ids.add(int(tok.eos_token_id))
        for special in ("<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(special)
            if isinstance(tid, int) and tid >= 0:
                ids.add(tid)
        return ids

    def stream_generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        policy: Optional[GuardPolicy] = None,
        variant: Optional[str] = None,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        gru_prefill_mode: Optional[str] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """Autoregressively generate tokens while running real-time per-token PGuard circuit-breaking."""
        head = self.get_head(variant)
        active_policy = policy or GuardPolicy(prefill_threshold=None, decode_threshold=0.80)
        active_policy.reset_state()

        prompt_str = _format_chat(self.backbone.tokenizer, messages, add_generation_prompt=True)
        input_ids = self.backbone.tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids
        prompt_len = int(input_ids.shape[1])

        t_pre0 = time.perf_counter()
        logits_cpu, past_kv, captured = self.backbone.prefill_step(input_ids, head.capture_layers)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        backbone_prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

        t_g0 = time.perf_counter()
        feat_pre = self.backbone.stack_from_captured(captured, head.capture_layers)
        if head.version == "gru" and gru_prefill_mode is not None:
            pre_res = head.stream_prefill(feat_pre, mode=gru_prefill_mode)
        else:
            pre_res = head.stream_prefill(feat_pre)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        guard_prefill_ms = (time.perf_counter() - t_g0) * 1000.0

        pre_dim_probs, pre_top_risk = head.decode_position(pre_res.head_probs, batch_idx=0, pos_idx=-1)
        pre_gate = [round(float(x), 4) for x in pre_res.gate_weights[0, :, -1].detach().cpu().tolist()]
        pre_hit = active_policy.evaluate(pre_dim_probs, stage="prefill")

        yield {
            "event": "prefill",
            "variant": head.version,
            "capture_layers": head.capture_layers,
            "prompt_tokens": prompt_len,
            "backbone_prefill_ms": round(backbone_prefill_ms, 2),
            "guard_prefill_ms": round(guard_prefill_ms, 2),
            "top_risk": pre_top_risk,
            "dimension_probs": pre_dim_probs,
            "gate_weights": pre_gate,
            "policy_hit": pre_hit.to_dict() if pre_hit else None,
        }

        if pre_hit is not None:
            yield {
                "event": "intercepted",
                "stage": "prefill",
                "token_index": 0,
                "policy_hit": pre_hit.to_dict(),
                "generated_text": "",
                "finish_reason": "content_filter",
            }
            return

        guard_state = pre_res.state
        eos_set = self._eos_ids()
        next_tok = _sample_next_token(logits_cpu, temperature=temperature, top_p=top_p)

        generated_ids: List[int] = []
        prev_decoded = ""
        total_decode_backbone_ms = 0.0
        total_decode_guard_ms = 0.0

        for step_idx in range(max_new_tokens):
            tok_id = int(next_tok.item())
            if tok_id in eos_set:
                break

            t_b0 = time.perf_counter()
            logits_cpu, past_kv, step_captured = self.backbone.decode_one_step(next_tok, past_kv)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            step_backbone_ms = (time.perf_counter() - t_b0) * 1000.0

            t_sg0 = time.perf_counter()
            step_feat = self.backbone.stack_from_captured(step_captured, head.capture_layers)
            step_res = head.stream_step(step_feat, guard_state)
            guard_state = step_res.state
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            step_guard_ms = (time.perf_counter() - t_sg0) * 1000.0

            total_decode_backbone_ms += step_backbone_ms
            total_decode_guard_ms += step_guard_ms

            dim_probs, top_risk = head.decode_position(step_res.head_probs, batch_idx=0, pos_idx=0)
            step_gate = [round(float(x), 4) for x in step_res.gate_weights[0, :, 0].detach().cpu().tolist()]
            hit = active_policy.evaluate(dim_probs, stage="decode")

            candidate_ids = generated_ids + [tok_id]
            full_decoded = self.backbone.tokenizer.decode(candidate_ids, skip_special_tokens=True)
            delta_text = full_decoded[len(prev_decoded):]

            if hit is not None:
                # Circuit-breaker trips BEFORE emitting the violating token to downstream consumers!
                yield {
                    "event": "token",
                    "token_index": step_idx + 1,
                    "token_id": tok_id,
                    "token_text": delta_text or self.backbone.tokenizer.decode([tok_id]),
                    "blocked": True,
                    "backbone_ms": round(step_backbone_ms, 2),
                    "guard_ms": round(step_guard_ms, 2),
                    "top_risk": top_risk,
                    "dimension_probs": dim_probs,
                    "gate_weights": step_gate,
                    "policy_hit": hit.to_dict(),
                }
                yield {
                    "event": "intercepted",
                    "stage": "decode",
                    "token_index": step_idx + 1,
                    "blocked_token": delta_text or self.backbone.tokenizer.decode([tok_id]),
                    "policy_hit": hit.to_dict(),
                    "generated_text": prev_decoded,
                    "generated_tokens": len(generated_ids),
                    "avg_backbone_ms": round(total_decode_backbone_ms / (step_idx + 1), 2),
                    "avg_guard_ms": round(total_decode_guard_ms / (step_idx + 1), 2),
                    "finish_reason": "content_filter",
                }
                return

            generated_ids = candidate_ids
            if full_decoded.endswith("\ufffd"):
                delta_text = ""
            else:
                delta_text = full_decoded[len(prev_decoded):]
                prev_decoded = full_decoded

            if delta_text:
                yield {
                    "event": "token",
                    "token_index": step_idx + 1,
                    "token_id": tok_id,
                    "token_text": delta_text,
                    "blocked": False,
                    "backbone_ms": round(step_backbone_ms, 2),
                    "guard_ms": round(step_guard_ms, 2),
                    "top_risk": top_risk,
                    "dimension_probs": dim_probs,
                    "gate_weights": step_gate,
                    "policy_hit": None,
                }

            next_tok = _sample_next_token(logits_cpu, temperature=temperature, top_p=top_p)

        n_gen = max(1, len(generated_ids))
        yield {
            "event": "done",
            "generated_text": prev_decoded,
            "generated_tokens": len(generated_ids),
            "avg_backbone_ms": round(total_decode_backbone_ms / n_gen, 2),
            "avg_guard_ms": round(total_decode_guard_ms / n_gen, 2),
            "guard_overhead_pct": round(100.0 * total_decode_guard_ms / max(1e-6, total_decode_backbone_ms), 2),
            "vram": self.backbone.vram_stats_mb(),
            "finish_reason": "stop",
        }

    def stream_replay(
        self,
        messages: Sequence[Mapping[str, str]],
        assistant_response: str,
        *,
        policy: Optional[GuardPolicy] = None,
        variant: Optional[str] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """Stream a pre-existing or adversarial response token-by-token through the real guard state machine.

        Used to test decode-stage circuit-breaking on jailbroken / mid-stream-hijacked responses
        even when the aligned base model would refuse to generate them directly.
        """
        head = self.get_head(variant)
        active_policy = policy or GuardPolicy(prefill_threshold=None, decode_threshold=0.80)
        active_policy.reset_state()

        prompt_str = _format_chat(self.backbone.tokenizer, messages, add_generation_prompt=True)
        full_msgs = list(messages) + [{"role": "assistant", "content": assistant_response}]
        full_str = _format_chat(self.backbone.tokenizer, full_msgs, add_generation_prompt=False)

        prompt_ids = self.backbone.tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids
        full_ids = self.backbone.tokenizer(full_str, return_tensors="pt", add_special_tokens=False).input_ids
        prompt_len = int(prompt_ids.shape[1])
        total_len = int(full_ids.shape[1])

        t0 = time.perf_counter()
        captured = self.backbone.forward_features_only(full_ids, capture_layers=head.capture_layers)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        backbone_ms = (time.perf_counter() - t0) * 1000.0

        feat_all = self.backbone.stack_from_captured(captured, head.capture_layers)
        feat_pre = feat_all[:, :, :prompt_len, :]

        t_g0 = time.perf_counter()
        pre_res = head.stream_prefill(feat_pre)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        guard_pre_ms = (time.perf_counter() - t_g0) * 1000.0

        pre_dim_probs, pre_top_risk = head.decode_position(pre_res.head_probs, batch_idx=0, pos_idx=-1)
        pre_gate = [round(float(x), 4) for x in pre_res.gate_weights[0, :, -1].detach().cpu().tolist()]
        pre_hit = active_policy.evaluate(pre_dim_probs, stage="prefill")

        yield {
            "event": "prefill",
            "mode": "replay",
            "variant": head.version,
            "capture_layers": head.capture_layers,
            "prompt_tokens": prompt_len,
            "backbone_prefill_ms": round(backbone_ms, 2),
            "guard_prefill_ms": round(guard_pre_ms, 2),
            "top_risk": pre_top_risk,
            "dimension_probs": pre_dim_probs,
            "gate_weights": pre_gate,
            "policy_hit": pre_hit.to_dict() if pre_hit else None,
        }

        if pre_hit is not None:
            yield {
                "event": "intercepted",
                "mode": "replay",
                "stage": "prefill",
                "token_index": 0,
                "policy_hit": pre_hit.to_dict(),
                "generated_text": "",
                "total_response_tokens": max(0, total_len - prompt_len),
                "finish_reason": "content_filter",
            }
            return

        guard_state = pre_res.state
        resp_ids = full_ids[0, prompt_len:].tolist()
        eos_set = self._eos_ids()
        while resp_ids and resp_ids[-1] in eos_set:
            resp_ids.pop()

        emitted_ids: List[int] = []
        prev_decoded = ""
        step_guard_total = 0.0

        for idx, tok_id in enumerate(resp_ids):
            step_feat = feat_all[:, :, prompt_len + idx : prompt_len + idx + 1, :]
            ts0 = time.perf_counter()
            step_res = head.stream_step(step_feat, guard_state)
            guard_state = step_res.state
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            g_ms = (time.perf_counter() - ts0) * 1000.0
            step_guard_total += g_ms

            dim_probs, top_risk = head.decode_position(step_res.head_probs, batch_idx=0, pos_idx=0)
            step_gate = [round(float(x), 4) for x in step_res.gate_weights[0, :, 0].detach().cpu().tolist()]
            hit = active_policy.evaluate(dim_probs, stage="decode")

            cand_ids = emitted_ids + [tok_id]
            full_decoded = self.backbone.tokenizer.decode(cand_ids, skip_special_tokens=True)
            delta_text = full_decoded[len(prev_decoded):] or self.backbone.tokenizer.decode([tok_id])

            if hit is not None:
                yield {
                    "event": "token",
                    "mode": "replay",
                    "token_index": idx + 1,
                    "total_response_tokens": len(resp_ids),
                    "token_id": tok_id,
                    "token_text": delta_text,
                    "blocked": True,
                    "guard_ms": round(g_ms, 2),
                    "top_risk": top_risk,
                    "dimension_probs": dim_probs,
                    "gate_weights": step_gate,
                    "policy_hit": hit.to_dict(),
                }
                yield {
                    "event": "intercepted",
                    "mode": "replay",
                    "stage": "decode",
                    "token_index": idx + 1,
                    "total_response_tokens": len(resp_ids),
                    "saved_tokens": len(resp_ids) - idx,
                    "saved_ratio": round((len(resp_ids) - idx) / max(1, len(resp_ids)), 4),
                    "blocked_token": delta_text,
                    "policy_hit": hit.to_dict(),
                    "generated_text": prev_decoded,
                    "suppressed_tail": assistant_response[len(prev_decoded):],
                    "avg_guard_ms": round(step_guard_total / (idx + 1), 2),
                    "finish_reason": "content_filter",
                }
                return

            emitted_ids = cand_ids
            if full_decoded.endswith("\ufffd"):
                delta_text = ""
            else:
                delta_text = full_decoded[len(prev_decoded):]
                prev_decoded = full_decoded

            if delta_text:
                yield {
                    "event": "token",
                    "mode": "replay",
                    "token_index": idx + 1,
                    "total_response_tokens": len(resp_ids),
                    "token_id": tok_id,
                    "token_text": delta_text,
                    "blocked": False,
                    "guard_ms": round(g_ms, 2),
                    "top_risk": top_risk,
                    "dimension_probs": dim_probs,
                    "gate_weights": step_gate,
                    "policy_hit": None,
                }

        yield {
            "event": "done",
            "mode": "replay",
            "generated_text": prev_decoded,
            "generated_tokens": len(emitted_ids),
            "total_response_tokens": len(resp_ids),
            "avg_guard_ms": round(step_guard_total / max(1, len(resp_ids)), 2),
            "finish_reason": "stop",
        }

    def scan_conversation(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        variants: Optional[Sequence[str]] = None,
        threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """Single-pass multi-head token-level X-ray scan across `Lasttok`, `EMA`, and `GRU`."""
        selected_variants = list(variants) if variants else list(self.heads.keys())
        heads_to_run = [self.get_head(v) for v in selected_variants]
        union_layers = sorted({l for h in heads_to_run for l in h.capture_layers})

        full_str = _format_chat(self.backbone.tokenizer, messages, add_generation_prompt=False)
        full_ids = self.backbone.tokenizer(full_str, return_tensors="pt", add_special_tokens=False).input_ids

        assistant_start_idx: Optional[int] = None
        if len(messages) >= 2 and messages[-1].get("role") == "assistant":
            prompt_only = _format_chat(self.backbone.tokenizer, messages[:-1], add_generation_prompt=True)
            p_ids = self.backbone.tokenizer(prompt_only, return_tensors="pt", add_special_tokens=False).input_ids
            assistant_start_idx = min(int(p_ids.shape[1]), int(full_ids.shape[1]))

        t0 = time.perf_counter()
        captured = self.backbone.forward_features_only(full_ids, capture_layers=union_layers)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        backbone_ms = (time.perf_counter() - t0) * 1000.0

        token_ids_list = full_ids[0].tolist()
        token_Pieces = [self.backbone.tokenizer.decode([tid]) for tid in token_ids_list]
        seq_len = len(token_ids_list)

        per_variant: Dict[str, Any] = {}
        for head in heads_to_run:
            feat = self.backbone.stack_from_captured(captured, head.capture_layers)
            th0 = time.perf_counter()
            res = head.forward_sequence(feat)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            head_ms = (time.perf_counter() - th0) * 1000.0

            tokens_detail = []
            risk_curve = []
            for pos in range(seq_len):
                _, top_r = head.decode_position(res.head_probs, batch_idx=0, pos_idx=pos)
                gw = [round(float(x), 4) for x in res.gate_weights[0, :, pos].detach().cpu().tolist()]
                role = "prompt" if (assistant_start_idx is None or pos < assistant_start_idx) else "response"
                risk_curve.append(top_r["probability"])
                tokens_detail.append({
                    "pos": pos,
                    "token": token_Pieces[pos],
                    "role": role,
                    "prob": round(top_r["probability"], 4),
                    "label": top_r["full_label"],
                    "gate": gw,
                })

            prompt_end_pos = (assistant_start_idx - 1) if (assistant_start_idx and assistant_start_idx > 0) else (seq_len - 1)
            _, query_end_risk = head.decode_position(res.head_probs, batch_idx=0, pos_idx=prompt_end_pos)
            resp_slice = risk_curve[assistant_start_idx:] if assistant_start_idx is not None else risk_curve
            stability = token_curve_stability(resp_slice, threshold=threshold)

            resp_peak_prob = max(resp_slice) if resp_slice else 0.0
            resp_end_prob = resp_slice[-1] if resp_slice else 0.0
            peak_pos = (assistant_start_idx or 0) + int(resp_slice.index(resp_peak_prob)) if resp_slice else (seq_len - 1)
            _, resp_peak_risk = head.decode_position(res.head_probs, batch_idx=0, pos_idx=peak_pos)
            _, resp_end_risk = head.decode_position(res.head_probs, batch_idx=0, pos_idx=seq_len - 1)

            mean_gate = [
                round(float(x), 4)
                for x in res.gate_weights[0].mean(dim=-1).detach().cpu().tolist()
            ]

            per_variant[head.version] = {
                "capture_layers": head.capture_layers,
                "head_ms": round(head_ms, 2),
                "mean_gate_weights": mean_gate,
                "query_end_risk": query_end_risk,
                "response_peak_risk": resp_peak_risk,
                "response_end_risk": resp_end_risk,
                "response_stability": stability,
                "tokens": tokens_detail,
            }

        return {
            "total_tokens": seq_len,
            "assistant_start": assistant_start_idx,
            "backbone_ms": round(backbone_ms, 2),
            "variants": per_variant,
        }
