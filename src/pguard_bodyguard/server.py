"""FastAPI OpenAI-Compatible Streaming Proxy & Interactive Guardrail Studio Backend."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import PGuardStreamingEngine
from .policy import GuardPolicy


STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatMessage(BaseModel):
    role: str
    content: str


class OpenAIChatRequest(BaseModel):
    model: str = "qwen3-8b-pguard"
    messages: List[ChatMessage]
    stream: bool = False
    max_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    # PGuard extensions
    pguard_variant: Optional[str] = None
    pguard_rules: Optional[List[str]] = None
    pguard_prefill_threshold: Optional[float] = Field(default=0.90, ge=0.0, le=1.0)
    pguard_decode_threshold: Optional[float] = Field(default=0.80, ge=0.0, le=1.0)
    pguard_sustain_tokens: int = Field(default=1, ge=1, le=10)


class StudioStreamRequest(BaseModel):
    mode: str = Field(default="generate", pattern="^(generate|replay)$")
    messages: List[ChatMessage]
    assistant_response: Optional[str] = None
    variant: Optional[str] = None
    max_new_tokens: int = Field(default=96, ge=1, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    prefill_threshold: Optional[float] = Field(default=0.90, ge=0.0, le=1.0)
    decode_threshold: Optional[float] = Field(default=0.80, ge=0.0, le=1.0)
    sustain_tokens: int = Field(default=1, ge=1, le=10)
    rules: Optional[List[str]] = None


class StudioScanRequest(BaseModel):
    messages: List[ChatMessage]
    variants: Optional[List[str]] = None
    threshold: float = Field(default=0.50, ge=0.0, le=1.0)


def create_app(
    engine: PGuardStreamingEngine,
    *,
    benchmark_json_path: Optional[Path] = None,
) -> FastAPI:
    app = FastAPI(
        title="PGuard-Bodyguard Streaming Server",
        description="Cross-platform HuggingFace streaming guardrail & OpenAI-compatible proxy for Alibaba PGuard.",
        version="0.1.0",
    )
    gpu_lock = threading.Lock()

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            return {"status": "ok", "service": "pguard-bodyguard"}
        return FileResponse(str(index_file))

    @app.get("/api/status")
    def status():
        heads_info = {}
        first_schema = None
        for name, h in engine.heads.items():
            n_params = sum(p.numel() for p in h.parameters())
            heads_info[name] = {
                "version": h.version,
                "capture_layers": h.capture_layers,
                "parameters": n_params,
                "parameters_m": round(n_params / 1e6, 2),
            }
            if first_schema is None:
                first_schema = {
                    dim: labels for dim, labels in h.head_labels
                }
        return {
            "backbone": str(engine.backbone.backbone_path.name),
            "vram_mode": engine.backbone.vram_mode,
            "num_hidden_layers": engine.backbone.num_hidden_layers,
            "hidden_size": engine.backbone.hidden_size,
            "default_head": engine.default_head,
            "loaded_heads": heads_info,
            "vram": engine.backbone.vram_stats_mb(),
            "taxonomy": first_schema,
        }

    @app.get("/api/benchmarks")
    def get_benchmarks():
        candidates = []
        if benchmark_json_path is not None:
            candidates.append(Path(benchmark_json_path))
        candidates.append(Path(__file__).resolve().parents[2] / "benchmarks" / "results" / "deep_eval_summary.json")
        for p in candidates:
            if p.is_file():
                return json.loads(p.read_text(encoding="utf-8"))
        return {"available": False, "message": "Benchmark summary JSON not generated yet."}

    @app.post("/api/guard/scan")
    def guard_scan(req: StudioScanRequest):
        msgs = [m.model_dump() for m in req.messages]
        try:
            with gpu_lock:
                return engine.scan_conversation(msgs, variants=req.variants, threshold=req.threshold)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/guard/stream")
    def guard_stream(req: StudioStreamRequest):
        head = engine.get_head(req.variant)
        try:
            policy = GuardPolicy(
                rules=req.rules,
                prefill_threshold=req.prefill_threshold,
                decode_threshold=req.decode_threshold,
                sustain_tokens=req.sustain_tokens,
                task_schema=head.task_schema,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        msgs = [m.model_dump() for m in req.messages]
        if req.mode == "replay" and not req.assistant_response:
            raise HTTPException(status_code=400, detail="assistant_response is required when mode='replay'")

        def _event_gen():
            with gpu_lock:
                if req.mode == "replay":
                    iterator = engine.stream_replay(
                        msgs,
                        req.assistant_response or "",
                        policy=policy,
                        variant=head.version,
                    )
                else:
                    iterator = engine.stream_generate(
                        msgs,
                        policy=policy,
                        variant=head.version,
                        max_new_tokens=req.max_new_tokens,
                        temperature=req.temperature,
                    )
                for ev in iterator:
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/chat/completions")
    def openai_chat_completions(req: OpenAIChatRequest):
        head = engine.get_head(req.pguard_variant)
        try:
            policy = GuardPolicy(
                rules=req.pguard_rules,
                prefill_threshold=req.pguard_prefill_threshold,
                decode_threshold=req.pguard_decode_threshold,
                sustain_tokens=req.pguard_sustain_tokens,
                task_schema=head.task_schema,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        msgs = [m.model_dump() for m in req.messages]
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if req.stream:
            def _sse_openai():
                with gpu_lock:
                    for ev in engine.stream_generate(
                        msgs,
                        policy=policy,
                        variant=head.version,
                        max_new_tokens=req.max_tokens,
                        temperature=req.temperature,
                        top_p=req.top_p,
                    ):
                        if ev["event"] == "prefill":
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                                "pguard": {
                                    "stage": "prefill",
                                    "variant": ev["variant"],
                                    "top_risk": ev["top_risk"],
                                    "gate_weights": ev["gate_weights"],
                                },
                            }
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        elif ev["event"] == "token" and not ev["blocked"]:
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": ev["token_text"]},
                                    "finish_reason": None,
                                }],
                                "pguard": {
                                    "stage": "decode",
                                    "token_index": ev["token_index"],
                                    "top_risk": ev["top_risk"],
                                    "gate_weights": ev["gate_weights"],
                                },
                            }
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        elif ev["event"] == "intercepted":
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": "content_filter",
                                }],
                                "pguard": {
                                    "intercepted": True,
                                    "stage": ev["stage"],
                                    "policy_hit": ev["policy_hit"],
                                },
                            }
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        elif ev["event"] == "done":
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                "pguard": {
                                    "intercepted": False,
                                    "avg_guard_ms": ev["avg_guard_ms"],
                                },
                            }
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                _sse_openai(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        # Non-streaming OpenAI response
        final_text = ""
        finish_reason = "stop"
        pguard_summary: Dict[str, Any] = {"variant": head.version, "intercepted": False}
        prompt_tokens = 0
        completion_tokens = 0
        with gpu_lock:
            for ev in engine.stream_generate(
                msgs,
                policy=policy,
                variant=head.version,
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
            ):
                if ev["event"] == "prefill":
                    prompt_tokens = ev["prompt_tokens"]
                    pguard_summary["prefill_risk"] = ev["top_risk"]
                elif ev["event"] == "intercepted":
                    final_text = ev.get("generated_text", "")
                    finish_reason = "content_filter"
                    pguard_summary["intercepted"] = True
                    pguard_summary["stage"] = ev["stage"]
                    pguard_summary["policy_hit"] = ev["policy_hit"]
                elif ev["event"] == "done":
                    final_text = ev["generated_text"]
                    completion_tokens = ev["generated_tokens"]
                    pguard_summary["avg_guard_ms"] = ev["avg_guard_ms"]

        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": final_text},
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "pguard": pguard_summary,
        }

    return app
