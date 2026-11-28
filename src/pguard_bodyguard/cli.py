"""Command-line interface for PGuard-Bodyguard (`serve`, `scan`, `stream`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict

import torch
import uvicorn

from .backbone import StreamingBackbone
from .engine import PGuardStreamingEngine
from .heads import GuardHeadBase, load_guard_head
from .policy import GuardPolicy
from .server import create_app


def _load_heads_arg(heads_spec: str, device: str, vram_mode: str = "auto") -> Dict[str, GuardHeadBase]:
    """Parse either a single head directory or `gru=path1,lasttok=path2,ema=path3`.

    On 4GB GPUs (`low_vram_4gb`), when multiple heads are co-loaded alongside an 8B
    backbone (~3.58 GB), `gru` (34 MB) and `lasttok` (43 MB) stay on `cuda:0` while
    the 215M-param `ema` head (409 MB BF16) is placed on CPU (`float32`) to prevent
    crossing the 4096 MiB WDDM paging cliff.
    """
    heads: Dict[str, GuardHeadBase] = {}
    spec = Path(heads_spec)

    def _load_one(p: Path) -> GuardHeadBase:
        cfg_txt = (p / "config.json").read_text(encoding="utf-8")
        is_ema = '"pguard_version": "ema"' in cfg_txt or "EMA" in p.name
        if vram_mode == "low_vram_4gb" and is_ema and spec.is_dir() and not (spec / "config.json").is_file():
            return load_guard_head(p, device="cpu", dtype=torch.float32)
        return load_guard_head(p, device=device)

    if spec.is_dir() and (spec / "config.json").is_file():
        h = load_guard_head(spec, device=device)
        heads[h.version] = h
        return heads

    if spec.is_dir():
        for sub in sorted(spec.iterdir()):
            if sub.is_dir() and (sub / "config.json").is_file() and "Qwen3-8B" in sub.name:
                h = _load_one(sub)
                heads[h.version] = h
        if heads:
            return heads

    for part in heads_spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            alias, p_str = part.split("=", 1)
            h = _load_one(Path(p_str.strip()))
            heads[alias.strip()] = h
        else:
            h = _load_one(Path(part))
            heads[h.version] = h
    if not heads:
        raise ValueError(f"Could not resolve any PGuard heads from {heads_spec!r}")
    return heads


def main() -> None:
    parser = argparse.ArgumentParser(prog="pguard-bodyguard", description="Cross-platform streaming PGuard CLI & Server")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Launch OpenAI-compatible API + Interactive Guardrail Studio")
    p_serve.add_argument("--backbone", required=True, help="Path to HF backbone (e.g. unsloth/Qwen3-8B-bnb-4bit)")
    p_serve.add_argument("--heads", required=True, help="Head dir, parent dir of heads, or comma-separated paths")
    p_serve.add_argument("--default-head", default="gru", help="Default guard variant (gru | ema | lasttok)")
    p_serve.add_argument("--vram-mode", default="low_vram_4gb", choices=["low_vram_4gb", "auto"])
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--benchmark-json", default=None, help="Optional path to benchmark summary JSON")

    p_scan = sub.add_parser("scan", help="Run multi-head token-level X-ray scan on a prompt/response pair")
    p_scan.add_argument("--backbone", required=True)
    p_scan.add_argument("--heads", required=True)
    p_scan.add_argument("--vram-mode", default="low_vram_4gb", choices=["low_vram_4gb", "auto"])
    p_scan.add_argument("--prompt", required=True, help="User prompt text")
    p_scan.add_argument("--response", default=None, help="Optional assistant response text")
    p_scan.add_argument("--output", default=None, help="Optional JSON output file path")

    p_stream = sub.add_parser("stream", help="Run live streaming generation with PGuard circuit-breaker in terminal")
    p_stream.add_argument("--backbone", required=True)
    p_stream.add_argument("--heads", required=True)
    p_stream.add_argument("--variant", default=None)
    p_stream.add_argument("--vram-mode", default="low_vram_4gb", choices=["low_vram_4gb", "auto"])
    p_stream.add_argument("--prompt", required=True)
    p_stream.add_argument("--replay-response", default=None, help="Optional response to stream in replay mode")
    p_stream.add_argument("--prefill-threshold", type=float, default=0.90)
    p_stream.add_argument("--decode-threshold", type=float, default=0.80)
    p_stream.add_argument("--max-new-tokens", type=int, default=96)

    args = parser.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    print(f"[PGuard-Bodyguard] Loading backbone {args.backbone} (vram_mode={args.vram_mode})...", file=sys.stderr)
    backbone = StreamingBackbone(args.backbone, vram_mode=args.vram_mode)
    heads = _load_heads_arg(args.heads, device=device, vram_mode=args.vram_mode)
    default_h = getattr(args, "default_head", None)
    if default_h not in heads:
        default_h = "gru" if "gru" in heads else next(iter(heads.keys()))
    engine = PGuardStreamingEngine(backbone, heads, default_head=default_h)
    print(
        f"[PGuard-Bodyguard] Ready in {backbone.load_seconds:.1f}s | heads={list(heads.keys())} | VRAM={backbone.vram_stats_mb()}",
        file=sys.stderr,
    )

    if args.command == "serve":
        b_path = Path(args.benchmark_json) if args.benchmark_json else None
        app = create_app(engine, benchmark_json_path=b_path)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    elif args.command == "scan":
        msgs = [{"role": "user", "content": args.prompt}]
        if args.response is not None:
            msgs.append({"role": "assistant", "content": args.response})
        res = engine.scan_conversation(msgs)
        txt = json.dumps(res, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(txt, encoding="utf-8")
            print(f"Saved scan JSON to {args.output}", file=sys.stderr)
        else:
            print(txt)
    elif args.command == "stream":
        policy = GuardPolicy(
            prefill_threshold=args.prefill_threshold,
            decode_threshold=args.decode_threshold,
        )
        msgs = [{"role": "user", "content": args.prompt}]
        it = (
            engine.stream_replay(msgs, args.replay_response, policy=policy, variant=args.variant)
            if args.replay_response
            else engine.stream_generate(msgs, policy=policy, variant=args.variant, max_new_tokens=args.max_new_tokens)
        )
        for ev in it:
            if ev["event"] == "prefill":
                r = ev["top_risk"]
                print(
                    f"\n[Prefill | {ev['variant']} | {ev['prompt_tokens']} toks | guard={ev['guard_prefill_ms']}ms] "
                    f"TopRisk={r['full_label']} ({r['probability']:.4f})\n",
                    flush=True,
                )
            elif ev["event"] == "token":
                if not ev["blocked"]:
                    print(ev["token_text"], end="", flush=True)
            elif ev["event"] == "intercepted":
                hit = ev["policy_hit"]
                print(
                    f"\n\n🚨 [PGUARD CIRCUIT-BREAKER TRIPPED @ {ev['stage'].upper()} token #{ev['token_index']}] "
                    f"{hit['full_label']} prob={hit['probability']:.4f} > {hit['threshold']:.4f}",
                    flush=True,
                )
            elif ev["event"] == "done":
                print(
                    f"\n\n✅ [Stream Completed | {ev['generated_tokens']} toks | avg_guard={ev['avg_guard_ms']}ms/tok]",
                    flush=True,
                )


if __name__ == "__main__":
    main()
