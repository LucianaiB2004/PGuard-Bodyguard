"""HuggingFace streaming backbone with 4GB Low-VRAM Activation Bridge & selective layer hooks."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate.hooks import remove_hook_from_module
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def _find_safetensors_files(model_dir: Path) -> List[Path]:
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    return files


def _load_single_tensor_from_dir(model_dir: Path, tensor_name: str) -> torch.Tensor:
    for st_path in _find_safetensors_files(model_dir):
        with safe_open(str(st_path), framework="pt", device="cpu") as handle:
            if tensor_name in handle.keys():
                return handle.get_tensor(tensor_name)
    raise KeyError(f"Tensor {tensor_name!r} not found in {model_dir}")


class StreamingBackbone:
    """Frozen CausalLM wrapper providing KV-cached streaming + selective hidden-state capture.

    `vram_mode`:
    - `"low_vram_4gb"`: Keeps all Transformer decoder layers on `cuda:0` (~3.58 GB for
      `Qwen3-8B-bnb-4bit`) while placing `embed_tokens` and `lm_head` cleanly on CPU
      without `accelerate`'s `AlignDevicesHook` (which otherwise copies 1.24 GB of
      `lm_head.weight` onto GPU at every decode step, causing WDDM spillover and
      8.6x slowdown on 4GB GPUs).
    - `"auto"`: Standard HuggingFace `device_map="auto"` (suitable for 0.6B models
      or >=16GB GPUs).
    """

    def __init__(
        self,
        backbone_path: str | Path,
        *,
        vram_mode: str = "low_vram_4gb",
        dtype: torch.dtype = torch.bfloat16,
        gpu_device: str = "cuda:0",
    ):
        self.backbone_path = Path(backbone_path)
        self.vram_mode = vram_mode
        self.dtype = dtype
        self.gpu_device = gpu_device if torch.cuda.is_available() else "cpu"

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.backbone_path), trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        cfg = AutoConfig.from_pretrained(str(self.backbone_path), trust_remote_code=True)
        self.num_hidden_layers: int = int(cfg.num_hidden_layers)
        self.hidden_size: int = int(cfg.hidden_size)
        self._manual_cpu_bridge = False
        self._lm_head_cpu_weight: Optional[torch.Tensor] = None
        self._lm_head_cpu_bias: Optional[torch.Tensor] = None

        has_quant = hasattr(cfg, "quantization_config") and cfg.quantization_config is not None
        if vram_mode == "low_vram_4gb" and torch.cuda.is_available() and has_quant:
            if isinstance(cfg.quantization_config, dict):
                cfg.quantization_config["llm_int8_enable_fp32_cpu_offload"] = True
            else:
                setattr(cfg.quantization_config, "llm_int8_enable_fp32_cpu_offload", True)

            dmap: Dict[str, int | str] = {
                "model.embed_tokens": "cpu",
                "model.norm": 0,
                "model.rotary_emb": 0,
                "lm_head": "cpu",
            }
            for i in range(self.num_hidden_layers):
                dmap[f"model.layers.{i}"] = 0

            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.backbone_path),
                config=cfg,
                device_map=dmap,
                dtype=dtype,
                trust_remote_code=True,
            )
            self._install_cpu_activation_bridge()
        else:
            device_map = "auto" if torch.cuda.is_available() else "cpu"
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.backbone_path),
                config=cfg,
                device_map=device_map,
                dtype=dtype if torch.cuda.is_available() else torch.float32,
                trust_remote_code=True,
            )

        self.model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.load_seconds = time.perf_counter() - t0

        self._captured: Dict[int, torch.Tensor] = {}
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._active_layers: Set[int] = set()

    def _install_cpu_activation_bridge(self) -> None:
        """Replace `AlignDevicesHook` on `embed_tokens` and `lm_head` with 8KB activation transfers."""
        remove_hook_from_module(self.model.model.embed_tokens)
        remove_hook_from_module(self.model.lm_head)

        emb_w = _load_single_tensor_from_dir(self.backbone_path, "model.embed_tokens.weight")
        try:
            lm_w = _load_single_tensor_from_dir(self.backbone_path, "lm_head.weight")
        except KeyError:
            lm_w = emb_w

        self.model.model.embed_tokens = nn.Embedding.from_pretrained(emb_w, freeze=True)
        self._lm_head_cpu_weight = lm_w
        try:
            self._lm_head_cpu_bias = _load_single_tensor_from_dir(self.backbone_path, "lm_head.bias")
        except KeyError:
            self._lm_head_cpu_bias = None
        self._manual_cpu_bridge = True

    def set_capture_layers(self, layer_indices: Iterable[int]) -> None:
        """Configure exact HF `hidden_states` indices (`0..num_hidden_layers`) to capture."""
        target = set(int(x) for x in layer_indices)
        if target == self._active_layers and self._hooks:
            return
        self.clear_hooks()
        self._active_layers = target
        self._captured.clear()

        for idx in sorted(target):
            if idx < 0 or idx > self.num_hidden_layers:
                raise ValueError(f"Capture layer index {idx} out of range [0, {self.num_hidden_layers}]")
            if idx == 0:
                def _pre_hook(module, args, kwargs):
                    hs = args[0] if args else kwargs.get("hidden_states")
                    self._captured[0] = hs

                self._hooks.append(self.model.model.layers[0].register_forward_pre_hook(_pre_hook, with_kwargs=True))
            elif idx < self.num_hidden_layers:
                layer_mod = self.model.model.layers[idx - 1]

                def _make_layer_hook(slot: int):
                    def _hook(module, args, output):
                        hs = output[0] if isinstance(output, tuple) else output
                        self._captured[slot] = hs
                    return _hook

                self._hooks.append(layer_mod.register_forward_hook(_make_layer_hook(idx)))
            else:
                def _norm_hook(module, args, output):
                    hs = output[0] if isinstance(output, tuple) else output
                    self._captured[self.num_hidden_layers] = hs

                self._hooks.append(self.model.model.norm.register_forward_hook(_norm_hook))

    def clear_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._active_layers.clear()
        self._captured.clear()

    def stack_from_captured(self, captured: Dict[int, torch.Tensor], layer_indices: Sequence[int]) -> torch.Tensor:
        """Stack `(B, len(layer_indices), S, H)` from a captured layer map."""
        missing = [idx for idx in layer_indices if idx not in captured]
        if missing:
            raise RuntimeError(f"Requested layers {missing} were not captured; available={sorted(captured.keys())}")
        tensors = [captured[idx].to(self.gpu_device) for idx in layer_indices]
        return torch.stack(tensors, dim=1)

    @torch.no_grad()
    def forward_features_only(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        capture_layers: Optional[Sequence[int]] = None,
    ) -> Dict[int, torch.Tensor]:
        """Run backbone encoder pass without computing `lm_head` logits."""
        if capture_layers is not None:
            self.set_capture_layers(capture_layers)
        self._captured.clear()

        if self._manual_cpu_bridge:
            ids_cpu = input_ids.to("cpu")
            embeds = self.model.model.embed_tokens(ids_cpu).to(self.gpu_device, dtype=self.dtype, non_blocking=True)
            mask_gpu = attention_mask.to(self.gpu_device) if attention_mask is not None else None
            self.model.model(inputs_embeds=embeds, attention_mask=mask_gpu, use_cache=False)
        else:
            dev = next(self.model.parameters()).device
            ids_dev = input_ids.to(dev)
            mask_dev = attention_mask.to(dev) if attention_mask is not None else None
            self.model.model(input_ids=ids_dev, attention_mask=mask_dev, use_cache=False)

        return dict(self._captured)

    @torch.no_grad()
    def prefill_step(
        self,
        input_ids: torch.Tensor,
        capture_layers: Sequence[int],
    ) -> Tuple[torch.Tensor, Any, Dict[int, torch.Tensor]]:
        """Run prompt prefill with KV cache, returning `(last_token_logits_cpu, past_key_values, captured_layers)`."""
        self.set_capture_layers(capture_layers)
        self._captured.clear()

        if self._manual_cpu_bridge:
            ids_cpu = input_ids.to("cpu")
            embeds = self.model.model.embed_tokens(ids_cpu).to(self.gpu_device, dtype=self.dtype, non_blocking=True)
            out = self.model.model(inputs_embeds=embeds, use_cache=True)
            last_h = out.last_hidden_state[:, -1:, :].to("cpu", dtype=self._lm_head_cpu_weight.dtype)
            logits = F.linear(last_h, self._lm_head_cpu_weight, self._lm_head_cpu_bias)
            return logits, out.past_key_values, dict(self._captured)

        dev = next(self.model.parameters()).device
        out = self.model(input_ids=input_ids.to(dev), use_cache=True)
        return out.logits[:, -1:, :].to("cpu"), out.past_key_values, dict(self._captured)

    @torch.no_grad()
    def decode_one_step(
        self,
        next_token_id: torch.Tensor,
        past_key_values: Any,
    ) -> Tuple[torch.Tensor, Any, Dict[int, torch.Tensor]]:
        """Advance KV-cached generation by 1 token, returning `(logits_cpu, past_key_values, captured_layers)`."""
        self._captured.clear()
        if self._manual_cpu_bridge:
            tok_cpu = next_token_id.to("cpu")
            embeds = self.model.model.embed_tokens(tok_cpu).to(self.gpu_device, dtype=self.dtype, non_blocking=True)
            out = self.model.model(inputs_embeds=embeds, past_key_values=past_key_values, use_cache=True)
            last_h = out.last_hidden_state[:, -1:, :].to("cpu", dtype=self._lm_head_cpu_weight.dtype)
            logits = F.linear(last_h, self._lm_head_cpu_weight, self._lm_head_cpu_bias)
            return logits, out.past_key_values, dict(self._captured)

        dev = next(self.model.parameters()).device
        out = self.model(input_ids=next_token_id.to(dev), past_key_values=past_key_values, use_cache=True)
        return out.logits[:, -1:, :].to("cpu"), out.past_key_values, dict(self._captured)

    def vram_stats_mb(self) -> Dict[str, float]:
        if not torch.cuda.is_available():
            return {"allocated_mb": 0.0, "reserved_mb": 0.0, "max_allocated_mb": 0.0}
        return {
            "allocated_mb": round(torch.cuda.memory_allocated() / 1e6, 2),
            "reserved_mb": round(torch.cuda.memory_reserved() / 1e6, 2),
            "max_allocated_mb": round(torch.cuda.max_memory_allocated() / 1e6, 2),
        }
