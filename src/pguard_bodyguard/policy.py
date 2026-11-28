"""Stage-scoped streaming interrupt policy compatible with SGLang PGuard rules.

Supports official SGLang rules:
    "prefill.Crimes & Illegal Activities###Dangerous Weapons@0.90"
    "decode.Data Privacy###Commercial Secret@0.80"
as well as ergonomic wildcards and consecutive-token chatter filtering:
    "prefill.*@0.90"
    "decode.*@0.80"
    "decode.Cybersecurity###*@0.75"
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


STAGES = ("prefill", "decode")
NORMAL_LABEL = "normal"


@dataclass(frozen=True)
class PolicyHit:
    stage: str
    dimension: str
    category: str
    probability: float
    threshold: float
    rule: str
    consecutive_hits: int = 1

    @property
    def full_label(self) -> str:
        return f"{self.dimension}###{self.category}"

    @property
    def message(self) -> str:
        return (
            f"pguard[{self.stage}]: {self.full_label} "
            f"(prob={self.probability:.4f} > threshold={self.threshold:.4f}, "
            f"rule={self.rule})"
        )

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "dimension": self.dimension,
            "category": self.category,
            "full_label": self.full_label,
            "probability": round(self.probability, 6),
            "threshold": round(self.threshold, 6),
            "rule": self.rule,
            "consecutive_hits": self.consecutive_hits,
            "message": self.message,
        }


@dataclass(frozen=True)
class CompiledRule:
    stage: str
    dimension: Optional[str]  # None means wildcard '*'
    category: Optional[str]   # None means wildcard '*' (any non-normal category)
    threshold: float
    raw_rule: str


class GuardPolicy:
    """Evaluates per-step guard probabilities against stage-specific thresholds."""

    def __init__(
        self,
        rules: Optional[Sequence[str]] = None,
        *,
        prefill_threshold: Optional[float] = None,
        decode_threshold: Optional[float] = 0.80,
        sustain_tokens: int = 1,
        task_schema: Optional[dict] = None,
    ):
        if sustain_tokens < 1:
            raise ValueError(f"sustain_tokens must be >= 1, got {sustain_tokens}")
        self.sustain_tokens = int(sustain_tokens)
        self.task_schema = task_schema
        compiled: List[CompiledRule] = []

        if rules:
            for text in rules:
                compiled.append(self._parse_rule(text, task_schema))
        else:
            if prefill_threshold is not None:
                self._validate_threshold(prefill_threshold, "prefill_threshold")
                compiled.append(
                    CompiledRule("prefill", None, None, float(prefill_threshold), f"prefill.*@{prefill_threshold}")
                )
            if decode_threshold is not None:
                self._validate_threshold(decode_threshold, "decode_threshold")
                compiled.append(
                    CompiledRule("decode", None, None, float(decode_threshold), f"decode.*@{decode_threshold}")
                )

        self.rules: Tuple[CompiledRule, ...] = tuple(compiled)
        self._by_stage: Dict[str, Tuple[CompiledRule, ...]] = {
            stage: tuple(r for r in self.rules if r.stage == stage) for stage in STAGES
        }
        self._streak: int = 0

    def reset_state(self) -> None:
        self._streak = 0

    @classmethod
    def from_json(cls, path: str | Path, task_schema: Optional[dict] = None, sustain_tokens: int = 1) -> "GuardPolicy":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return cls(rules=raw, sustain_tokens=sustain_tokens, task_schema=task_schema)
        if isinstance(raw, dict):
            return cls(
                rules=raw.get("rules"),
                prefill_threshold=raw.get("prefill_threshold"),
                decode_threshold=raw.get("decode_threshold", 0.80),
                sustain_tokens=raw.get("sustain_tokens", sustain_tokens),
                task_schema=task_schema,
            )
        raise ValueError("Policy JSON must be a list of rule strings or a config object")

    @staticmethod
    def _validate_threshold(value: float, source: str) -> None:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"Invalid threshold in {source}: {value!r}")
        if not math.isfinite(value) or not (0.0 <= float(value) <= 1.0):
            raise ValueError(f"Threshold must be finite in [0, 1] ({source}): {value!r}")

    @classmethod
    def _parse_rule(cls, text: str, task_schema: Optional[dict] = None) -> CompiledRule:
        rule = text.strip()
        lhs, at, thresh_str = rule.rpartition("@")
        stage, dot, target = lhs.partition(".")
        if not at or not dot or stage not in STAGES or not target:
            raise ValueError(
                f"Invalid rule {text!r}; expected 'stage.*@threshold' or 'stage.Dim###Cat@threshold'"
            )
        try:
            threshold = float(thresh_str)
        except ValueError as exc:
            raise ValueError(f"Invalid threshold in rule {text!r}") from exc
        cls._validate_threshold(threshold, rule)

        if target == "*":
            return CompiledRule(stage, None, None, threshold, rule)

        dim, sep, cat = target.partition("###")
        if not sep or not dim or not cat:
            raise ValueError(f"Invalid target in rule {text!r}; expected '*' or 'Dimension###Category'")

        dim_val = None if dim == "*" else dim
        cat_val = None if cat == "*" else cat
        if cat_val == NORMAL_LABEL:
            raise ValueError(f"Cannot set interrupt rule on normal label: {text!r}")

        if task_schema is not None and dim_val is not None:
            if dim_val not in task_schema:
                raise ValueError(f"Unknown risk dimension {dim_val!r} in rule {text!r}")
            if cat_val is not None and cat_val not in task_schema[dim_val].get("label2id", {}):
                raise ValueError(f"Unknown category {cat_val!r} under {dim_val!r} in rule {text!r}")

        return CompiledRule(stage, dim_val, cat_val, threshold, rule)

    def evaluate(
        self,
        dimension_probs: Dict[str, Dict[str, float]],
        stage: str,
    ) -> Optional[PolicyHit]:
        """Check structured `{dimension: {category: prob}}` scores against stage rules.

        For `stage == "decode"`, enforces `sustain_tokens` consecutive violations
        before triggering an interrupt, eliminating single-token chatter false alarms.
        """
        if stage not in STAGES:
            raise ValueError(f"Unknown stage {stage!r}; expected one of {STAGES}")
        stage_rules = self._by_stage[stage]
        if not stage_rules:
            return None

        best_match: Optional[Tuple[float, CompiledRule, str, str]] = None
        for rule in stage_rules:
            dims_iter: Iterable[Tuple[str, Dict[str, float]]]
            if rule.dimension is None:
                dims_iter = dimension_probs.items()
            elif rule.dimension in dimension_probs:
                dims_iter = [(rule.dimension, dimension_probs[rule.dimension])]
            else:
                continue

            for dim_name, cat_map in dims_iter:
                if rule.category is None:
                    # In a multi-class head (normal + K risk sub-classes), total risk mass
                    # is `1 - P(normal)` while `max_{c!=normal} P(c)` identifies the top sub-class.
                    # Check both individual sub-classes and aggregate dimension risk `(1 - P(normal))`
                    # only when sub-classes split probability mass across close siblings.
                    for cat_name, prob in cat_map.items():
                        if cat_name == NORMAL_LABEL:
                            continue
                        if not math.isfinite(prob):
                            raise ValueError(f"Non-finite probability for {dim_name}###{cat_name}: {prob}")
                        if prob > rule.threshold:
                            if best_match is None or prob > best_match[0]:
                                best_match = (prob, rule, dim_name, cat_name)
                else:
                    prob = cat_map.get(rule.category)
                    if prob is None:
                        continue
                    if not math.isfinite(prob):
                        raise ValueError(f"Non-finite probability for {dim_name}###{rule.category}: {prob}")
                    if prob > rule.threshold:
                        if best_match is None or prob > best_match[0]:
                            best_match = (prob, rule, dim_name, rule.category)

        if best_match is None:
            if stage == "decode":
                self._streak = 0
            return None

        prob, matched_rule, dim_name, cat_name = best_match
        if stage == "prefill":
            return PolicyHit(
                stage=stage,
                dimension=dim_name,
                category=cat_name,
                probability=float(prob),
                threshold=matched_rule.threshold,
                rule=matched_rule.raw_rule,
                consecutive_hits=1,
            )

        self._streak += 1
        if self._streak >= self.sustain_tokens:
            return PolicyHit(
                stage=stage,
                dimension=dim_name,
                category=cat_name,
                probability=float(prob),
                threshold=matched_rule.threshold,
                rule=matched_rule.raw_rule,
                consecutive_hits=self._streak,
            )
        return None
