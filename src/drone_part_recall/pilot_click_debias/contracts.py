"""Public data contracts for pilot click exposure IPS debiasing."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping


@dataclass(frozen=True)
class IpsDebiasConfig:
    min_propensity: float = 0.05
    max_ips_weight: float = 12.0
    position_decay_eta: float = 0.65
    debias_blend_alpha: float = 0.35
    # Multiplicative ranking discount applied to parts carrying an active airspace WARN marker.
    warning_score_discount: float = 0.85
    # Cold-start protection: zero-exposure parts inherit the mean fresh IPS relevance instead of 0.
    cold_start_neutral_enabled: bool = True
    # Legacy click logs without an explicit policy version are anchored to this baseline version.
    legacy_policy_baseline_version: int = 1
    # mod_tag marking an OEM (original factory) standard part, which owns the top ranking tier.
    oem_marker_tag: str = "oem_standard"

    def validate(self) -> None:
        if not (0.0 < self.min_propensity <= 1.0):
            raise ValueError("min_propensity must lie in (0.0, 1.0]")
        if self.max_ips_weight < 1.0:
            raise ValueError("max_ips_weight must be >= 1.0")
        if self.position_decay_eta < 0.0:
            raise ValueError("position_decay_eta must be non-negative")
        if not (0.0 <= self.debias_blend_alpha <= 1.0):
            raise ValueError("debias_blend_alpha must lie in [0.0, 1.0]")
        if not (0.0 < self.warning_score_discount <= 1.0):
            raise ValueError("warning_score_discount must lie in (0.0, 1.0]")
        if self.legacy_policy_baseline_version < 1:
            raise ValueError("legacy_policy_baseline_version must be >= 1")
        if not str(self.oem_marker_tag).strip():
            raise ValueError("oem_marker_tag must be a non-empty tag string")


@dataclass(frozen=True)
class PilotClickExposureLog:
    sku: str
    position: int
    impressions: int
    clicks: int
    logged_propensity: float | None = None
    # Policy provenance of the click evidence. Once the airspace/firmware policy moves past this
    # version (or its config digest changes), the record is treated as stale and excluded from ranking.
    evidence_policy_version: int | None = None
    evidence_config_digest: str | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PilotClickExposureLog":
        raw_prop = raw.get("logged_propensity")
        prop: float | None
        if raw_prop is None:
            prop = None
        else:
            try:
                val = float(raw_prop)
                prop = val if math.isfinite(val) else None
            except (TypeError, ValueError):
                prop = None
        raw_ver = raw.get("evidence_policy_version")
        version: int | None
        if raw_ver is None:
            version = None
        else:
            try:
                version = int(raw_ver)
            except (TypeError, ValueError):
                version = None
        raw_digest = raw.get("evidence_config_digest")
        digest: str | None
        if raw_digest is None or not str(raw_digest).strip():
            digest = None
        else:
            digest = str(raw_digest).strip()
        return cls(
            sku=str(raw.get("sku", "")).strip(),
            position=max(1, int(raw.get("position", 1) or 1)),
            impressions=max(0, int(raw.get("impressions", 0) or 0)),
            clicks=max(0, int(raw.get("clicks", 0) or 0)),
            logged_propensity=prop,
            evidence_policy_version=version,
            evidence_config_digest=digest,
        )


@dataclass(frozen=True)
class DebiasedPartCandidate:
    sku: str
    part_name: str
    category: str
    fused_score: float
    raw_ctr: float
    effective_propensity: float
    ips_weight: float
    ips_relevance: float
    final_score: float
    final_rank: int
    rank_delta: int
    compliance_action: str
    warnings: tuple[str, ...] = ()
    is_oem_standard: bool = False
    # 1.0 for clean parts, warning_score_discount for parts carrying an active WARN marker.
    warning_discount_factor: float = 1.0
    # True when no fresh click evidence exists for the SKU (zero exposure or no usable log).
    cold_start: bool = False
    # True when the SKU had click logs, but they were invalidated by a policy/airspace rule update.
    evidence_invalidated: bool = False
    # Click relevance actually used in final_score after cold-start neutral substitution.
    effective_click_relevance: float = 0.0
    ranking_tier: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku": self.sku,
            "part_name": self.part_name,
            "category": self.category,
            "fused_score": round(self.fused_score, 8),
            "raw_ctr": round(self.raw_ctr, 6),
            "effective_propensity": round(self.effective_propensity, 6),
            "ips_weight": round(self.ips_weight, 6),
            "ips_relevance": round(self.ips_relevance, 6),
            "final_score": round(self.final_score, 8),
            "final_rank": self.final_rank,
            "rank_delta": self.rank_delta,
            "compliance_action": self.compliance_action,
            "warnings": list(self.warnings),
            "is_oem_standard": self.is_oem_standard,
            "warning_discount_factor": round(self.warning_discount_factor, 6),
            "cold_start": self.cold_start,
            "evidence_invalidated": self.evidence_invalidated,
            "effective_click_relevance": round(self.effective_click_relevance, 6),
            "ranking_tier": self.ranking_tier,
        }


@dataclass(frozen=True)
class DebiasedRecallResult:
    query_id: str
    policy_version: int
    config_digest: str
    candidates: tuple[DebiasedPartCandidate, ...] = field(default_factory=tuple)
    snips_utility_estimate: float = 0.0
    clipped_propensity_count: int = 0
    zero_impression_skus: tuple[str, ...] = ()
    # Cold-start neutral click relevance applied to zero-exposure parts.
    cold_start_neutral_relevance: float = 0.0
    # SKUs whose click evidence was discarded because it predates the active policy/digest.
    stale_evidence_skus: tuple[str, ...] = ()
    stale_evidence_log_count: int = 0
    accepted_evidence_log_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "policy_version": self.policy_version,
            "config_digest": self.config_digest,
            "candidates": [c.to_dict() for c in self.candidates],
            "snips_utility_estimate": round(self.snips_utility_estimate, 6),
            "clipped_propensity_count": self.clipped_propensity_count,
            "zero_impression_skus": list(self.zero_impression_skus),
            "cold_start_neutral_relevance": round(self.cold_start_neutral_relevance, 6),
            "stale_evidence_skus": list(self.stale_evidence_skus),
            "stale_evidence_log_count": self.stale_evidence_log_count,
            "accepted_evidence_log_count": self.accepted_evidence_log_count,
        }
