"""Service facade for M5 pilot click IPS position-bias debiasing."""

from __future__ import annotations

from typing import Sequence

from drone_part_recall.airspace_mod_blocker.contracts import AirspaceBlockResult
from drone_part_recall.pilot_click_debias.contracts import (
    DebiasedPartCandidate,
    DebiasedRecallResult,
    IpsDebiasConfig,
    PilotClickExposureLog,
)
from drone_part_recall.pilot_click_debias.ips_estimator import PilotIpsEstimator


class PilotClickDebiasService:
    """Re-ranks compliance-approved drone spare parts by removing top-position click bias.

    Ranking safeguards implemented here:
      * Cold-start protection: zero-exposure / unseen OEM parts inherit the mean fresh IPS
        relevance instead of being sunk by a zero click term.
      * Airspace WARN discount: parts with an active warning marker receive a multiplicative
        score discount and occupy a strictly lower ranking tier, so they can never overtake an
        equally relevant clean OEM part.
      * Evidence invalidation: click logs produced under an older airspace/firmware policy are
        provenance-gated and never participate in the ranking under the current policy.
    """

    def __init__(self, config: IpsDebiasConfig | None = None) -> None:
        self._config = config or IpsDebiasConfig()
        self._config.validate()
        self._estimator = PilotIpsEstimator(self._config)

    @property
    def config(self) -> IpsDebiasConfig:
        return self._config

    def partition_evidence_by_policy(
        self,
        click_logs: Sequence[PilotClickExposureLog],
        active_policy_version: int,
        active_config_digest: str,
    ) -> tuple[tuple[PilotClickExposureLog, ...], tuple[PilotClickExposureLog, ...]]:
        """Split click logs into (fresh, stale) against the active firmware/airspace policy.

        A log is fresh only when its evidence was collected under the exact active policy
        version and, when recorded, the same config digest. Logs without explicit provenance are
        anchored to the configured legacy baseline version and accepted solely while the active
        policy still equals that baseline (i.e. before any airspace/firmware rule update).
        """
        fresh: list[PilotClickExposureLog] = []
        stale: list[PilotClickExposureLog] = []
        for log in click_logs:
            if not log.sku:
                continue
            if log.evidence_policy_version is None:
                evidence_version = self._config.legacy_policy_baseline_version
            else:
                evidence_version = log.evidence_policy_version
            version_ok = evidence_version == active_policy_version
            digest_ok = (
                log.evidence_config_digest is None
                or log.evidence_config_digest == active_config_digest
            )
            if version_ok and digest_ok:
                fresh.append(log)
            else:
                stale.append(log)
        return tuple(fresh), tuple(stale)

    def debias_approved_parts(
        self,
        block_result: AirspaceBlockResult,
        click_logs: Sequence[PilotClickExposureLog],
    ) -> DebiasedRecallResult:
        """Apply IPS debiasing to M4 approved parts while preserving candidate count."""
        active_version = block_result.policy_version
        active_digest = block_result.config_digest
        fresh_logs, stale_logs = self.partition_evidence_by_policy(
            click_logs=click_logs,
            active_policy_version=active_version,
            active_config_digest=active_digest,
        )
        per_sku, snips_utility, clipped_count, zero_imp = self._estimator.summarize_click_logs(
            fresh_logs
        )
        stale_skus = tuple(sorted({log.sku for log in stale_logs}))

        if not block_result.approved_parts:
            return DebiasedRecallResult(
                query_id=block_result.query_id,
                policy_version=active_version,
                config_digest=active_digest,
                candidates=(),
                snips_utility_estimate=snips_utility,
                clipped_propensity_count=clipped_count,
                zero_impression_skus=zero_imp,
                stale_evidence_skus=stale_skus,
                stale_evidence_log_count=len(stale_logs),
                accepted_evidence_log_count=len(fresh_logs),
            )

        alpha = self._config.debias_blend_alpha
        oem_tag = self._config.oem_marker_tag.strip()

        # Cold-start neutral relevance: mean IPS relevance observed on parts with fresh evidence.
        evidenced_rels = [
            metrics[3]
            for sku, metrics in per_sku.items()
            if self._has_positive_impressions(fresh_logs, sku)
        ]
        neutral_relevance = (
            sum(evidenced_rels) / len(evidenced_rels) if evidenced_rels else 0.0
        )

        scored_rows: list[
            tuple[tuple[int, float, int, str], float, int, str, object, dict[str, object]]
        ] = []

        for pre_rank, part in enumerate(block_result.approved_parts, start=1):
            metrics = per_sku.get(part.sku)
            had_stale_log = any(log.sku == part.sku for log in stale_logs)
            has_fresh_impressions = self._has_positive_impressions(fresh_logs, part.sku)

            if metrics is None:
                raw_ctr, eff_prop, ips_w, ips_rel = 0.0, 1.0, 1.0, 0.0
            else:
                raw_ctr, eff_prop, ips_w, ips_rel = metrics

            # Rule 1: zero-exposure / no usable evidence parts must not sink on zero clicks.
            cold_start = not has_fresh_impressions
            if cold_start and self._config.cold_start_neutral_enabled:
                effective_click_rel = neutral_relevance
            else:
                effective_click_rel = ips_rel

            base_score = (1.0 - alpha) * part.fused_score + alpha * effective_click_rel

            # Rule 2: airspace WARN marker is reflected in ranking via an explicit discount.
            is_warn = part.compliance_action == "WARN"
            discount_factor = (
                self._config.warning_score_discount if is_warn else 1.0
            )
            final_score = base_score * discount_factor

            # OEM layering: clean OEM parts always outrank non-OEM / warned parts at any score.
            is_oem = self._is_oem_standard(part, oem_tag)
            if part.compliance_action == "WARN":
                ranking_tier = 2
            elif is_oem:
                ranking_tier = 0
            else:
                ranking_tier = 1

            warnings = list(part.warnings)
            if cold_start:
                if had_stale_log:
                    warnings.append(
                        "Historical click evidence invalidated by airspace/firmware policy update; "
                        "cold-start neutral relevance applied"
                    )
                else:
                    warnings.append(
                        "Zero-exposure cold-start part protected with neutral click relevance"
                    )
            if is_warn:
                warnings.append(
                    f"Airspace warning marker discount factor {discount_factor:.3f} applied"
                )

            row_meta = {
                "raw_ctr": raw_ctr,
                "eff_prop": eff_prop,
                "ips_w": ips_w,
                "ips_rel": ips_rel,
                "effective_click_rel": effective_click_rel,
                "final_score": final_score,
                "pre_rank": pre_rank,
                "part": part,
                "is_oem": is_oem,
                "discount_factor": discount_factor,
                "cold_start": cold_start,
                "evidence_invalidated": had_stale_log and cold_start,
                "ranking_tier": ranking_tier,
                "warnings": tuple(warnings),
            }
            sort_key = (ranking_tier, -round(final_score, 12), pre_rank, part.sku)
            scored_rows.append((sort_key, final_score, pre_rank, part.sku, part, row_meta))

        scored_rows.sort(key=lambda row: row[0])

        ranked: list[DebiasedPartCandidate] = []
        for final_rank, (
            _sort_key,
            final_score,
            pre_rank,
            _sku,
            part_obj,
            meta,
        ) in enumerate(scored_rows, start=1):
            ranked.append(
                DebiasedPartCandidate(
                    sku=part_obj.sku,
                    part_name=part_obj.part_name,
                    category=part_obj.category,
                    fused_score=part_obj.fused_score,
                    raw_ctr=meta["raw_ctr"],  # type: ignore[arg-type]
                    effective_propensity=meta["eff_prop"],  # type: ignore[arg-type]
                    ips_weight=meta["ips_w"],  # type: ignore[arg-type]
                    ips_relevance=meta["ips_rel"],  # type: ignore[arg-type]
                    final_score=final_score,
                    final_rank=final_rank,
                    rank_delta=pre_rank - final_rank,
                    compliance_action=part_obj.compliance_action,
                    warnings=meta["warnings"],  # type: ignore[arg-type]
                    is_oem_standard=meta["is_oem"],  # type: ignore[arg-type]
                    warning_discount_factor=meta["discount_factor"],  # type: ignore[arg-type]
                    cold_start=meta["cold_start"],  # type: ignore[arg-type]
                    evidence_invalidated=meta["evidence_invalidated"],  # type: ignore[arg-type]
                    effective_click_relevance=meta["effective_click_rel"],  # type: ignore[arg-type]
                    ranking_tier=meta["ranking_tier"],  # type: ignore[arg-type]
                )
            )

        return DebiasedRecallResult(
            query_id=block_result.query_id,
            policy_version=active_version,
            config_digest=active_digest,
            candidates=tuple(ranked),
            snips_utility_estimate=snips_utility,
            clipped_propensity_count=clipped_count,
            zero_impression_skus=zero_imp,
            cold_start_neutral_relevance=neutral_relevance,
            stale_evidence_skus=stale_skus,
            stale_evidence_log_count=len(stale_logs),
            accepted_evidence_log_count=len(fresh_logs),
        )

    @staticmethod
    def _has_positive_impressions(
        fresh_logs: Sequence[PilotClickExposureLog], sku: str
    ) -> bool:
        return any(log.sku == sku and log.impressions > 0 for log in fresh_logs)

    def _is_oem_standard(self, part: object, oem_tag: str) -> bool:
        flagged = getattr(part, "is_oem_standard", None)
        if flagged is not None:
            return bool(flagged)
        # Fallback for ApprovedPartCandidate instances built without the explicit flag.
        mod_tags = getattr(part, "mod_tags", None)
        if mod_tags:
            return oem_tag in {str(tag).strip().lower() for tag in mod_tags}
        return False
