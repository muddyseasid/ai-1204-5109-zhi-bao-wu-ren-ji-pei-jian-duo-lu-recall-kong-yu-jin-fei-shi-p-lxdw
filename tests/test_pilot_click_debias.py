"""Unit tests for M5 pilot_click_debias IPS position-bias estimator."""

from __future__ import annotations

import math
import unittest

from drone_part_recall.airspace_mod_blocker.contracts import (
    AirspaceBlockResult,
    ApprovedPartCandidate,
)
from drone_part_recall.pilot_click_debias import (
    IpsDebiasConfig,
    PilotClickDebiasService,
    PilotClickExposureLog,
)
from drone_part_recall.pilot_click_debias.ips_estimator import (
    estimate_position_propensity,
    resolve_clipped_propensity,
)


def _approved_block() -> AirspaceBlockResult:
    return AirspaceBlockResult(
        query_id="Q-M5-01",
        airframe_model="T50",
        firmware_version="01.04.0200",
        airspace_zone="HEILONGJIANG-NORTH",
        policy_version=1,
        config_digest="digest-v1",
        evaluated_at="2026-06-15T06:30:00Z",
        approved_parts=(
            ApprovedPartCandidate(
                "SKU-TOP1", "首屏件", "nozzle", 0.80, 1, ("airframe_bm25",), "ALLOW", "R1",
                is_oem_standard=True, mod_tags=("oem_standard",),
            ),
            ApprovedPartCandidate(
                "SKU-LOW4", "低位高点击件", "esc", 0.78, 2, ("compat_vector",), "ALLOW", "R1",
                is_oem_standard=True, mod_tags=("oem_standard",),
            ),
        ),
        blocked_tickets=(),
        input_candidate_count=2,
    )


class TestPilotClickDebias(unittest.TestCase):
    def test_ips_promotes_underexposed_lower_position_high_ctr_part(self) -> None:
        svc = PilotClickDebiasService(IpsDebiasConfig(debias_blend_alpha=0.45))
        logs = (
            PilotClickExposureLog("SKU-TOP1", position=1, impressions=200, clicks=36, logged_propensity=0.95),
            PilotClickExposureLog("SKU-LOW4", position=5, impressions=120, clicks=30, logged_propensity=0.18),
        )
        res = svc.debias_approved_parts(_approved_block(), logs)
        self.assertEqual(len(res.candidates), 2)
        self.assertEqual(res.candidates[0].sku, "SKU-LOW4")
        self.assertGreater(res.candidates[0].ips_relevance, res.candidates[1].ips_relevance)
        self.assertEqual(res.candidates[0].rank_delta, 1)

    def test_propensity_clipping_and_max_ips_weight_guard_extreme_logs(self) -> None:
        cfg = IpsDebiasConfig(min_propensity=0.05, max_ips_weight=10.0)
        prop_tiny, w_tiny, clipped_tiny = resolve_clipped_propensity(
            PilotClickExposureLog("SKU-X", position=20, impressions=50, clicks=5, logged_propensity=0.001),
            cfg,
        )
        self.assertAlmostEqual(prop_tiny, 0.05, places=9)
        self.assertAlmostEqual(w_tiny, 10.0, places=9)
        self.assertTrue(clipped_tiny)

        prop_neg, w_neg, clipped_neg = resolve_clipped_propensity(
            PilotClickExposureLog("SKU-Y", position=4, impressions=50, clicks=5, logged_propensity=-0.5),
            cfg,
        )
        self.assertGreaterEqual(prop_neg, 0.05)
        self.assertLessEqual(w_neg, 10.0)
        self.assertTrue(clipped_neg)

    def test_zero_impression_and_missing_logs_do_not_divide_by_zero(self) -> None:
        svc = PilotClickDebiasService()
        logs = (
            PilotClickExposureLog("SKU-TOP1", position=1, impressions=0, clicks=0, logged_propensity=0.0),
        )
        res = svc.debias_approved_parts(_approved_block(), logs)
        self.assertEqual(len(res.candidates), 2)
        self.assertIn("SKU-TOP1", res.zero_impression_skus)
        for cand in res.candidates:
            self.assertTrue(math.isfinite(cand.final_score))
            self.assertEqual(cand.raw_ctr, 0.0)

    def test_empty_approved_parts_returns_empty_candidates_safely(self) -> None:
        empty_block = AirspaceBlockResult(
            query_id="Q-M5-EMPTY",
            airframe_model="T50",
            firmware_version="01.04.0200",
            airspace_zone="HEILONGJIANG-NORTH",
            policy_version=2,
            config_digest="digest-v2",
            evaluated_at="2026-06-15T06:30:00Z",
            approved_parts=(),
            blocked_tickets=(),
            input_candidate_count=0,
        )
        res = PilotClickDebiasService().debias_approved_parts(empty_block, ())
        self.assertEqual(res.candidates, ())
        self.assertEqual(res.policy_version, 2)
        self.assertEqual(res.snips_utility_estimate, 0.0)

    def test_position_decay_propensity_monotonically_decreases_with_rank(self) -> None:
        p1 = estimate_position_propensity(1, eta=0.65)
        p2 = estimate_position_propensity(2, eta=0.65)
        p5 = estimate_position_propensity(5, eta=0.65)
        self.assertAlmostEqual(p1, 1.0, places=9)
        self.assertGreater(p1, p2)
        self.assertGreater(p2, p5)

    def test_snips_utility_estimate_and_click_clamping_over_impressions(self) -> None:
        svc = PilotClickDebiasService()
        logs = (
            PilotClickExposureLog("SKU-TOP1", position=1, impressions=10, clicks=999, logged_propensity=0.8),
            PilotClickExposureLog("SKU-LOW4", position=2, impressions=10, clicks=5, logged_propensity=0.5),
        )
        res = svc.debias_approved_parts(_approved_block(), logs)
        # Clicks exceeding impressions must be clamped to impressions so raw_ctr <= 1.0
        by_sku = {c.sku: c for c in res.candidates}
        self.assertAlmostEqual(by_sku["SKU-TOP1"].raw_ctr, 1.0, places=9)
        self.assertGreater(res.snips_utility_estimate, 0.0)
        self.assertLessEqual(res.snips_utility_estimate, 1.0)

    # ------------------------------------------------------------------
    # Rule 1: zero-exposure new OEM part cold start must not sink to bottom
    # ------------------------------------------------------------------
    def test_zero_exposure_new_oem_part_keeps_neutral_relevance_and_does_not_sink(self) -> None:
        block = AirspaceBlockResult(
            query_id="Q-M5-COLD",
            airframe_model="T50",
            firmware_version="01.04.0200",
            airspace_zone="HEILONGJIANG-NORTH",
            policy_version=1,
            config_digest="digest-v1",
            evaluated_at="2026-06-15T06:30:00Z",
            approved_parts=(
                ApprovedPartCandidate(
                    "OEM-EST", "成熟原厂件", "esc", 0.70, 1, ("airframe_bm25",), "ALLOW", "R1",
                    is_oem_standard=True, mod_tags=("oem_standard",),
                ),
                ApprovedPartCandidate(
                    "OEM-NEW", "零曝光新原厂件", "nozzle", 0.90, 2, ("compat_vector",), "ALLOW", "R1",
                    is_oem_standard=True, mod_tags=("oem_standard",),
                ),
            ),
            blocked_tickets=(),
            input_candidate_count=2,
        )
        svc = PilotClickDebiasService(IpsDebiasConfig(debias_blend_alpha=0.35))
        logs = (
            PilotClickExposureLog("OEM-EST", position=2, impressions=100, clicks=20, logged_propensity=0.5),
            # New OEM part has zero impressions and zero clicks (cold start).
            PilotClickExposureLog("OEM-NEW", position=8, impressions=0, clicks=0, logged_propensity=None),
        )
        res = svc.debias_approved_parts(block, logs)
        by_sku = {c.sku: c for c in res.candidates}
        new_part = by_sku["OEM-NEW"]
        self.assertTrue(new_part.cold_start)
        self.assertIn("OEM-NEW", res.zero_impression_skus)
        # Neutral relevance must be strictly positive, never the zero click term.
        self.assertGreater(res.cold_start_neutral_relevance, 0.0)
        self.assertAlmostEqual(
            new_part.effective_click_relevance,
            res.cold_start_neutral_relevance,
            places=9,
        )
        # Higher fused relevance must still win: cold start must not cause ranking degradation.
        self.assertEqual(res.candidates[0].sku, "OEM-NEW")
        self.assertEqual(new_part.rank_delta, 1)

    def test_cold_start_disabled_config_reverts_to_zero_click_term(self) -> None:
        block = AirspaceBlockResult(
            query_id="Q-M5-COLD-OFF",
            airframe_model="T50",
            firmware_version="01.04.0200",
            airspace_zone="HEILONGJIANG-NORTH",
            policy_version=1,
            config_digest="digest-v1",
            evaluated_at="2026-06-15T06:30:00Z",
            approved_parts=(
                ApprovedPartCandidate(
                    "OEM-NEW", "零曝光新原厂件", "nozzle", 0.90, 1, ("compat_vector",), "ALLOW", "R1",
                    is_oem_standard=True, mod_tags=("oem_standard",),
                ),
            ),
            blocked_tickets=(),
            input_candidate_count=1,
        )
        svc = PilotClickDebiasService(
            IpsDebiasConfig(cold_start_neutral_enabled=False)
        )
        logs = (PilotClickExposureLog("OEM-NEW", position=8, impressions=0, clicks=0),)
        res = svc.debias_approved_parts(block, logs)
        cand = res.candidates[0]
        self.assertTrue(cand.cold_start)
        self.assertEqual(cand.effective_click_relevance, 0.0)
        self.assertEqual(res.cold_start_neutral_relevance, 0.0)

    # ------------------------------------------------------------------
    # Rule 2: WARN-marked part discount must never overtake an equal clean OEM part
    # ------------------------------------------------------------------
    def test_warn_marked_part_is_discounted_and_cannot_overtake_equal_oem_part(self) -> None:
        block = AirspaceBlockResult(
            query_id="Q-M5-WARN",
            airframe_model="T50",
            firmware_version="01.04.0200",
            airspace_zone="HEILONGJIANG-NORTH",
            policy_version=1,
            config_digest="digest-v1",
            evaluated_at="2026-06-15T06:30:00Z",
            approved_parts=(
                ApprovedPartCandidate(
                    "TP-WARN", "副厂告警桨叶", "blade", 0.85, 1, ("airframe_bm25",), "WARN", "RW",
                    warnings=("balance check",), is_oem_standard=False, mod_tags=("third_party_blade",),
                ),
                ApprovedPartCandidate(
                    "OEM-CLEAN", "原厂无告警件", "esc", 0.85, 2, ("compat_vector",), "ALLOW", "R1",
                    is_oem_standard=True, mod_tags=("oem_standard",),
                ),
            ),
            blocked_tickets=(),
            input_candidate_count=2,
        )
        svc = PilotClickDebiasService(IpsDebiasConfig(warning_score_discount=0.85))
        # No click logs: identical fused relevance, so tiering alone decides the order.
        res = svc.debias_approved_parts(block, ())
        self.assertEqual(res.candidates[0].sku, "OEM-CLEAN")
        warn_cand = next(c for c in res.candidates if c.sku == "TP-WARN")
        oem_cand = next(c for c in res.candidates if c.sku == "OEM-CLEAN")
        self.assertEqual(warn_cand.ranking_tier, 2)
        self.assertEqual(oem_cand.ranking_tier, 0)
        self.assertAlmostEqual(warn_cand.warning_discount_factor, 0.85, places=9)
        self.assertLess(warn_cand.final_score, oem_cand.final_score)
        self.assertTrue(any("discount" in w for w in warn_cand.warnings))

    def test_warn_part_stays_below_oem_even_with_higher_fused_score(self) -> None:
        block = AirspaceBlockResult(
            query_id="Q-M5-WARN2",
            airframe_model="T50",
            firmware_version="01.04.0200",
            airspace_zone="HEILONGJIANG-NORTH",
            policy_version=1,
            config_digest="digest-v1",
            evaluated_at="2026-06-15T06:30:00Z",
            approved_parts=(
                ApprovedPartCandidate(
                    "TP-WARN", "高相关副厂告警件", "blade", 0.99, 1, ("airframe_bm25",), "WARN", "RW",
                    is_oem_standard=False, mod_tags=("third_party_blade",),
                ),
                ApprovedPartCandidate(
                    "OEM-CLEAN", "略低相关原厂件", "esc", 0.60, 2, ("compat_vector",), "ALLOW", "R1",
                    is_oem_standard=True, mod_tags=("oem_standard",),
                ),
            ),
            blocked_tickets=(),
            input_candidate_count=2,
        )
        res = PilotClickDebiasService().debias_approved_parts(block, ())
        self.assertEqual(res.candidates[0].sku, "OEM-CLEAN")
        self.assertEqual(res.candidates[1].sku, "TP-WARN")

    # ------------------------------------------------------------------
    # Rule 3: stale click evidence after airspace/firmware policy update is excluded
    # ------------------------------------------------------------------
    def test_click_evidence_from_older_policy_version_is_invalidated(self) -> None:
        block_v2 = AirspaceBlockResult(
            query_id="Q-M5-STALE",
            airframe_model="T50",
            firmware_version="01.04.0200",
            airspace_zone="HEILONGJIANG-NORTH",
            policy_version=2,
            config_digest="digest-v2",
            evaluated_at="2026-06-20T06:30:00Z",
            approved_parts=(
                ApprovedPartCandidate(
                    "OLD-POP", "旧热门件", "esc", 0.70, 1, ("airframe_bm25",), "ALLOW", "R1",
                    is_oem_standard=True, mod_tags=("oem_standard",),
                ),
                ApprovedPartCandidate(
                    "OEM-NEW", "新原厂件", "nozzle", 0.90, 2, ("compat_vector",), "ALLOW", "R1",
                    is_oem_standard=True, mod_tags=("oem_standard",),
                ),
            ),
            blocked_tickets=(),
            input_candidate_count=2,
        )
        svc = PilotClickDebiasService()
        stale_logs = (
            # Evidence collected under policy v1 must be rejected under active v2.
            PilotClickExposureLog(
                "OLD-POP", position=1, impressions=500, clicks=250,
                logged_propensity=0.95, evidence_policy_version=1,
                evidence_config_digest="digest-v1",
            ),
            PilotClickExposureLog(
                "OEM-NEW", position=9, impressions=0, clicks=0,
                evidence_policy_version=1, evidence_config_digest="digest-v1",
            ),
        )
        res = svc.debias_approved_parts(block_v2, stale_logs)
        self.assertEqual(res.accepted_evidence_log_count, 0)
        self.assertEqual(res.stale_evidence_log_count, 2)
        self.assertIn("OLD-POP", res.stale_evidence_skus)
        by_sku = {c.sku: c for c in res.candidates}
        # Stale high clicks must not leak into ranking: raw_ctr is zero for the old popular part.
        self.assertEqual(by_sku["OLD-POP"].raw_ctr, 0.0)
        self.assertTrue(by_sku["OLD-POP"].evidence_invalidated)
        self.assertTrue(by_sku["OLD-POP"].cold_start)
        # Both parts now rely on retrieval relevance only; higher fused score wins.
        self.assertEqual(res.candidates[0].sku, "OEM-NEW")

    def test_evidence_digest_mismatch_alone_invalidates_log(self) -> None:
        svc = PilotClickDebiasService()
        fresh, stale = svc.partition_evidence_by_policy(
            click_logs=(
                PilotClickExposureLog(
                    "S1", position=1, impressions=10, clicks=2,
                    evidence_policy_version=3, evidence_config_digest="old-digest",
                ),
                PilotClickExposureLog(
                    "S2", position=1, impressions=10, clicks=2,
                    evidence_policy_version=3, evidence_config_digest="new-digest",
                ),
                PilotClickExposureLog("S3", position=1, impressions=10, clicks=2),
            ),
            active_policy_version=3,
            active_config_digest="new-digest",
        )
        # S3 carries no provenance: anchored to legacy baseline v1, stale under active v3.
        self.assertEqual({log.sku for log in fresh}, {"S2"})
        self.assertEqual({log.sku for log in stale}, {"S1", "S3"})

    def test_legacy_unversioned_logs_accepted_only_at_baseline_policy(self) -> None:
        svc = PilotClickDebiasService(
            IpsDebiasConfig(legacy_policy_baseline_version=1)
        )
        logs = (
            PilotClickExposureLog("LEGACY", position=1, impressions=10, clicks=2),
        )
        fresh_v1, stale_v1 = svc.partition_evidence_by_policy(
            logs, active_policy_version=1, active_config_digest="d1"
        )
        self.assertEqual(len(fresh_v1), 1)
        self.assertEqual(len(stale_v1), 0)
        # After a policy bump the same unversioned legacy evidence becomes stale.
        fresh_v2, stale_v2 = svc.partition_evidence_by_policy(
            logs, active_policy_version=2, active_config_digest="d2"
        )
        self.assertEqual(len(fresh_v2), 0)
        self.assertEqual(len(stale_v2), 1)


if __name__ == "__main__":
    unittest.main()
