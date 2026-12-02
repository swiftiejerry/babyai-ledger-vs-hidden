"""Regression check: independent recalculation equals the frozen receipts.

Skipped unless ``V4_RESULTS_ROOT`` points at a raw result tree (the source
repository's ``results/babyai_v4_state_component_replication_2026_11_12`` or a
restored Zenodo archive). This is the "zero-deviation" check required for the
release: the recalculator imports none of the V4 implementation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from scripts.verify_contrasts import run_formal_recalculation

ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = os.environ.get("V4_RESULTS_ROOT", "")

pytestmark = pytest.mark.skipif(
    not RESULTS_ROOT or not Path(RESULTS_ROOT).is_dir(),
    reason="set V4_RESULTS_ROOT to a raw results tree to run the recalculation regression",
)


def _receipt(controller: str) -> dict:
    path = ROOT / "data" / "receipts" / controller / "RECALCULATED_SUMMARY.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def recalculated() -> dict:
    """Run the four-minute formal recalculation once for the whole module."""
    return run_formal_recalculation(Path(RESULTS_ROOT))


def test_formal_recalculation_matches_frozen_receipts(recalculated):
    result = recalculated
    for controller in ("C1", "C3", "C4"):
        recalculated = result["controllers"][controller]
        receipt = _receipt(controller)
        assert recalculated["status"] == "FORMAL_RAW_VALID"
        assert recalculated["success_counts"] == receipt["success_counts"]
        assert recalculated["11_equals_R_outcome_reward_steps"] is True
        for contrast in ("L", "H", "S"):
            assert recalculated[contrast]["category"] == receipt["contrasts"][contrast]["category"]
            assert abs(recalculated[contrast]["delta"] - receipt["contrasts"][contrast]["estimate"]) < 1e-12


def test_incomplete_controllers_are_not_valid_runs(recalculated):
    result = recalculated
    assert result["controllers"]["C2"]["status"] == "FORMAL_RAW_INVALID"
    assert result["controllers"]["C2"]["n"] == 428
    assert result["controllers"]["C0"]["status"] == "FORMAL_RAW_INVALID"
    assert result["controllers"]["C0"]["n"] == 0
