"""
test_scoring.py — sanity checks for the scoring module.

Tests use the pre-computed cache for TP53 so they run fast (no model inference).
If the cache doesn't exist yet, the model-dependent tests are skipped.

Run with:
    uv run pytest tests/test_scoring.py -v
"""

import numpy as np
import pytest
from pathlib import Path

# Add project root to path so imports work when running pytest from any dir
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.scoring import AA_ALPHABET, get_score, _load_cache
from src.sequences import TP53_SEQUENCE, TP53_HOTSPOTS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tp53_scores():
    """Load cached TP53 scores; skip all tests if cache is missing."""
    scores = _load_cache(TP53_SEQUENCE)
    if scores is None:
        pytest.skip(
            "TP53 score cache not found. Run `uv run python run_tp53_scan.py` first."
        )
    return scores


# ---------------------------------------------------------------------------
# Basic sanity tests (no model needed)
# ---------------------------------------------------------------------------

class TestAAAlphabet:
    def test_length(self):
        assert len(AA_ALPHABET) == 20

    def test_sorted(self):
        assert AA_ALPHABET == sorted(AA_ALPHABET)

    def test_standard_aas(self):
        for aa in "ACDEFGHIKLMNPQRSTVWY":
            assert aa in AA_ALPHABET


class TestSequences:
    def test_tp53_length(self):
        assert len(TP53_SEQUENCE) == 393

    def test_tp53_starts_with_met(self):
        assert TP53_SEQUENCE[0] == "M"

    def test_hotspot_wildtypes_match_sequence(self):
        """Verify that each hotspot's declared WT residue matches the actual sequence."""
        for h in TP53_HOTSPOTS:
            pos_0 = h["position"] - 1
            assert TP53_SEQUENCE[pos_0] == h["wt"], (
                f"{h['mutation']}: expected WT={h['wt']} at pos {h['position']}, "
                f"got {TP53_SEQUENCE[pos_0]}"
            )


# ---------------------------------------------------------------------------
# Score matrix tests (require cache)
# ---------------------------------------------------------------------------

class TestScoreMatrix:
    def test_shape(self, tp53_scores):
        assert tp53_scores.shape == (393, 20)

    def test_dtype(self, tp53_scores):
        assert tp53_scores.dtype == np.float32

    def test_wildtype_scores_are_zero(self, tp53_scores):
        """Wildtype substitutions must score exactly 0 by construction."""
        for i, aa in enumerate(TP53_SEQUENCE):
            j = AA_ALPHABET.index(aa)
            assert tp53_scores[i, j] == pytest.approx(0.0, abs=1e-5), (
                f"Wildtype score at pos {i+1} ({aa}) is {tp53_scores[i, j]:.6f}, expected 0.0"
            )

    def test_finite_values(self, tp53_scores):
        assert np.all(np.isfinite(tp53_scores)), "Score matrix contains NaN or Inf"

    def test_score_range_plausible(self, tp53_scores):
        """Scores should be bounded; typical range is roughly -20 to +5."""
        assert tp53_scores.min() > -50, f"Implausibly low score: {tp53_scores.min()}"
        assert tp53_scores.max() < 20, f"Implausibly high score: {tp53_scores.max()}"


# ---------------------------------------------------------------------------
# Hotspot tests (require cache)
# ---------------------------------------------------------------------------

class TestTP53Hotspots:
    """
    All 6 known TP53 hotspot mutations should score as strongly deleterious.
    Threshold: score < -3 (conservative; actual scores are typically -5 to -12).
    """

    DELETERIOUS_THRESHOLD = -3.0

    @pytest.mark.parametrize("hotspot", TP53_HOTSPOTS, ids=[h["mutation"] for h in TP53_HOTSPOTS])
    def test_hotspot_is_deleterious(self, tp53_scores, hotspot):
        score = get_score(tp53_scores, hotspot["position"], hotspot["mut"])
        assert score < self.DELETERIOUS_THRESHOLD, (
            f"{hotspot['mutation']} scored {score:.3f}, expected < {self.DELETERIOUS_THRESHOLD}"
        )

    def test_all_hotspots_more_deleterious_than_median(self, tp53_scores):
        """Each hotspot should score in the bottom half of all substitutions."""
        all_scores = tp53_scores[tp53_scores != 0].flatten()  # exclude WT zeros
        median_score = float(np.median(all_scores))
        for h in TP53_HOTSPOTS:
            score = get_score(tp53_scores, h["position"], h["mut"])
            assert score < median_score, (
                f"{h['mutation']} score {score:.3f} is not below median {median_score:.3f}"
            )


# ---------------------------------------------------------------------------
# get_score helper tests
# ---------------------------------------------------------------------------

class TestGetScore:
    def test_wildtype_returns_zero(self, tp53_scores):
        # R at position 175 → R should be 0
        score = get_score(tp53_scores, 175, "R")
        assert score == pytest.approx(0.0, abs=1e-5)

    def test_r175h_is_negative(self, tp53_scores):
        score = get_score(tp53_scores, 175, "H")
        assert score < 0

    def test_invalid_aa_raises(self, tp53_scores):
        with pytest.raises((ValueError, KeyError)):
            get_score(tp53_scores, 1, "X")  # X is not in AA_ALPHABET
