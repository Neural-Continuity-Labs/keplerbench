"""Table 2 of the paper is a test: every printed number must be reproduced.

Values are the ones regenerated after the half-day timestamp correction of the
reduction (two decimals); the paper's printed Table 2 predates it. The results
fixture is results.json after a run, or the committed results_summary.json.
"""

import json
import os

import pytest

TABLE2 = {
    # key in results.robust_huber.models: (dof, in-sample, in CI, held-out, out CI)
    "modern_unfitted": (0, 2.16, (1.79, 2.49), 2.81, (2.42, 3.33)),
    "kepler6": (6, 1.59, (1.41, 1.88), 1.33, (1.07, 1.72)),
    "epicycle_K25_saturated": (25, 6.90, (5.48, 8.32), 1313.24, (1225.92, 1543.66)),
    "gp_quasiperiodic": (121, 0.67, (0.50, 0.88), 1173.90, (1154.38, 1182.83)),
    "frequency_lattice_ridge_control": (145, 4.30, (3.47, 5.13), 1296.09, (1203.84, 1310.64)),
    "control_mean": (1, 714.09, (621.93, 761.32), 966.14, (960.26, 983.93)),
}
AIFEYNMAN_ROW = (623.25, (537.92, 650.80), 1101.98, (1098.08, 1114.80))
TOL_ABS = 0.0051   # half a unit in the last printed decimal, plus float slack
TOL_REL = 2e-5     # the Gaussian process extrapolation moves at this level between runs on
                   # inputs that differ in the last bit; see the README on reproduction precision


def _close(a, b):
    return abs(a - b) < max(TOL_ABS, TOL_REL * abs(b))


@pytest.mark.parametrize("key", sorted(TABLE2))
def test_table2_row(results, key):
    dof, in_med, in_ci, out_med, out_ci = TABLE2[key]
    m = results["robust_huber"]["models"][key]
    assert round(m["effective_dof"]) == dof, (key, m["effective_dof"])
    assert _close(m["in_sample"]["medae"], in_med), (key, m["in_sample"]["medae"])
    assert _close(m["out_of_sample"]["medae"], out_med), (key, m["out_of_sample"]["medae"])
    assert all(_close(a, b) for a, b in zip(m["in_sample"]["medae_ci95"], in_ci)), (key, m["in_sample"]["medae_ci95"])
    assert all(_close(a, b) for a, b in zip(m["out_of_sample"]["medae_ci95"], out_ci)), (key, m["out_of_sample"]["medae_ci95"])


def test_aifeynman_row(pilot_dir):
    path = os.path.join(os.path.dirname(pilot_dir), "aifeynman", "runs", "phases_20s", "scored_phases.json")
    if not os.path.exists(path):
        pytest.skip("AI Feynman scoring not present")
    selected = json.load(open(path))["selected"]
    in_med, in_ci, out_med, out_ci = AIFEYNMAN_ROW
    assert _close(selected["train"], in_med) and _close(selected["heldout"], out_med)
    assert all(_close(a, b) for a, b in zip(selected["train_ci95"], in_ci))
    assert all(_close(a, b) for a, b in zip(selected["heldout_ci95"], out_ci))


def test_facts_quoted_in_the_text(results):
    d = results["data"]
    assert d["n_epochs"] == 356 and d["n_train"] == 268 and d["n_test"] == 88
    assert {int(k): v for k, v in d["test_year_composition"].items()} == {1594: 5, 1595: 56, 1596: 20, 1600: 7}
    assert d["gross_error_census"]["n_gross"] == 18
    ra = results["refraction_analysis"]
    assert round(ra["spearman_rho"], 2) == -0.17
    k6 = results["robust_huber"]["models"]["kepler6"]
    assert set(k6["degeneracy"]["strongest_pair"]) == {"a", "M0"} and round(k6["degeneracy"]["strongest_correlation"], 2) == 0.98
    assert results["runtime_seconds"] > 0
