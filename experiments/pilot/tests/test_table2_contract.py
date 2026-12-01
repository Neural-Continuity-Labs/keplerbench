"""Table 2 of the paper is a test: every printed number must be reproduced.

Values are the ones regenerated after the half-day timestamp and 1600 calendar corrections of
the reduction (two decimals); the paper's printed Table 2 predates it. The results
fixture is results.json after a run, or the committed results_summary.json.
"""

import json
import os

import pytest

TABLE2 = {
    # key in results.robust_huber.models: (dof, in-sample, in CI, held-out, out CI)
    "modern_unfitted": (0, 2.32, (1.85, 2.60), 2.59, (2.23, 3.06)),
    "kepler6": (6, 1.65, (1.41, 1.90), 1.24, (0.96, 1.63)),
    "epicycle_K25_saturated": (25, 3.52, (2.88, 4.39), 592.96, (383.31, 717.75)),
    "gp_quasiperiodic": (79, 1.22, (0.93, 1.63), 829.46, (808.63, 834.67)),
    "frequency_lattice_ridge_control": (145, 5.16, (4.25, 6.10), 1743.07, (1336.63, 2694.13)),
    "control_mean": (1, 717.86, (674.51, 777.41), 971.47, (965.68, 995.84)),
}

AIFEYNMAN_ROW = (616.99, (531.18, 637.02), 1106.15, (1102.06, 1124.32))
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
    assert d["n_epochs"] == 340 and d["n_train"] == 254 and d["n_test"] == 86
    assert {int(k): v for k, v in d["test_year_composition"].items()} == {1594: 4, 1595: 55, 1596: 20, 1600: 7}
    assert d["gross_error_census"]["n_gross"] == 16
    ra = results["refraction_analysis"]
    assert round(ra["spearman_rho"], 2) == -0.19
    k6 = results["robust_huber"]["models"]["kepler6"]
    assert set(k6["degeneracy"]["strongest_pair"]) == {"a", "M0"} and round(k6["degeneracy"]["strongest_correlation"], 2) == 0.98
    assert results["runtime_seconds"] > 0
