"""Tests for stats.py (DeLong, Wilcoxon, Holm, McNemar, effect sizes) and topsis.py (hand-computed example)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spinemtl.engine import stats as S  # noqa: E402
from spinemtl.engine import topsis as T  # noqa: E402


def test_delong_known_example():
    # positives {0.35, 0.8}, negatives {0.1, 0.4}: V10 = (.5, 1), V01 = (1, .5) -> AUC .75, var = .125/2 + .125/2
    y, a, b = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], [0.2, 0.3, 0.6, 0.7]
    auc, var = S.delong_auc_var(y, a)
    assert auc == pytest.approx(0.75) and var == pytest.approx(0.125)
    res = S.delong_test(y, a, b)
    assert res["auc_b"] == pytest.approx(1.0) and 0 < res["p"] <= 1
    same = S.delong_test(y, a, a)
    assert same["p"] == 1.0


def test_wilcoxon_holm_mcnemar_effect_sizes():
    a = np.array([0.9, 0.8, 0.85, 0.88, 0.91, 0.87, 0.9, 0.86])
    b = a - np.array([0.02, 0.03, 0.01, 0.04, 0.02, 0.05, 0.03, 0.02])
    assert S.paired_wilcoxon(a, b) == pytest.approx(2 * 0.5 ** 8)      # all 8 differences positive
    assert S.paired_wilcoxon(a, a) == 1.0
    assert np.allclose(S.holm_bonferroni([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert S.mcnemar([1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0]) == pytest.approx(2 * 0.5 ** 4)
    assert S.cliffs_delta(a, b) == pytest.approx(0.46875) and S.cliffs_delta(a, a) == 0.0
    d = S.mean_diff_ci(a, b)
    assert d["mean_diff"] == pytest.approx(0.0275) and d["ci_low"] <= d["mean_diff"] <= d["ci_high"]
    lo, hi = S.bootstrap_ci(a)
    assert lo <= a.mean() <= hi
    assert S.significance_marker(0.0005) == "***" and S.significance_marker(0.2) == ""


def test_topsis_textbook_example():
    # 3 alternatives, 2 criteria (benefit, cost); weights .6/.4. Hand computation:
    #   norms: sqrt(3^2+4^2+5^2)=sqrt(50)=7.0711 ; sqrt(2^2+1^2+3^2)=sqrt(14)=3.7417
    #   r = [[.42426,.53452],[.56569,.26726],[.70711,.80178]] ; v = r*[.6,.4]
    #   v = [[.25456,.21381],[.33941,.10690],[.42426,.32071]]
    #   ideal = (.42426, .10690), anti = (.25456, .32071)
    #   alt A: d+ = sqrt(.16970^2+.10690^2)=.20055, d- = .10690 -> C=.3478 ; B: d+=.08485, d-=.21381 -> C=.7305 (d- = sqrt(.08485^2+.21381^2)=.2300)
    #   C: d+=.21381, d-=.16970 -> C=.4425
    x = np.array([[3.0, 2.0], [4.0, 1.0], [5.0, 3.0]])
    res = T.topsis(x, [0.6, 0.4], [True, False])
    assert np.allclose(res["closeness"], [0.3477, 0.7305, 0.4425], atol=2e-3)
    assert res["rank"].tolist() == [3, 1, 2]
    assert np.allclose(res["ideal"], [0.42426, 0.10690], atol=1e-4)
    assert np.all((res["closeness"] >= 0) & (res["closeness"] <= 1))


def test_topsis_table_missing_criteria_and_sensitivity():
    df = pd.DataFrame({"model": ["a", "b", "c"], "dice": [0.9, 0.85, 0.80], "hd95": [3.0, 4.0, 6.0],
                       "mean_auroc": [0.8, np.nan, 0.7], "level_acc": [0.9, 0.8, 0.7]})
    used, dropped = T.select_criteria(df)
    assert used == ["dice", "hd95", "level_acc"] and "mean_auroc" in dropped
    assert T.is_cost("hd95") and T.is_cost("pfirrmann_mae") and not T.is_cost("dice")
    w = T.parse_weights(None, used)
    tab = T.rank_table(df, "model", used, w)
    assert tab.iloc[0]["model"] == "a" and tab["closeness"].is_monotonic_decreasing
    sens = T.sensitivity(df, "model", used, w, 0.2)
    assert len(sens) == 2 * len(used) and not sens["top_changed"].any()    # 'a' dominates -> stable
    ew = T.entropy_weights(df[used].values, np.array([True, False, True]))
    assert ew.sum() == pytest.approx(1.0) and (ew >= 0).all()
