"""Bonus task 2 - the simulator re-runs the real model and the demonstrated scenarios behave as documented."""
import numpy as np
import pandas as pd
import pytest

import analytics as A
import whatif as W


def test_no_change_means_identical_results(ctx):
    r = W.population_scenario(ctx, [{"feature": "PageValues", "op": "scale", "value": 1.0}])
    assert np.allclose(r.p_base, r.p_new) and r.seg_base == r.seg_new


def test_population_uses_the_real_model(ctx):
    r = W.population_scenario(ctx, [{"feature": "ExitRates", "op": "scale", "value": 0.7}])
    direct = ctx.model.predict_proba(A.normalise(r.modified))[:, 1]
    assert np.allclose(r.p_new, direct)
    assert np.allclose(r.p_base, ctx.test_proba())


def test_scenario_a_page_value_raises_probability(ctx):
    a = A.what_if_session(ctx, changes={"PageValues": 25.0})
    assert a["after"]["purchase_probability"] > a["before"]["purchase_probability"] + 0.5
    assert a["before"]["predicted"] == "unlikely to purchase" and a["after"]["predicted"] == "likely to purchase"
    assert a["after"]["segment"] == "High-Intent Buyers"


def test_scenario_b_lower_exit_rates(ctx):
    s = W.summary_dict(W.population_scenario(ctx, [{"feature": "ExitRates", "op": "scale", "value": 0.7}]))
    assert s["predicted_buyers_after"] > s["predicted_buyers_before"]
    assert s["expected_purchases_after"] > s["expected_purchases_before"]


def test_scenario_c_november_raises_buyers_without_changing_segments(ctx):
    s = W.summary_dict(W.population_scenario(ctx, [{"feature": "Month", "op": "set", "value": "Nov"}]))
    assert s["predicted_buyers_change"] > 0
    assert s["sessions_that_changed_segment"] == 0      # month is not a clustering feature


def test_scenario_d_threshold_tradeoff(ctx):
    t = W.threshold_tradeoff(ctx, [0.26, 0.5])
    assert t.precision[1] > t.precision[0] and t.recall[1] < t.recall[0]
    assert t.recall[0] == pytest.approx(ctx.meta["test_metrics"]["recall"], abs=1e-6)


def test_changes_stay_in_valid_ranges(ctx):
    m = W.apply_changes(ctx.test[A.F.RAW_COLUMNS], [{"feature": "ExitRates", "op": "scale", "value": 3},
                                                    {"feature": "BounceRates", "op": "add", "value": -1}])
    assert m.ExitRates.max() <= 0.2 and m.BounceRates.min() >= 0 and (m.ExitRates >= m.BounceRates).all()


def test_more_pages_keeps_time_per_page(ctx):
    base = ctx.test[A.F.RAW_COLUMNS].head(50)
    m = W.apply_changes(base, [{"feature": "ProductRelated", "op": "scale", "value": 2}])
    has = base.ProductRelated > 0
    assert np.allclose((m.ProductRelated_Duration / m.ProductRelated)[has], (base.ProductRelated_Duration / base.ProductRelated)[has])


def test_sensitivity_curve_is_monotone_enough_for_page_values(ctx):
    c = W.sensitivity_curve(ctx, A.preset_session(), "PageValues", [0, 10, 25, 50])
    assert c.purchase_probability.iloc[-1] > c.purchase_probability.iloc[0]


def test_invalid_change_rejected(ctx):
    with pytest.raises(ValueError):
        W.apply_changes(ctx.test[A.F.RAW_COLUMNS], [{"feature": "Month", "op": "scale", "value": 2}])
