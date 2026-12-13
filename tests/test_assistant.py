"""Bonus task 1 - the assistant's answers are checked against independent computations of the project results."""
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

import analytics as A
import assistant as AI


def evidence(ctx, q):
    ans = AI.ask(ctx, q, use_llm=False)
    assert ans.evidence, f"no tool was called for: {q}"
    return ans, ans.evidence[0]


def test_q1_best_month_matches_pandas(ctx):
    ans, ev = evidence(ctx, "Which month has the highest conversion rate?")
    rate = ctx.data.groupby("Month").Revenue.mean()
    assert ev["tool"] == "conversion_by" and ev["args"] == {"dimension": "Month"}
    assert ev["result"]["highest"]["value"] == rate.idxmax() == "Nov"
    assert ev["result"]["highest"]["conversion_rate"] == pytest.approx(rate.max(), abs=1e-4)
    assert "Nov" in ans.text and f"{rate.max() * 100:.1f}%" in ans.text


def test_q2_model_accuracy_matches_sklearn_and_notebook(ctx):
    ans, ev = evidence(ctx, "How accurate is the deployed model on the test set?")
    d = ev["result"]["deployed_model_on_test_set"]
    y = ctx.test.Revenue.astype(int)
    p = ctx.model.predict_proba(A.normalise(ctx.test))[:, 1]
    assert d["PR-AUC"] == pytest.approx(average_precision_score(y, p), abs=1e-4)
    saved = ctx.meta["test_metrics"]      # values written by the notebook
    for k in ["precision", "recall", "F1", "ROC-AUC"]:
        assert d[k] == pytest.approx(saved[k], abs=1e-4)
    assert (d["TP"], d["FP"], d["FN"], d["TN"]) == (saved["TP"], saved["FP"], saved["FN"], saved["TN"])
    assert f"{saved['recall']:.3f}" in ans.text


def test_q3_most_important_feature(ctx):
    ans, ev = evidence(ctx, "What are the most important features?")
    top = max(ctx.meta["permutation_importance"], key=lambda x: x["mean"])["feature"]
    assert ev["result"]["importance"][0]["feature"] == top == "PageValues"
    assert "PageValues" in ans.text


def test_q4_buyers_vs_non_buyers(ctx):
    _, ev = evidence(ctx, "How do buyers differ from non-buyers on PageValues?")
    d = ctx.data
    assert ev["result"]["purchase_sessions"]["mean"] == pytest.approx(d.loc[d.Revenue == 1, "PageValues"].mean(), abs=1e-3)
    assert ev["result"]["non_purchase_sessions"]["mean"] == pytest.approx(d.loc[d.Revenue == 0, "PageValues"].mean(), abs=1e-3)


def test_q5_what_if_prediction_is_the_real_model(ctx):
    _, ev = evidence(ctx, "What if a typical session had PageValues = 25?")
    s = {**A.preset_session(), "PageValues": 25.0}
    direct = ctx.model.predict_proba(A.normalise(pd.DataFrame([s])))[0, 1]
    assert ev["tool"] == "what_if_session"
    assert ev["result"]["after"]["purchase_probability"] == pytest.approx(direct, abs=1e-4)


def test_threshold_question_recomputes_metrics(ctx):
    _, ev = evidence(ctx, "What happens to recall if the threshold is 0.5?")
    assert ev["result"]["deployed_model_on_test_set"]["threshold"] == 0.5
    assert ev["result"]["deployed_model_on_test_set"]["recall"] < ctx.meta["test_metrics"]["recall"]


@pytest.mark.parametrize("q,tool", [
    ("ما هو الشهر الأعلى في نسبة الشراء؟", "conversion_by"),
    ("أهم العوامل المؤثرة في الشراء؟", "feature_importance"),
    ("Which visitor segment converts best?", "segment_info"),
    ("How many sessions are in the dataset?", "dataset_overview"),
    ("What if we reduce exit rate by 30% for all sessions?", "what_if_population"),
])
def test_routing(ctx, q, tool):
    assert AI.route(q)[0][0] == tool


def test_unknown_question_does_not_invent(ctx):
    ans = AI.ask(ctx, "Who will win the world cup?", use_llm=False)
    assert ans.evidence == [] and "could not match" in ans.text


def test_all_verification_checks_pass(ctx):
    checks = AI.verification_checks(ctx)
    assert len(checks) >= 3 and all(c["match"] for c in checks), [c for c in checks if not c["match"]]


def test_gemini_tool_loop_with_fake_client(ctx, monkeypatch):
    """The Gemini engine runs the tool the model asks for and returns the model's final text with that evidence."""
    from google import genai
    from google.genai import types

    calls = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            calls.append(contents)
            if len(calls) == 1:
                part = types.Part(function_call=types.FunctionCall(name="conversion_by", args={"dimension": "Month"}, id="c1"))
            else:
                fr = contents[-1].parts[0].function_response
                assert fr.name == "conversion_by" and fr.response["result"]["highest"]["value"] == "Nov"
                part = types.Part.from_text(text="November converts best (25.5%).")
            return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))])

    class FakeClient:
        def __init__(self, api_key=None, http_options=None):
            assert http_options.api_version == "v1beta"
            self.models = FakeModels()

    monkeypatch.setattr(genai, "Client", FakeClient)
    ans = AI.ask(ctx, "Which month sells best?", api_key="test-key")
    assert ans.engine.startswith("Gemini") and "November" in ans.text
    assert ans.evidence[0]["tool"] == "conversion_by" and len(calls) == 2


def test_gemini_failure_falls_back_to_builtin(ctx, monkeypatch):
    from google import genai

    class Boom:
        def __init__(self, api_key=None, http_options=None):
            raise RuntimeError("no network")

    monkeypatch.setattr(genai, "Client", Boom)
    ans = AI.ask(ctx, "Which month has the highest conversion rate?", api_key="bad")
    assert ans.engine == "built-in" and ans.note and ans.evidence[0]["result"]["highest"]["value"] == "Nov"


def test_gemini_404_model_falls_back_to_next_model(ctx, monkeypatch):
    """A retired / unknown model name (404) must not break the assistant: the next model is tried."""
    from google import genai
    from google.genai import errors, types

    used = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            used.append(model)
            if model != "gemini-2.5-flash":
                raise errors.ClientError(404, {"error": {"code": 404, "message": f"models/{model} is not found", "status": "NOT_FOUND"}})
            part = types.Part.from_text(text="ok")
            return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))])

    class FakeClient:
        def __init__(self, api_key=None, http_options=None):
            self.models = FakeModels()

    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    ans = AI.ask(ctx, "hello", api_key="k")
    assert ans.engine == "Gemini (gemini-2.5-flash)" and used == ["gemini-flash-latest", "gemini-2.5-flash"]
