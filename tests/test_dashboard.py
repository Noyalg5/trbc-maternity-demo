"""Dashboard smoke tests via Streamlit's AppTest (headless, no browser).

Requires `make data` and `make train` to have already produced
data/reports/summary.json and model/reports/metrics.json — mirrors the
precondition style of tests/test_model.py. The live-inference test mocks
httpx.post rather than depending on an externally-running `make serve`,
keeping the whole suite runnable via a single `make test`.

This also guards a real regression class found while building /chatbot and
/dashboard: st.bar_chart/st.dataframe route through Altair/pyarrow's pandas
conversion, which segfaults in this environment once scipy is loaded in
the same process (see dashboard/charts.py's module docstring). If a future
change reintroduces one of those calls, this test's process-level crash
(not a caught exception) is the signal.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest


def test_dashboard_loads_without_exceptions():
    at = AppTest.from_file("dashboard/app.py", default_timeout=60)
    at.run()

    assert not at.exception
    assert len(at.tabs) == 4


def test_dashboard_cohort_and_model_and_fairness_tabs_render_data():
    at = AppTest.from_file("dashboard/app.py", default_timeout=60)
    at.run()

    assert not at.exception

    metric_labels = [m.label for m in at.metric]
    assert "Cohort size" in metric_labels
    assert "Accuracy" in metric_labels
    assert "Macro-F1" in metric_labels
    assert "Demographic parity gap" in metric_labels
    assert "Equalized odds gap" in metric_labels


def test_dashboard_live_inference_form_submits_without_crashing():
    mock_prediction = {
        "outcome": "spontaneous_vaginal",
        "confidence": 0.535,
        "probabilities": {
            "spontaneous_vaginal": 0.535,
            "assisted_vaginal": 0.156,
            "elective_csection": 0.180,
            "emergency_csection": 0.130,
        },
        "explanations": [
            {"feature": "Parity", "shap_value": 0.52, "direction": "increases likelihood of spontaneous vaginal"},
            {"feature": "BMI", "shap_value": -0.16, "direction": "decreases likelihood of spontaneous vaginal"},
            {
                "feature": "Prior C-section",
                "shap_value": 0.10,
                "direction": "increases likelihood of spontaneous vaginal",
            },
        ],
        "model_version": "20260716T000000Z",
    }
    mock_response = MagicMock()
    mock_response.json.return_value = mock_prediction
    mock_response.raise_for_status.return_value = None

    at = AppTest.from_file("dashboard/app.py", default_timeout=60)
    at.run()
    assert not at.exception

    with patch("httpx.post", return_value=mock_response):
        at.button[0].click().run()

    assert not at.exception
    metric_labels = [m.label for m in at.metric]
    assert "Predicted outcome" in metric_labels
