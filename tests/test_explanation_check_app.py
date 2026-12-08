from __future__ import annotations

import re
from datetime import date
from pathlib import Path
import time

from streamlit.testing.v1 import AppTest


def _visible_text(app: AppTest) -> str:
    parts: list[str] = []
    for collection_name in [
        "markdown",
        "caption",
        "title",
        "header",
        "subheader",
        "info",
        "success",
        "warning",
        "error",
    ]:
        parts.extend(
            str(getattr(element, "value", ""))
            for element in getattr(app, collection_name)
        )
    parts.extend(
        f"{metric.label} {metric.value}"
        for metric in app.metric
    )
    for frame in app.dataframe:
        parts.append(frame.value.to_string(index=False))
    return "\n".join(parts)


def test_all_tabs_render_in_clean_theme_and_follow_sidebar_date() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    started = time.perf_counter()
    app = AppTest.from_file(app_path, default_timeout=120).run()
    initial_load = time.perf_counter() - started
    assert not app.exception
    assert initial_load < 8
    initial_forecast_text = _visible_text(app)
    assert "predicted peak-hour count was" not in initial_forecast_text
    assert "These are model signals, not proven causes." in initial_forecast_text
    assert list(app.get_by_key("model_choice").options) == [
        "Best model (CatBoost)",
        "Simple baseline (Seasonal Profile)",
    ]
    started = time.perf_counter()
    app.run(timeout=120)
    assert time.perf_counter() - started < 3
    app.get_by_key("forecast_date").set_value(date(2012, 12, 25)).run(timeout=120)
    assert "predicted peak-hour count was" in _visible_text(app)

    for page in ["Forecast", "Compare", "Explanation check"]:
        app.get_by_key("main_page").set_value(page).run(timeout=120)
        assert not app.exception
        visible = _visible_text(app)
        banned_tokens = [
            "shap",
            "lag_168",
            "same_weekday_hour_mean",
            "weathersit",
            "prior_week_weather",
            "model assigns that difference",
            "recent rental activity",
            "None",
            "nan",
        ]
        for token in banned_tokens:
            assert re.search(re.escape(token), visible, re.IGNORECASE) is None
        assert "Glass" not in visible
        assert "Theme" not in visible
        if page == "Compare":
            assert any("Settings" in frame.value.columns for frame in app.dataframe)
            assert any("Leakage-safe" in frame.value.columns for frame in app.dataframe)
            assert "23 light rain/snow hours versus 69" in visible
            assert "well inside the 10-minute limit" in visible
            comparison_text = "\n".join(
                frame.value.to_string(index=False) for frame in app.dataframe
            )
            assert "LightGBM" in comparison_text
            assert "Assumed weather 2x" in comparison_text
            assert "no real 2012 forecasts" in comparison_text
            assert "Not selected: validation evidence was within noise" in visible

    subtitle = next(
        element.value
        for element in app.markdown
        if "Selected sidebar date:" in element.value
    )
    assert "Tuesday, 25 December 2012" in subtitle
    assert app.get_by_key("forecast_date").value == date(2012, 12, 25)
    app.get_by_key("main_page").set_value("Forecast").run(timeout=120)
    visible = _visible_text(app)
    assert "Forecast at a glance" in visible
    assert "Actual total (for checking)" not in visible
    assert "Actual totals and the forecast difference are in the collapsed" in visible
    assert any(metric.label == "Predicted total (observed hours)" for metric in app.metric)
    assert any(metric.label == "Actual total" for metric in app.metric)
    assert "Total difference:" in visible
    assert "Busiest hour (predicted)" in visible
    assert "Actual rentals:" in visible
    assert "Public holiday" in visible
    assert "Holiday evidence from earlier 2012 days" in visible
    assert "19.5%" in visible
    assert "41% on average" in visible
    assert "smaller top-ups" in visible
    assert "Observed weather that day:" in visible
    assert "recorded weather was" in visible
    catboost_expected_total = next(
        metric.value for metric in app.metric if metric.label == "Predicted total"
    )
    catboost_test_mae = next(
        metric.value for metric in app.metric if metric.label == "Average miss (MAE)"
    )
    catboost_explanation = "\n".join(element.value for element in app.markdown)
    app.get_by_key("main_page").set_value("Explanation check").run(timeout=120)
    assert any(
        metric.label == "Explanation mismatch"
        and metric.value == "< 0.000001 rentals"
        for metric in app.metric
    )
    assert any(
        "Reasons add to the exact forecast difference."
        in element.value
        for element in app.success
    )
    assert any(
        metric.label == "All cited reasons at once"
        for metric in app.metric
    )
    assert any(
        metric.label == "Top cited reason vs random group"
        for metric in app.metric
    )
    what_if = next(
        element.value
        for element in app.markdown
        if element.value.startswith("The text claimed ")
    )
    effect_text = r"(?:\d[\d,]*\.\d (?:more|fewer)|0\.0) rentals"
    assert re.fullmatch(
        rf"The text claimed {effect_text}; re-running the model "
        rf"gave {effect_text}; direction (agrees|disagrees)\.",
        what_if,
    )
    assert "negative forecast total" in next(
        element.value for element in app.caption
        if "More and fewer describe" in element.value
    )
    app.get_by_key("future_poisoning_test").click().run(timeout=120)
    assert any(
        element.value.startswith("PASS for Best model (CatBoost) on")
        for element in app.success
    )

    app.get_by_key("model_choice").set_value(
        "Simple baseline (Seasonal Profile)"
    ).run(timeout=120)
    app.get_by_key("main_page").set_value("Forecast").run(timeout=120)
    assert not app.exception
    baseline_expected_total = next(
        metric.value for metric in app.metric if metric.label == "Predicted total"
    )
    baseline_test_mae = next(
        metric.value for metric in app.metric if metric.label == "Average miss (MAE)"
    )
    baseline_explanation = "\n".join(element.value for element in app.markdown)
    assert baseline_expected_total != catboost_expected_total
    assert baseline_test_mae != catboost_test_mae
    assert baseline_explanation != catboost_explanation
    assert any(
        "averages the previous four same-hour observations" in element.value
        for element in app.markdown
    )
    app.get_by_key("main_page").set_value("Explanation check").run(timeout=120)
    assert any(
        "does not adjust for holidays, weather, or trends" in element.value
        for element in app.markdown
    )
    app.get_by_key("future_poisoning_test").click().run(timeout=120)
    assert not app.exception
    assert any(
        element.value.startswith("PASS for Simple baseline (Seasonal Profile) on")
        for element in app.success
    )
