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


def test_all_tabs_render_in_both_themes_and_follow_sidebar_date() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    started = time.perf_counter()
    app = AppTest.from_file(app_path, default_timeout=120).run()
    initial_load = time.perf_counter() - started
    assert not app.exception
    assert initial_load < 8
    started = time.perf_counter()
    app.run(timeout=120)
    assert time.perf_counter() - started < 3
    app.get_by_key("forecast_date").set_value(date(2012, 12, 5)).run(timeout=120)

    for theme in ["Clean", "Glass"]:
        app.get_by_key("theme_mode").set_value(theme).run(timeout=120)
        assert not app.exception
        for page in ["Forecast", "Compare", "Audit"]:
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
                "None",
                "nan",
            ]
            for token in banned_tokens:
                assert re.search(re.escape(token), visible, re.IGNORECASE) is None

    subtitle = next(
        element.value
        for element in app.markdown
        if "Selected sidebar date:" in element.value
    )
    assert "Wednesday, 05 December 2012" in subtitle
    assert app.get_by_key("forecast_date").value == date(2012, 12, 5)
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
    what_if = next(
        element.value
        for element in app.markdown
        if element.value.startswith("The text claimed ")
    )
    assert re.fullmatch(
        r"The text claimed [+-]\d[\d,]*\.\d rentals; re-running the model "
        r"gave [+-]\d[\d,]*\.\d rentals; direction (agrees|disagrees)\.",
        what_if,
    )

    app.get_by_key("model_choice").set_value(
        "Simple baseline (Seasonal Profile)"
    ).run(timeout=120)
    app.get_by_key("main_page").set_value("Forecast").run(timeout=120)
    assert not app.exception
    assert any(
        "averages the previous four same-hour observations" in element.value
        for element in app.markdown
    )
