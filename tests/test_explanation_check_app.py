from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_explanation_check_tracks_sidebar_date() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    app = AppTest.from_file(app_path, default_timeout=120).run()
    app.date_input[0].set_value(date(2012, 12, 5))
    app.segmented_control[0].set_value("Audit")
    app.run(timeout=120)

    assert not app.exception
    subtitle = next(
        element.value
        for element in app.markdown
        if "Selected sidebar date:" in element.value
    )
    assert "Wednesday, 05 December 2012" in subtitle
    assert app.date_input[0].value == date(2012, 12, 5)
    assert any(
        metric.label == "Explanation mismatch"
        and metric.value == "< 0.000001 rentals"
        for metric in app.metric
    )
    assert any(
        "Reasons add up exactly to the forecast difference."
        in caption.value
        for caption in app.caption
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

    app.radio[1].set_value("Seasonal Profile").run(timeout=120)
    assert not app.exception
    app.segmented_control[0].set_value("Forecast").run(timeout=120)
    assert not app.exception
    assert any(
        "Seasonal Profile forecasts" in element.value for element in app.markdown
    )
    assert any(
        "averages the previous four same-hour observations" in element.value
        for element in app.markdown
    )
