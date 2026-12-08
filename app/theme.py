"""Clean theme styles for the operator dashboard."""

from __future__ import annotations


def theme_styles() -> str:
    page_background = "#f6f1e7"
    text = "#1c2b2e"
    heading = "#0f3d44"
    muted = "#5d7276"
    positive = "#2e9e6b"
    negative = "#d64545"
    surface = "#ffffff"
    control_surface = "#f6f1e7"
    border = "#e4e9e6"
    shadow = "0 8px 26px rgba(15,61,68,.08)"
    blur = ""

    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {{
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
        font-size: 16px;
    }}
    .stApp {{
        background: {page_background};
        color: {text};
    }}
    header[data-testid="stHeader"] {{ background: transparent; }}
    footer {{ visibility: hidden; }}
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {{ color: {text}; line-height: 1.4; }}
    [data-testid="stCaptionContainer"] p {{ color: {muted}; }}
    [data-testid="stSidebar"] {{
        background: {surface};
        border-right: 1px solid {border};
        {blur}
    }}
    [data-testid="stSidebar"] * {{ color: {text}; }}
    [data-testid="stSidebar"] [data-testid="stDateInputField"],
    [data-testid="stSidebar"] [role="group"],
    [data-testid="stSidebar"] input {{
        background: {control_surface};
        color: {text};
        border-color: {border};
    }}
    [data-testid="stSidebar"] [data-testid="stDateInputField"] [role="spinbutton"] {{
        color: {text};
    }}
    [data-testid="stSidebar"] input {{ background: transparent; }}
    [data-testid="stVerticalBlockBorderWrapper"],
    .operator-card {{
        background: {surface};
        border: 1px solid {border};
        border-radius: 16px;
        box-shadow: {shadow};
        {blur}
    }}
    [data-testid="stVerticalBlockBorderWrapper"] {{ padding: .8rem; }}
    [data-testid="stMetric"] {{
        min-height: 104px;
        background: {surface};
        border: 1px solid {border};
        border-radius: 16px;
        padding: .7rem .8rem;
        box-shadow: {shadow};
        {blur}
    }}
    [data-testid="stMetricLabel"] {{ color: {muted}; font-size: .92rem; }}
    [data-testid="stMetricValue"] {{ color: {text}; font-size: 2rem; font-weight: 700; }}
    [data-testid="stMetricDelta"] {{ border-radius: 999px; padding: .12rem .45rem; }}
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {{
        border-radius: 14px;
        overflow: hidden;
    }}
    .brand {{ padding: .4rem .2rem .8rem; }}
    .brand h1 {{ color: {heading}; font-size: 1.45rem; line-height: 1.08; margin: .2rem 0; }}
    .brand p {{ color: {muted}; font-size: .9rem; margin: 0; }}
    .hero {{
        display: flex; flex-wrap: wrap; align-items: center; gap: .75rem;
        margin: .2rem 0 .7rem;
    }}
    .hero-title {{ color: {heading}; font-size: 2rem; font-weight: 700; letter-spacing: -.035em; }}
    .model-pill, .confidence-pill {{
        border-radius: 999px; padding: .35rem .7rem; font-size: .85rem;
        font-weight: 650; border: 1px solid {border};
    }}
    .model-pill {{ color: {text}; background: {surface}; }}
    .hero-reason {{ color: {muted}; font-size: .95rem; flex-basis: 100%; }}
    .section-heading {{ color: {heading}; font-size: 1.4rem; font-weight: 700; margin: .6rem 0 .25rem; }}
    .card-heading {{ color: {heading}; font-size: 1.05rem; font-weight: 700; margin: .1rem 0 .3rem; }}
    .peak-meta {{ color: {muted}; font-size: .82rem; line-height: 1.2; }}
    [class*="st-key-peak_hour_"] [data-testid="stVerticalBlockBorderWrapper"] {{
        padding: .35rem .55rem;
    }}
    .operator-copy {{ color: {text}; line-height: 1.55; }}
    .operator-delta-positive {{ color: {positive}; font-size: .9rem; margin: 0; }}
    .operator-delta-negative {{ color: {negative}; font-size: .9rem; margin: 0; }}
    .recommendation {{
        background: #e7f4ef;
        border: 1px solid #b8dfd0;
        border-radius: 16px; padding: 1.15rem 1.35rem; color: {text};
    }}
    .st-key-main_page [role="radiogroup"] {{
        gap: .45rem;
        padding: .35rem;
        border-radius: 999px;
        background: {surface};
        border: 1px solid {border};
    }}
    .st-key-main_page button[data-variant="segmented_control"] {{
        min-height: 2.8rem;
        border-radius: 999px;
        padding: .45rem 1.1rem;
        background: {surface};
        color: {text};
        font-size: 1rem;
    }}
    .st-key-main_page button[data-variant="segmented_control"] [data-testid="stMarkdownContainer"] p {{
        color: {text};
    }}
    .st-key-main_page button[data-variant="segmented_control"][aria-checked="true"] {{
        background: #2fb8b0;
        color: #0f3d44;
    }}
    .st-key-main_page button[data-variant="segmented_control"][aria-checked="true"] [data-testid="stMarkdownContainer"] p {{
        color: #0f3d44;
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: .45rem; padding: .35rem; border-radius: 999px;
        background: {surface}; border: 1px solid {border};
    }}
    .stTabs [data-baseweb="tab"] {{
        min-height: 2.8rem; border-radius: 999px; padding: .45rem 1.1rem;
        color: {text}; font-size: 1rem;
    }}
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {{
        border-radius: 10px;
    }}
    @media (max-width: 1150px) {{
        .st-key-glance_cards [data-testid="stHorizontalBlock"],
        .st-key-error_cards [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap !important; }}
        .st-key-glance_cards [data-testid="stColumn"],
        .st-key-error_cards [data-testid="stColumn"] {{
            flex: 1 1 calc(50% - .5rem) !important;
            min-width: calc(50% - .5rem) !important;
        }}
    }}
    @media (max-width: 900px) {{
        .hero-title {{ font-size: 1.6rem; }}
        [data-testid="stMetric"] {{ min-height: 112px; padding: .8rem; }}
    }}
    @media (max-width: 650px) {{
        .st-key-glance_cards [data-testid="stColumn"],
        .st-key-error_cards [data-testid="stColumn"] {{
            flex-basis: 100% !important;
            min-width: 100% !important;
        }}
    }}
    </style>
    """
