"""Presentation styles shared by the Streamlit interface and dashboard plots."""

BACKGROUND = "#101010"
PANEL = "#20201E"
BORDER = "#3B3528"
IVORY = "#F5F0E5"
MUTED = "#AAA69A"
GOLD = "#D9B66B"
POSITIVE = "#83BD9B"
NEGATIVE = "#B97171"
TEAL = "#78B2AA"
LAVENDER = "#B6A2C7"
COPPER = "#C58B70"
MASKED = "#30302D"

DASHBOARD_CSS = f"""
<style>
[data-testid="stMainBlockContainer"] {{
    max-width: 82rem;
    padding: 2.6rem clamp(1rem, 4vw, 3.5rem) 2.5rem;
}}
[data-testid="stHeading"] h1,
[data-testid="stHeading"] h2,
[data-testid="stHeading"] h3 {{ letter-spacing: -.025em; }}
[data-testid="stSidebar"] [data-testid="stHeading"] h1 {{
    color: {GOLD};
    font: 500 2.15rem / 1.1 Georgia, serif;
    padding-bottom: .15rem;
}}
[data-testid="stSidebar"] [data-testid="stRadio"] {{
    border-block: 1px solid {BORDER};
    padding-block: .6rem;
}}
[data-testid="stSidebar"] [role="radiogroup"] > label {{
    padding: .5rem .7rem;
    border-left: 2px solid transparent;
    border-radius: .25rem;
}}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {{
    border-left-color: {GOLD};
    background-color: {PANEL};
}}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p {{
    color: {GOLD};
    font-weight: 600;
}}
[data-testid="stCaptionContainer"] p {{ color: {MUTED}; }}
[data-testid="stMetric"],
[data-testid="stVegaLiteChart"],
.st-key-forecast-card,
.st-key-calendar-card {{
    background-color: {PANEL};
    border-color: {BORDER};
    border-radius: .4rem;
}}
[data-testid="stMetric"] {{ padding: .8rem 1rem; }}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; }}
[data-testid="stMetricValue"], .st-key-forecast-card [data-testid="stProgress"] p {{
    font-variant-numeric: tabular-nums lining-nums;
    font-weight: 650;
}}
.st-key-forecast-card {{ border-top: 2px solid {GOLD}; }}
.st-key-forecast-card [data-testid="stMetric"] {{ padding: 0; }}
.st-key-forecast-card [data-testid="stMetricValue"] {{ font-size: clamp(2.5rem, 5vw, 3.45rem); }}
.st-key-direction-up [data-testid="stMetricValue"] {{ color: {POSITIVE}; }}
.st-key-direction-down [data-testid="stMetricValue"] {{ color: {NEGATIVE}; }}
.st-key-forecast-card [data-testid="stProgress"] p {{ color: {IVORY}; font-size: 1.05rem; }}
.st-key-forecast-card [role="progressbar"] {{
    background-color: {BORDER};
    border-radius: .25rem;
}}
.st-key-forecast-card [role="progressbar"] > div {{ background-color: {GOLD}; }}
[data-testid="stVegaLiteChart"] {{ padding: .5rem; }}
[data-testid="stExpander"] details {{
    border-color: {BORDER};
    background-color: {PANEL};
}}
[data-testid="stExpander"] summary {{ font-weight: 600; }}
:where(button, input, [role="slider"], [role="combobox"], summary):focus-visible {{
    outline: 2px solid {GOLD};
    outline-offset: 2px;
}}
</style>
"""
