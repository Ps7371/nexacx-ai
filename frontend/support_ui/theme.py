"""One small design system: a dark neutral palette, one accent, rounded bordered cards.

The theme colours are also set in ``.streamlit/config.toml`` (so Streamlit's own widgets match);
the CSS below only refines spacing, cards, badges and the sidebar.
"""

from __future__ import annotations

import streamlit as st

# tone -> (text, background, border)
TONES: dict[str, tuple[str, str, str]] = {
    "green": ("#4ADE80", "rgba(74,222,128,0.10)", "rgba(74,222,128,0.28)"),
    "amber": ("#FBBF24", "rgba(251,191,36,0.10)", "rgba(251,191,36,0.30)"),
    "red": ("#F87171", "rgba(248,113,113,0.10)", "rgba(248,113,113,0.30)"),
    "blue": ("#7C8CFF", "rgba(124,140,255,0.12)", "rgba(124,140,255,0.32)"),
    "grey": ("#9AA3B8", "rgba(154,163,184,0.10)", "rgba(154,163,184,0.25)"),
}

_BADGE_RULES = "\n".join(
    f".cs-badge.cs-{tone} {{ color: {fg}; background: {bg}; border-color: {border}; }}"
    for tone, (fg, bg, border) in TONES.items()
)

CSS = f"""
<style>
:root {{
  --cs-bg: #0B0D12; --cs-surface: #11141B; --cs-surface-2: #161A23;
  --cs-border: #232838; --cs-text: #E6E8EE; --cs-muted: #8B93A7; --cs-accent: #7C8CFF;
}}
.stApp {{ background: var(--cs-bg); color: var(--cs-text); }}
[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }}
h1, h2, h3, h4 {{ letter-spacing: -0.01em; font-weight: 600; }}
h3 {{ font-size: 1.05rem; }}

/* sidebar */
[data-testid="stSidebar"] {{
  background: var(--cs-surface); border-right: 1px solid var(--cs-border);
}}
[data-testid="stSidebar"] .block-container {{ padding-top: 1.4rem; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 2px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{
  padding: 7px 10px; border-radius: 8px; width: 100%; cursor: pointer;
}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: var(--cs-surface-2); }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
  background: rgba(124,140,255,0.14); color: #FFFFFF;
}}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display: none; }}

/* cards and tiles */
[data-testid="stVerticalBlockBorderWrapper"] {{
  border-radius: 12px; border-color: var(--cs-border); background: var(--cs-surface);
}}
[data-testid="stMetric"] {{ background: var(--cs-surface); border-radius: 12px; }}
[data-testid="stMetricValue"] {{ font-size: 1.7rem; font-weight: 600; }}
[data-testid="stMetricLabel"] {{ color: var(--cs-muted); }}
[data-testid="stExpander"] {{ border-color: var(--cs-border); border-radius: 10px; }}

/* buttons */
.stButton > button {{
  border-radius: 8px; font-weight: 500; border: 1px solid var(--cs-border);
  background: var(--cs-surface-2); color: var(--cs-text);
}}
.stButton > button:hover {{ border-color: var(--cs-accent); color: #FFFFFF; }}
.stButton > button[kind="primary"] {{
  background: var(--cs-accent); color: #0B0D12; border-color: var(--cs-accent);
}}
.stButton > button[kind="primary"]:hover {{ filter: brightness(1.08); color: #0B0D12; }}

/* badges, text blocks, stage cards */
.cs-badge {{
  display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.74rem;
  font-weight: 600; letter-spacing: 0.02em; border: 1px solid transparent; white-space: nowrap;
}}
{_BADGE_RULES}
.cs-muted {{ color: var(--cs-muted); font-size: 0.86rem; }}
.cs-eyebrow {{
  color: var(--cs-muted); font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em;
  text-transform: uppercase;
}}
.cs-block {{
  background: var(--cs-surface-2); border: 1px solid var(--cs-border); border-radius: 10px;
  padding: 14px 16px; white-space: pre-wrap; word-wrap: break-word; line-height: 1.55;
  font-size: 0.93rem;
}}
.cs-stage {{
  background: var(--cs-surface); border: 1px solid var(--cs-border); border-radius: 12px;
  padding: 14px; height: 100%;
}}
.cs-stage .cs-name {{ font-weight: 600; margin: 4px 0 8px 0; }}
.cs-brand {{ font-weight: 650; font-size: 1.02rem; letter-spacing: -0.01em; }}
.cs-sub {{ color: var(--cs-muted); font-size: 0.8rem; margin-bottom: 14px; }}
.cs-quote {{ border-left: 2px solid var(--cs-accent); padding-left: 10px; color: #C7CCDA; }}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
