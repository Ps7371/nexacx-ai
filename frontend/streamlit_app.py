"""Streamlit entry point.

    uv run streamlit run frontend/streamlit_app.py

The dashboard needs the API to be running (see the README). It reads the API address from the
``SUPPORT_API_URL`` environment variable (default ``http://127.0.0.1:8000``).
"""

import streamlit as st
from support_ui import client as api
from support_ui import pages, theme

st.set_page_config(
    page_title="Customer Support",
    page_icon=":material/support_agent:",
    layout="wide",
    initial_sidebar_state="expanded",
)
theme.inject()
pages.run(api.build_client())
