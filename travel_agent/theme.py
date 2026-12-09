"""Per-session light/dark theme switch for Streamlit.

Streamlit has no API to change the theme for one user at runtime (changing
the global config would flip it for every visitor), so we inject CSS for the
current session only. When the requested theme matches the one Streamlit is
already showing, nothing is injected.
"""

from __future__ import annotations

PALETTES = {
    "dark": {
        "bg": "#0e1117", "bg2": "#161b22", "panel": "#1c2128", "text": "#e6edf3",
        "muted": "#9da7b3", "border": "#30363d", "accent": "#2dd4bf",
    },
    "light": {
        "bg": "#ffffff", "bg2": "#f6f8fa", "panel": "#ffffff", "text": "#1f2328",
        "muted": "#59636e", "border": "#d0d7de", "accent": "#0f766e",
    },
}


def theme_css(mode: str) -> str:
    p = PALETTES[mode]
    return f"""
<style>
:root {{ color-scheme: {mode}; }}
[data-testid="stApp"], [data-testid="stHeader"], [data-testid="stBottom"] > div,
[data-testid="stMain"], .main {{ background-color: {p['bg']} !important; color: {p['text']} !important; }}
[data-testid="stSidebar"], [data-testid="stSidebar"] > div {{ background-color: {p['bg2']} !important; }}
[data-testid="stApp"] p, [data-testid="stApp"] li, [data-testid="stApp"] label, [data-testid="stApp"] span,
[data-testid="stApp"] h1, [data-testid="stApp"] h2, [data-testid="stApp"] h3, [data-testid="stApp"] h4,
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] {{ color: {p['text']} !important; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{ color: {p['muted']} !important; }}
[data-testid="stChatMessage"] {{ background-color: {p['bg2']} !important; }}
[data-testid="stExpander"] details, [data-testid="stForm"], [data-testid="stStatusWidget"],
[data-testid="stExpander"] summary {{ background-color: {p['panel']} !important; border-color: {p['border']} !important; }}
input, textarea, [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="textarea"],
[data-testid="stChatInput"], [data-testid="stChatInput"] > div {{
  background-color: {p['panel']} !important; color: {p['text']} !important; border-color: {p['border']} !important; }}
[data-baseweb="popover"] ul, [data-baseweb="menu"] {{ background-color: {p['panel']} !important; color: {p['text']} !important; }}
button[kind="secondary"], [data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"] {{
  background-color: {p['panel']} !important; color: {p['text']} !important; border-color: {p['border']} !important; }}
[data-baseweb="tab-list"] button {{ color: {p['muted']} !important; }}
[data-baseweb="tab-list"] button[aria-selected="true"] {{ color: {p['accent']} !important; }}
input::placeholder, textarea::placeholder {{ color: {p['muted']} !important; opacity: 1 !important; }}
code {{ background-color: {p['bg2']} !important; color: {p['accent']} !important; }}
[data-testid="stDataFrame"] {{ border-color: {p['border']} !important; }}
</style>
"""
