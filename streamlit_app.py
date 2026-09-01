"""Root entrypoint for Streamlit Community Cloud.

Streamlit Cloud's default main-file path is ``streamlit_app.py`` at the
repository root. The real app lives in ``app/streamlit_app.py``; this module
executes it under its own path so that ROOT resolution inside that file still
resolves to the repository root.

Keeping this file means the repository deploys correctly under Cloud's default
settings, with no per-deployment configuration.
"""
from pathlib import Path

_real = Path(__file__).resolve().parent / "app" / "streamlit_app.py"
exec(  # noqa: S102 - deliberate: run the real entrypoint in this process
    compile(_real.read_text(encoding="utf-8"), str(_real), "exec"),
    {"__file__": str(_real), "__name__": "__main__"},
)
