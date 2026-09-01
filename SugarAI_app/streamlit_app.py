"""Compatibility shim for the deployed Streamlit Community Cloud app.

sugar-ai.streamlit.app was deployed when the app lived at
``SugarAI_app/streamlit_app.py``. Commit af8a937 ("Sugar major update") moved it
to ``app/streamlit_app.py``, but the Cloud deployment still points at the old
path, so the clone has no entrypoint and the app fails to boot.

This shim executes the real app under its own path, so ROOT resolution in
app/streamlit_app.py still lands on the repository root.

Delete this file once the Cloud entrypoint is repointed to app/streamlit_app.py.
"""
from pathlib import Path

_real = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
exec(  # noqa: S102 - deliberate: run the real entrypoint in this process
    compile(_real.read_text(encoding="utf-8"), str(_real), "exec"),
    {"__file__": str(_real), "__name__": "__main__"},
)
