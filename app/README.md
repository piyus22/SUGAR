# The original Streamlit demo

```bash
make app            # local, with auto-reload on save
```

`.streamlit/config.toml` sets `runOnSave = true` and `watchdog` is in
`requirements-dev.txt`, so editing anything under `src/` or `app/` re-runs the app
automatically — no browser refresh.

**Deploying to Streamlit Community Cloud:** point it at `app/streamlit_app.py`.
Two things make this work without a build step, since Community Cloud clones the repo
and cannot run `make`:

- `models/screening_model.pkl` is tracked in git (a deliberate exception in `.gitignore`),
  as are `reports/figures/` and `reports/tables/` — the app renders them at runtime.
- If the model artifact is missing anyway, the app trains it on first load (~4s, cached),
  so a fresh clone still works.
