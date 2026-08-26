# latentSteering

Interactive Streamlit dashboard for activation steering with Gemma 2.

## Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

The gated Gemma models require a Hugging Face token with access to the selected
model. The preferred option is to set `HF_TOKEN` in the shell. You can also
enter it in the sidebar, or put the token alone in the local `.token` file.
`.token` is ignored by Git and should have permissions `600`. The app uses the
default system Python installation; no virtual environment or duplicate Python
libraries are needed. If GemmaScope cannot be loaded, SPARE automatically uses
a mock SAE so the educational demo remains functional.