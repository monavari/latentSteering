# Gemma 3 Activation Steering Laboratory

An educational, reproducible Streamlit dashboard for residual-stream interventions in `google/gemma-3-1b-it`, with real Google DeepMind Gemma Scope 2 SAEs. It implements contrastive activation addition, SPARE-style Gemma 3 steering, fixed-plane angular steering, and direct SAE feature interventions. It never silently substitutes a mock SAE.

## Setup

Python 3.11+ is required. Accept the gated [Gemma 3 licence](https://huggingface.co/google/gemma-3-1b-it) while signed into Hugging Face and create a read token.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export HF_TOKEN=hf_your_read_token
streamlit run app.py
```

Codespaces uses [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json), installs dependencies automatically, and forwards port 8501. Put `HF_TOKEN` in a Codespaces secret. The password field is session-only; tokens are never logged, exported, or written.

CPU inference uses float32 and typically needs roughly 8–16 GB resident memory, depending on generation length and whether a 16K SAE is loaded. Loading can take minutes and CPU generation may take several seconds per token. CUDA prefers bfloat16; MPS uses float16. Quantisation is optional and labelled because it can shift the SAE activation distribution.

## Experimental protocol

Examples are grouped by entity into 60% calibration, 20% validation, and 20% final test. First verify that the uncontextualized model prefers the expected parametric answer; exclude failures. Calibration constructs directions and selects SAE features. Validation alone selects layers, intensities, and thresholds. Final test examples never affect those choices.

Layer Lab first measures projection AUROC, regularised-probe validation accuracy, Cohen's d, split-half stability, direction norm, and median activation norm. It then causally evaluates 4–6 candidates using teacher-forced answer margins, neutral KL divergence, NLL degradation, and intervention norm. The recommendation maximises validation behavioral gain under safety constraints, breaking ties by collateral damage and intervention strength. Probe accuracy alone never chooses a layer.

The bundled examples are **educational only**. Serious conclusions require a larger audited upload. Compact artifacts should contain only selected feature rows/columns and reproducibility metadata, not a complete SAE.

## Scientific limitations

Steering is correlational until causal evaluation demonstrates otherwise. Prompt sensitivity, small calibration sets, polysemantic features, nonlinear downstream computation, and distribution shift matter. PCA plots distort geometry. Quantisation may invalidate SAE calibration. Direct latent edits do not imply monosemantic or causally isolated features. Original SPARE Gemma 2 9B feature IDs cannot transfer to Gemma 3.

Gemma Scope SAE weights are pretrained interpretability dictionaries, **not ready-made universal honesty or truthfulness vectors**.

Run tests with `pytest -q`.

## Primary references

- [Gemma 3 1B IT](https://huggingface.co/google/gemma-3-1b-it)
- [Gemma Scope 2](https://huggingface.co/google/gemma-scope-2-1b-it) and [technical report](https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/Gemma_Scope_2_Technical_Paper.pdf)
- [ActAdd](https://arxiv.org/abs/2308.10248), [Contrastive Activation Addition](https://arxiv.org/abs/2312.06681), [SPARE](https://arxiv.org/abs/2410.15999), [Angular Steering](https://arxiv.org/abs/2510.26243)
