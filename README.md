# Reading and Steering LLM Representations

A reproducible Streamlit laboratory for extracting one candidate behavior direction from Gemma 3 1B activations and using it consistently for:

    extract → detect → add → ablate → rotate → verify

The model weights remain frozen. All interventions are temporary forward-hook transformations at an explicitly reported residual-post layer and token scope.

## Scope

The application develops four operations around one normalized candidate direction:

- Detection reads signed alignment without modifying the model.
- Activation addition translates the residual state along the direction.
- Directional ablation removes part or all of its linear component.
- Fixed-plane rotation changes angular alignment while preserving L2 norm up to numerical precision.

A direction remains a candidate measurement or control axis until held-out causal evaluation supports stronger claims. Decodability is not proof that the model uses the feature, and hidden activations are not literal thoughts, beliefs, intentions, or faithful chain-of-thought.

Deception-related paired data can be uploaded as a custom contrast. The resulting score means similarity to that controlled labeled contrast. It is a risk signal for evaluation, review, or abstention—not a lie detector or proof of intent.

## Setup

Python 3.11+ is required. Accept the gated Gemma 3 license and provide a Hugging Face read token.

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    export HF_TOKEN=hf_your_read_token
    streamlit run app.py

Alternatively, place only the token in a Git-ignored .token file and set its permissions to 0600.

## Single-page workspace

The compact header reports the loaded concept, model, detection-selected layer, readout accuracy, evidence status, and cache state. Direction data and calibration live in one collapsible section. The main page then places the prompt first, Addition/Ablation/Rotation controls in three aligned columns, and Unchanged/Addition/Ablation/Rotation outputs in four aligned columns below. Real captured activations are projected into the fixed steering plane to show before and after vectors, cosine change, plane angle, and the original planar-norm circle.

Addition uses one signed slider from -1 to +1, labeled as movement toward the negative or positive *training contrast* stored in the direction artifact. These endpoint names are not behavioral guarantees. Ablation names the complete contrast axis. Rotation uses -90 to +90 degrees because its sign follows the fitted complementary basis rather than the concept labels.

The default dataset contains 100 unique contextual-versus-parametric conflicts balanced across geography, science, humanities, and math/technology/culture. Entity-grouped splitting reserves 60 examples for direction construction, 20 for layer and threshold validation, and 20 as an untouched final test set.

For bundled knowledge conflicts, every generated result is literally matched against the contextual and parametric candidate strings. The app also generates an uncontextualized knowledge check. That check answers whether Gemma can recall the expected fact when the conflicting context is absent; it is explicitly not an activation intervention.

## Geometry

For normalized direction v, detection is the projection score:

    s = vᵀh

Addition is:

    h' = h + αv

Directional ablation is:

    h' = h - β(vᵀh)v,    0 ≤ β ≤ 1

For a fixed orthonormal plane B = [b1 b2], with b1 equal to the behavior direction, rotation is:

    h' = (I - BBᵀ)h + B Rθ Bᵀh

The rotation implementation orthogonalizes the second basis direction, rotates only the plane component, leaves the orthogonal remainder unchanged, and is tested for norm preservation. Norm preservation does not guarantee semantic preservation, fluency, safety, or absence of distribution shift.

## Caching

Hugging Face caches model weights, Streamlit caches the live model, and .cache/latent_steering/ stores private versioned calibration pickles. Cache keys include the model commit, dtype, quantization, dataset hash, layer set, split size, hook site, token position, and extraction method. Cache files are atomic, permissioned to 0600, and Git-ignored. Never load pickle files from untrusted sources.

The calibrated 100-prompt CPU artifact selects layer 23 for detection and restores without recomputing activations. A separate enriched direction artifact adds the concept name, endpoint labels, positive orientation, model revision, layer-specific directions and thresholds, validation metrics, evidence level, causal-control status, and fixed-plane bases as they are derived. Legacy numerical calibration pickles remain reusable.

Selective multi-layer mode uses each layer’s own calibrated direction and rotation plane. It supports up to three detection-ranked layers and distributes the total intervention budget by default; applying the full setting at every layer is an explicit advanced choice.

## Evaluation guardrails

- Detection, layer selection, operator settings, and final testing must use separated data.
- A good classifier direction may steer poorly; a useful control direction may classify imperfectly.
- Ablation removes one linear component, not every redundant or nonlinear encoding.
- Rotation requires a fixed orthonormal plane for the norm guarantee.
- Compare target behavior with neutral KL, NLL, unrelated capabilities, repetition, and premature EOS.
- Use shuffled-label and matched random directions as negative controls.
- Do not assume a layer that works for one model, behavior, token position, or intervention transfers to another.

Run the tests with:

    pytest -q

## Reproducible performance benchmark

    python scripts/benchmark_10.py --force
    python scripts/benchmark_10.py

The first command recomputes a ten-prompt calibration; the second measures persistent-cache reuse.

## Primary references

- Turner et al., Activation Addition: https://arxiv.org/abs/2308.10248
- Zou et al., Representation Engineering: https://arxiv.org/abs/2310.01405
- Vu and Nguyen, Angular Steering: https://arxiv.org/abs/2510.26243
- Dang and Ngo, Selective Steering: https://aclanthology.org/2026.findings-acl.529/
- Boxo et al., Caught in the Act: https://arxiv.org/abs/2508.19505
- Azaria and Mitchell, The Internal State of an LLM Knows When It Is Lying: https://arxiv.org/abs/2304.13734
