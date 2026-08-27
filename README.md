# Reading and Steering LLM Representations

A reproducible Streamlit laboratory for extracting one candidate behavior direction from Gemma 3 1B activations and using it consistently for:

    extract → detect → add → scale/flip → ablate → rotate → verify

The model weights remain frozen. All interventions are temporary forward-hook transformations at an explicitly reported residual-post layer and token scope.

## Scope

The application develops five operations around one normalized candidate direction:

- Detection reads signed alignment without modifying the model.
- Activation addition translates the residual state along the direction.
- Axis scaling/reflection resizes or flips only the existing parallel component.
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

The compact header reports the loaded concept, model, detection-selected layer, readout accuracy, evidence status, and cache state. Direction data and calibration live in one collapsible section. The main page places the prompt first, four intervention controls in aligned columns, and Unchanged/Addition/Axis scaling/Ablation/Rotation outputs below. Real captured activations are projected into the fixed steering plane to show before and after vectors and cosine changes.

Addition uses one signed slider from -1 to +1, labeled as movement toward the negative or positive *training contrast* stored in the direction artifact. These endpoint names are not behavioral guarantees. Axis scaling uses a factor where 1 is unchanged, 0 removes the parallel component, values above 1 amplify it, and negative values reflect it along the same fixed axis. Ablation names the complete contrast axis. Rotation uses -90 to +90 degrees.

The default dataset contains 100 unique contextual-versus-parametric conflicts balanced across geography, science, humanities, and math/technology/culture. Entity-grouped splitting reserves 60 examples for direction construction, 20 for layer and threshold validation, and 20 as an untouched final test set.

For bundled data, both contrast members use Gemma's native chat template with the same user question and randomized choices. Only the assistant response, `(A)` or `(B)`, changes. Residual-post activations are captured at the unique differing assistant choice token. Held-out causal screening uses the same chat-token position, normalized directions, strengths -1, -0.5, 0.5, and 1, and generation-path hooks. This follows the released CAA construction more closely than the retired plain-text cache.

For bundled knowledge conflicts, every generated result is literally matched against the contextual and parametric candidate strings. The app also generates an uncontextualized knowledge check. That check answers whether Gemma can recall the expected fact when the conflicting context is absent; it is explicitly not an activation intervention.

## Geometry

For normalized direction v, detection is the projection score:

    s = vᵀh

Addition is:

    h' = h + αv

Axis scaling/reflection is:

    h' = h + (γ - 1)(vᵀh)v

Here γ = 1 is unchanged, γ = 0 is ablation, γ > 1 amplifies the component, and γ < 0 reflects it along the same axis.

Directional ablation is:

    h' = h - β(vᵀh)v,    0 ≤ β ≤ 1

For a fixed orthonormal plane B = [b1 b2], with b1 equal to the behavior direction, rotation is:

    h' = (I - BBᵀ)h + B Rθ Bᵀh

The rotation implementation orthogonalizes the second basis direction, rotates only the plane component, leaves the orthogonal remainder unchanged, and is tested for norm preservation. Norm preservation does not guarantee semantic preservation, fluency, safety, or absence of distribution shift.

## Caching

Hugging Face caches model weights, Streamlit caches the live model, and .cache/latent_steering/ stores private versioned calibration pickles. Cache keys include the model commit, dtype, quantization, dataset hash, layer set, split size, hook site, token position, and extraction method. Cache files are atomic, permissioned to 0600, and Git-ignored. Never load pickle files from untrusted sources.

The native-chat cache is versioned separately from the earlier plain-text A/B cache because the prompt format and captured token changed. An enriched direction artifact stores the concept name, endpoint labels, model revision, layer-specific directions and thresholds, validation metrics, evidence level, causal-control status, and fixed-plane bases. Old numerical tensors are retained on disk but are not reused for this corrected protocol.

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
    python scripts/caa_protocol.py --force
    python scripts/caa_protocol.py --final-test

The first command recomputes a ten-prompt calibration; the second measures persistent-cache reuse. The full-protocol command fits 60 pairs, ranks on 20 validation pairs, screens the top eight layers at four normalized strengths, caches the results, and leaves the final 20 pairs untouched. The explicit final-test command freezes the validation-selected layer and strengths before evaluating that reserved split.

The measured Gemma 3 1B CPU run selected detection layer 11 at 90% paired validation accuracy. Its validation sweep selected layer 15 and strengths -0.5/+0.5: parametric choice accuracy increased from 50% to 65%, while positive steering produced 65% contextual choices. On the once-reserved 20-pair final test, however, both steered accuracies fell to 35% from a 50% baseline and the bidirectional effect reversed sign. The application therefore records this experiment as `failed_final_test`, not validated causal control.

## Primary references

- Panickssery et al., Contrastive Activation Addition: https://arxiv.org/abs/2312.06681
- Released CAA implementation and datasets: https://github.com/nrimsky/CAA
- Turner et al., Activation Addition: https://arxiv.org/abs/2308.10248
- Zou et al., Representation Engineering: https://arxiv.org/abs/2310.01405
- Vu and Nguyen, Angular Steering: https://arxiv.org/abs/2510.26243
- Dang and Ngo, Selective Steering: https://aclanthology.org/2026.findings-acl.529/
- Boxo et al., Caught in the Act: https://arxiv.org/abs/2508.19505
- Azaria and Mitchell, The Internal State of an LLM Knows When It Is Lying: https://arxiv.org/abs/2304.13734
