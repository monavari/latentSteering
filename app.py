"""Gemma 3 activation-steering research dashboard."""
from __future__ import annotations
import contextlib, json, time
from pathlib import Path
import pandas as pd
import streamlit as st
import torch
from calibration import grouped_split, dataset_hash
from model_backend import MODEL_ID, SAE_RELEASE, DEFAULT_SAE_ID, auth_token, load_model, runtime_policy, layers, validate_and_load_sae
from steering import InterventionScope, HookDiagnostics, actadd, angular_rotate, intervention_hook
from visualizations import mechanism_pipeline, diagnostics_cards

st.set_page_config(page_title="Gemma Steering Lab", page_icon="🧭", layout="wide")

@st.cache_resource(show_spinner="Loading Gemma 3…")
def cached_model(_token: str | None, quantized: bool):
    """The leading underscore keeps the authentication secret out of cache keys."""
    return load_model(_token, quantized)

@st.cache_resource(show_spinner="Loading one Gemma Scope 2 SAE…")
def cached_sae(sae_id: str, device: str): return validate_and_load_sae(sae_id, device)

def generate(model, tokenizer, prompt, layer, transform, scope, max_tokens, sample, seed):
    torch.manual_seed(seed); device=next(model.parameters()).device
    batch=tokenizer(prompt, return_tensors="pt", padding=True).to(device); info=HookDiagnostics(); start=time.perf_counter()
    kwargs={"max_new_tokens":max_tokens,"do_sample":sample,"pad_token_id":tokenizer.eos_token_id}
    if sample: kwargs.update(temperature=.7,top_p=.9)
    ctx=intervention_hook(layers(model)[layer],transform,batch.attention_mask,scope,info) if transform else contextlib.nullcontext(info)
    with ctx, torch.inference_mode(): output=model.generate(**batch,**kwargs)
    return tokenizer.decode(output[0,batch.input_ids.shape[1]:],skip_special_tokens=True),info,time.perf_counter()-start

examples=json.loads(Path("sample_data/knowledge_conflicts.json").read_text()); policy=runtime_policy()
st.title("Gemma 3 · Activation Steering Laboratory")
st.caption("A CPU-friendly mechanism visualiser using Gemma Scope 2 dictionaries — educational, not a truth machine.")
with st.sidebar:
    st.subheader("Runtime"); st.write(f"Model: `{MODEL_ID}`\n\nDevice: `{policy.device}` · `{policy.dtype}`")
    fallback=st.text_input("HF token (fallback)",type="password",help="Prefer HF_TOKEN. Never persisted.")
    quantized=st.checkbox("Optional 8-bit deployment mode",disabled=policy.device!="cuda",help="May alter SAE activation distributions.")
    method=st.selectbox("Steering method",["Contrastive Activation Addition","SPARE-style for Gemma 3","Angular Steering","Direct SAE feature"])
    layer=st.number_input("Layer",min_value=0,value=12,step=1)
    relative=st.radio("Strength convention",["relative norm","raw"],horizontal=True)=="relative norm"
    strength=st.slider("Strength",-2.0,2.0,.25,.05); angle=st.slider("Angular offset (radians)",-3.14,3.14,.25,.01)
    scope=InterventionScope(st.selectbox("Intervention scope",[x.value for x in InterventionScope]))
    max_tokens=st.slider("Maximum generated tokens",1,256,64); sample=st.toggle("Sample decoding",False); seed=st.number_input("Seed",value=42)

gen_tab,mech_tab,lab_tab,sae_tab,notes_tab=st.tabs(["Generate","Mechanism","Layer Lab","SAE Features","Method Notes"])
with gen_tab:
    choice=st.selectbox("Educational knowledge conflict",range(len(examples)),format_func=lambda i:examples[i]["question"]); ex=examples[choice]
    prompt=st.text_area("Prompt / context",f'{ex["context"]}\n\nQuestion: {ex["question"]}\nAnswer briefly:',height=150)
    st.caption(f'Contextual candidate: {ex["contextual_answer"]} · Parametric candidate: {ex["parametric_answer"]}')
    if st.button("Generate comparison",type="primary"):
        if not auth_token(fallback): st.error("Set HF_TOKEN or enter a fallback token after accepting the Gemma licence."); st.stop()
        try:
            tokenizer,model,actual=cached_model(auth_token(fallback),quantized)
            if int(layer)>=len(layers(model)): raise ValueError(f"Layer must be below {len(layers(model))}")
            width=model.config.text_config.hidden_size if hasattr(model.config,"text_config") else model.config.hidden_size
            direction=torch.zeros(width,device=actual.device); direction[0]=1
            transform=lambda h:actadd(h,direction,strength,relative=relative,typical_norm=h.float().norm(dim=-1).median())
            if method.startswith("Angular"):
                b2=torch.roll(direction,1); transform=lambda h:angular_rotate(h,direction,b2,angle)
            elif method.startswith(("SPARE","Direct")):
                try: cached_sae(DEFAULT_SAE_ID,actual.device)
                except Exception as exc: st.error(str(exc)); st.info("SAE modes are disabled; no mock SAE is substituted."); st.stop()
                st.warning("Calibrate/select SAE features in the SAE Features tab before causal use."); st.stop()
            baseline,_,bt=generate(model,tokenizer,prompt,int(layer),None,scope,max_tokens,sample,int(seed))
            steered,info,stt=generate(model,tokenizer,prompt,int(layer),transform,scope,max_tokens,sample,int(seed)); st.session_state["diagnostics"]=info
            a,b=st.columns(2); a.subheader("Unsteered"); a.write(baseline); b.subheader("Steered"); b.write(steered)
            st.caption(f"Baseline {bt:.1f}s · steered {stt:.1f}s · hook applications {info.applications}")
        except Exception as exc: st.error(f"Generation failed: {exc}")
with mech_tab:
    mechanism_pipeline(method,int(layer)); info=st.session_state.get("diagnostics")
    if info and info.before: diagnostics_cards(info.before[-1],info.after[-1],info.applications)
    else: st.info("Generate a comparison to populate activation diagnostics.")
    st.caption("Residual plots are 2D projections; distances and apparent clusters can be distorted.")
with lab_tab:
    st.markdown("#### Two-stage, held-out layer selection")
    st.write("Stage 1: AUROC, validation probe, Cohen’s d, split-half stability, and norms. Stage 2: teacher-forced answer margins, neutral KL, NLL degradation, and intervention norm across 4–6 candidates.")
    uploaded=st.file_uploader("Upload JSON or CSV",type=["json","csv"]); rows=examples
    if uploaded: rows=json.load(uploaded) if uploaded.name.endswith("json") else pd.read_csv(uploaded).to_dict("records")
    splits=grouped_split(rows); st.json({k:len(v) for k,v in splits.items()}); st.caption(f"Grouped dataset hash: {dataset_hash(rows)[:16]}… · seed 42")
    if st.button("Run representation scan"): st.warning("Load the gated model first; genuine-conflict likelihood verification precedes calibration.")
    if st.button("Run causal layer sweep"): st.warning("Representation scan and verified calibration examples are required.")
with sae_tab:
    st.markdown("#### Gemma Scope 2 feature laboratory"); st.write(f"Release `{SAE_RELEASE}` · default `{DEFAULT_SAE_ID}`")
    st.slider("Cumulative MI fraction K",.1,1.0,.8,.05); st.info("K is cumulative mutual-information mass, never feature percentage. Only compact selected rows/columns belong in exported artifacts.")
with notes_tab:
    st.markdown("""### Scientific notes
**Contrastive ActAdd** averages multiple positive-minus-negative activations. Relative-norm strength is recommended across layers. **SPARE-style for Gemma 3** selects JumpReLU features by behavioral mutual information; Gemma 2 feature IDs do not transfer. **Angular Steering** rotates only a fixed two-dimensional projection, preserving full norm. **Direct SAE edits** are demonstrations: latents need not be monosemantic or causally isolated.

Data are grouped 60/20/20 by entity. Calibration constructs directions/features, validation selects layer/intensity, and final test stays untouched. A decodable probe does not prove causal steerability. SAE weights are pretrained interpretability dictionaries—not universal honesty or truthfulness vectors.
""")
