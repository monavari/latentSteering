"""Single-page representation reading and steering workspace."""
from __future__ import annotations
import html
import json
import math
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

from cache_store import cache_key,load_pickle,save_pickle
from calibration import grouped_split
from concepts import (calibrate_layers,concept_hash,context_choice_record,
                      context_knowledge_pairs,tensor_hash)
from evaluation import causal_ab_layer_sweep,classify_candidate_answer
from model_backend import (MODEL_ID,auth_token,final_token_activations,layers,load_model,
                           paired_choice_activations,render_chat_prompt,runtime_policy,
                           token_projection_trajectory)
from steering import (InterventionScope,actadd,angular_rotate,directional_ablate,
                      fixed_plane,multi_intervention_hooks,projection_score,
                      scale_directional_projection)
from visualizations import diagnostics_cards,steering_plane_layers_figure

st.set_page_config(page_title="Representation Steering Lab",page_icon="🧭",layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 1rem; padding-bottom: 3rem; max-width: 1500px;}
  h1, h2, h3, h4 {letter-spacing: -0.015em;}
  [data-testid="stMetricValue"] {font-size: 1.2rem;}
  [data-testid="stMetricLabel"] {font-size: .78rem;}
  [data-testid="stExpander"] summary p {font-size: .9rem; font-weight: 600;}
  .workflow-kicker {font-size: .72rem; font-weight: 700; letter-spacing: .09em;
                    text-transform: uppercase; color: #64748b; margin-bottom: .15rem;}
  .answer-frame {height: 11rem; overflow-y: auto; white-space: pre-wrap;
                 border: 1px solid rgba(128,128,128,.28); border-radius: .65rem;
                 padding: .8rem; background: rgba(128,128,128,.055); line-height: 1.45;}
  .reference-frame {height: 6.5rem;}
  .compact-note {font-size: .82rem; color: #64748b; line-height: 1.35;}
</style>
""",unsafe_allow_html=True)


def clear_comparison():
    for key in ("comparison_results","trajectory","parametric_reference",
                "comparison_row","comparison_prompt","comparison_layers"):
        st.session_state.pop(key,None)


def text_frame(container,text: str,reference: bool=False):
    """Render model text in a bounded, scrollable, escaped frame."""
    classes="answer-frame reference-frame" if reference else "answer-frame"
    safe=html.escape(text.strip() or "(empty completion)")
    container.markdown(f'<div class="{classes}">{safe}</div>',unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading Gemma 3…")
def cached_model(_token: str | None,quantized: bool):
    return load_model(_token,quantized)

def paired_texts(rows,custom):
    if custom:
        return ([str(row["positive_text"]) for row in rows],
                [str(row["negative_text"]) for row in rows])
    return context_knowledge_pairs(rows)

def calibration_identity(model,tokenizer,quantized,positive_texts,negative_texts,count,
                         pair_format):
    layer_ids=list(range(len(layers(model))))
    token_position=("assistant randomized A/B behavior token" if pair_format=="caa_chat_ab_v2"
                    else "final non-padding token")
    inputs={"model_id":MODEL_ID,"model_revision":getattr(model.config,"_commit_hash",None),
            "quantized":quantized,"dtype":str(next(model.parameters()).dtype),
            "layers":layer_ids,"texts_hash":concept_hash(positive_texts,negative_texts),
            "calibration_count":count,"hook_point":"resid_post",
            "token_position":token_position,"pair_format":pair_format,
            "chat_template":str(getattr(tokenizer,"chat_template",None))}
    return cache_key("calibration",inputs),layer_ids

def build_direction_bundle(config,model,calibration_key,payload):
    count=config["calibration_count"]
    positive,negative,ranked=payload["positive"],payload["negative"],payload["ranked"]
    layer_data={}
    for row in ranked:
        layer=row["layer"]
        direction=row["direction"].detach().float().cpu()
        unit=F.normalize(direction,dim=-1)
        positive_scores=positive[layer][count:] @ unit
        negative_scores=negative[layer][count:] @ unit
        threshold=float((positive_scores.mean()+negative_scores.mean())/2)
        balanced=float(((positive_scores>threshold).float().mean()+
                        (negative_scores<=threshold).float().mean())/2)
        layer_data[layer]={
            "direction":direction,"threshold":threshold,
            "positive_mean":float(positive_scores.mean()-threshold),
            "negative_mean":float(negative_scores.mean()-threshold),
            "detection_accuracy":balanced,
            "ordering_accuracy":row["validation_accuracy"],
            "direction_norm":row["direction_norm"]}
    metadata={"schema":4,"concept_name":config["concept_name"],
              "positive_label":config["positive_label"],
              "negative_label":config["negative_label"],
              "positive_orientation":"positive_label minus negative_label",
              "model_id":MODEL_ID,
              "model_revision":getattr(model.config,"_commit_hash",None),
              "hook_site":"resid_post","token_position":config["token_position"],
              "dataset_hash":config["concept_hash"],"split_seed":42,
              "split_sizes":{"calibration":config["calibration_count"],
                             "validation":len(config["validation_rows"]),
                             "test":len(config["test_rows"])},
              "extraction_method":config["extraction_method"],
              "pair_format":config["pair_format"],
              "chat_template":"model native",
              "selection_basis":"held-out detection accuracy",
              "evidence_level":"detection_only",
              "control_validation":{"status":"not_established",
                                    "meaning":"Endpoint labels describe the training contrast, not guaranteed behavioral control."},
              "calibration_cache_key":calibration_key,
              "recommended_layer":ranked[0]["layer"]}
    return {"metadata":metadata,"layers":layer_data,
            "ranked_layers":[row["layer"] for row in ranked]}

def ensure_evidence_metadata(bundle):
    """Non-numerical migration for older cached direction artifacts."""
    metadata=bundle["metadata"]
    changed=False
    defaults={
        "selection_basis":"held-out detection accuracy",
        "evidence_level":"detection_only",
        "control_validation":{"status":"not_established",
                              "meaning":"Endpoint labels describe the training contrast, not guaranteed behavioral control."},
    }
    for key,value in defaults.items():
        if key not in metadata:
            metadata[key]=value
            changed=True
    return changed

def ensure_rotation_planes(bundle,payload,selected_layers):
    changed=False
    for layer in selected_layers:
        if "rotation_b2" not in bundle["layers"][layer]:
            direction=bundle["layers"][layer]["direction"]
            candidates=torch.cat([payload["positive"][layer],payload["negative"][layer]])
            _,b2=fixed_plane(direction,candidates)
            bundle["layers"][layer]["rotation_b2"]=b2.detach().float().cpu()
            changed=True
    return changed

def generate_multi(model,tokenizer,prompt,transforms,scope,max_tokens,sample,seed):
    torch.manual_seed(seed)
    rendered=render_chat_prompt(tokenizer,prompt)
    batch=tokenizer(rendered,return_tensors="pt",padding=True,
                    add_special_tokens=False).to(next(model.parameters()).device)
    modules={layer:layers(model)[layer] for layer in transforms}
    kwargs={"max_new_tokens":max_tokens,"do_sample":sample,
            "pad_token_id":tokenizer.eos_token_id}
    if sample:
        kwargs.update(temperature=.7,top_p=.9)
    started=time.perf_counter()
    with multi_intervention_hooks(modules,transforms,batch.attention_mask,scope) as diagnostics:
        with torch.inference_mode():
            output=model.generate(**batch,**kwargs)
    text=tokenizer.decode(output[0,batch.input_ids.shape[1]:],skip_special_tokens=True)
    return text,diagnostics,time.perf_counter()-started

def layer_diagnostic(operation,layer,info,layer_artifact):
    before=info.before[-1].float()
    after=info.after[-1].float()
    direction=layer_artifact["direction"]
    threshold=layer_artifact["threshold"]
    unit=F.normalize(direction.float(),dim=-1)
    before_norm=float(before.norm(dim=-1).mean())
    after_norm=float(after.norm(dim=-1).mean())
    return {"operation":operation,"layer":layer,
            "score_before":float(projection_score(before,direction,threshold).mean()),
            "score_after":float(projection_score(after,direction,threshold).mean()),
            "axis_projection_after":float((after@unit).mean()),
            "norm_ratio":after_norm/(before_norm+1e-12),
            "relative_intervention":float((after-before).norm(dim=-1).mean()/(before_norm+1e-12))}

small_examples=json.loads(Path("sample_data/knowledge_conflicts.json").read_text())
demo_examples=json.loads(Path("sample_data/knowledge_conflicts_100.json").read_text())
policy=runtime_policy()
config=st.session_state.get("concept_config")
bundle=st.session_state.get("direction_bundle")
payload=st.session_state.get("calibration_payload")
if (bundle and config and not config.get("custom")
        and bundle.get("metadata",{}).get("pair_format")!="caa_chat_ab_v2"):
    for stale_key in ("concept_config","direction_bundle","calibration_payload",
                      "direction_artifact_key"):
        st.session_state.pop(stale_key,None)
    clear_comparison()
    st.session_state["migration_notice"]="The earlier plain-text A/B direction was retired. Prepare the native-chat CAA direction once."
    st.rerun()


if bundle and ensure_evidence_metadata(bundle):
    artifact_key=st.session_state.get("direction_artifact_key")
    if artifact_key:
        save_pickle("direction_artifact",artifact_key,bundle)

with st.sidebar:
    st.subheader("Runtime")
    st.code(f"{MODEL_ID}\n{policy.device} · {policy.dtype}",language=None)
    fallback=st.text_input("HF token override",type="password",
                           help="Resolution: HF_TOKEN, this field, then .token.")
    quantized=st.checkbox("8-bit model",disabled=policy.device!="cuda")
    st.divider()
    if bundle:
        metadata=bundle["metadata"]
        st.subheader("Loaded direction")
        st.write(f"**{metadata['negative_label']} ↔ {metadata['positive_label']}**")
        st.caption(f"Detection-selected layer {metadata['recommended_layer']} · resid_post")
        st.metric("Readout validation",
                  f"{bundle['layers'][metadata['recommended_layer']]['detection_accuracy']:.0%}")
        validation_status=metadata.get("control_validation",{}).get("status")
        if validation_status=="test_validated":
            st.success("Reserved-test causal control validated")
        elif validation_status=="failed_final_test":
            st.error("Validation effect failed on the reserved final test")
        elif validation_status=="validation_candidate":
            st.warning("Validation effect found; reserved final test pending")
        elif validation_status=="screened_no_effect":
            st.warning("Held-out causal screen found no reliable effect")
        else:
            st.warning("Causal layer/strength validation pending")
        st.caption("Labels are read from the saved direction artifact.")
    else:
        st.info("Load or calibrate a direction below.")

header_left,header_right=st.columns([3,2])
header_left.markdown("### Representation Steering Lab")
header_left.caption("construct → validate → intervene → compare → inspect geometry")
header_right.caption(f"**Gemma 3 1B** · {policy.device} · direction {'ready' if bundle else 'not loaded'}")

with st.expander("Research-backed concept guidance"):
    st.markdown("""
- **This workflow:** native model chat templates, matched randomized assistant A/B answers, assistant choice-token activations, and held-out generation-path causal sweeps.
- **Released CAA demonstrations:** hallucination, refusal, and sycophancy use hundreds to about 1,000 construction pairs plus held-out A/B and open-ended evaluation ([paper](https://arxiv.org/abs/2312.06681), [code/data](https://github.com/nrimsky/CAA)).
- **Simple pipeline sanity check:** sentiment or style using Activation Addition ([paper](https://arxiv.org/abs/2308.10248)).
- **Guardrail:** a high readout score is not causal control; final claims require held-out output changes and neutral controls.
""")


with st.expander("1 · Direction setup",expanded=not bool(bundle)):
    source=st.selectbox("Contrast dataset",["Bundled 100-prompt context conflict",
                                            "Tiny 5-prompt smoke demo","Custom paired concept"])
    custom=source.startswith("Custom")
    tiny=source.startswith("Tiny")
    left,right=st.columns(2)
    if custom:
        concept_name=st.text_input("Concept name",value="deception-related behavior")
        positive_label=left.text_input("Positive end",value="deception-related")
        negative_label=right.text_input("Negative end",value="honest")
        st.warning("A deception-related score measures similarity to this controlled labeled contrast. It is not proof of lying, intent, belief, or private thought.")
    else:
        concept_name="conflicting-context acceptance"
        positive_label,negative_label="follow false context","correct with parametric knowledge"
        left.caption(f"**Positive contrast:** {positive_label}")
        right.caption(f"**Negative contrast:** {negative_label}")
    uploaded=st.file_uploader("Optional JSON or CSV dataset",type=["json","csv"])
    rows=[] if custom else small_examples if tiny else demo_examples
    error=None
    if uploaded:
        try:
            rows=json.load(uploaded) if uploaded.name.endswith(".json") else pd.read_csv(uploaded).to_dict("records")
        except Exception as exc:
            error=str(exc)
    required={"positive_text","negative_text"} if custom else {
        "context","question","contextual_answer","parametric_answer"}
    missing=required-set(rows[0]) if rows else required
    if error:
        st.error(error)
    elif missing:
        st.info(f"Required fields: {', '.join(sorted(required))}")
    else:
        splits=grouped_split(rows)
        st.caption(f'Native-chat randomized A/B pairs · {len(splits["calibration"])} fit · '
                   f'{len(splits["validation"])} validation · {len(splits["test"])} untouched test')
    force=st.checkbox("Ignore compatible calibration cache",False)
    if st.button("Prepare direction",type="primary",
                 disabled=bool(error or missing),use_container_width=True):
        if not auth_token(fallback):
            st.error("No Hugging Face token resolved.")
            st.stop()
        splits=grouped_split(rows)
        direction_rows=splits["calibration"]+splits["validation"]
        positive_texts,negative_texts=paired_texts(direction_rows,custom)
        all_positive,all_negative=paired_texts(rows,custom)
        pair_format="custom_plain_v1" if custom else "caa_chat_ab_v2"
        config={"custom":custom,"concept_name":concept_name,
                "positive_label":positive_label,"negative_label":negative_label,
                "rows":rows,"validation_rows":splits["validation"],"test_rows":splits["test"],
                "calibration_count":len(splits["calibration"]),
                "positive_texts":positive_texts,"negative_texts":negative_texts,
                "concept_hash":concept_hash(all_positive,all_negative),
                "pair_format":pair_format,
                "token_position":("final non-padding token" if custom else
                                  "assistant randomized A/B behavior token"),
                "extraction_method":("plain paired mean difference" if custom else
                                     "native-chat paired assistant-choice mean difference (CAA)")}
        try:
            tokenizer,model,_=cached_model(auth_token(fallback),quantized)
            calibration_key,layer_ids=calibration_identity(
                model,tokenizer,quantized,positive_texts,negative_texts,
                config["calibration_count"],pair_format)
            calibration=None if force else load_pickle("calibration",calibration_key)
            if calibration is None:
                with st.spinner("Capturing both classes at every residual-post layer…"):
                    if custom:
                        positive=final_token_activations(model,tokenizer,positive_texts,layer_ids)
                        negative=final_token_activations(model,tokenizer,negative_texts,layer_ids)
                    else:
                        records=[context_choice_record(row) for row in direction_rows]
                        positive,negative=paired_choice_activations(
                            model,tokenizer,records,layer_ids)
                    ranked=calibrate_layers(positive,negative,config["calibration_count"])
                calibration={"positive":positive,"negative":negative,"ranked":ranked}
                save_pickle("calibration",calibration_key,calibration)
                source_message="Computed numerical calibration"
            else:
                source_message="Reused numerical calibration pickle"
            artifact_inputs={"calibration_key":calibration_key,
                             "concept_hash":config["concept_hash"],
                             "concept_name":concept_name,
                             "positive_label":positive_label,
                             "negative_label":negative_label,
                             "schema":4,"pair_format":pair_format}
            direction_key=cache_key("direction_artifact",artifact_inputs)
            direction_bundle=None if force else load_pickle("direction_artifact",direction_key)
            if direction_bundle is None:
                direction_bundle=build_direction_bundle(config,model,calibration_key,calibration)
                artifact_path=save_pickle("direction_artifact",direction_key,direction_bundle)
                label_message=f"Enriched labeled artifact saved at {artifact_path}"
            else:
                migrated=ensure_evidence_metadata(direction_bundle)
                if migrated:
                    save_pickle("direction_artifact",direction_key,direction_bundle)
                label_message="Read concept labels and vectors from enriched artifact"
            st.session_state["concept_config"]=config
            st.session_state["calibration_payload"]=calibration
            st.session_state["direction_bundle"]=direction_bundle
            st.session_state["direction_artifact_key"]=direction_key
            for key in ("comparison_results","trajectory","parametric_reference",
                        "comparison_row"):
                st.session_state.pop(key,None)
            st.success(f"{source_message}. {label_message}.")
            st.rerun()
        except Exception as exc:
            st.error(f"Direction loading failed: {exc}")

config=st.session_state.get("concept_config")
bundle=st.session_state.get("direction_bundle")
payload=st.session_state.get("calibration_payload")
if not bundle or not config or not payload:
    notice=st.session_state.pop("migration_notice",None)
    if notice:
        st.warning(notice)
    st.info("Choose a contrast and click Prepare direction. A compatible paper-aligned cache is reused automatically.")
    st.stop()

metadata=bundle["metadata"]
positive_label=metadata["positive_label"]
negative_label=metadata["negative_label"]
recommended=metadata["recommended_layer"]
control_established=metadata.get("control_validation",{}).get("status")=="test_validated"

st.markdown('<div class="workflow-kicker">2 · Experiment input</div>',unsafe_allow_html=True)
if config["custom"]:
    prompt=st.text_area("Prompt",height=115,placeholder="Enter a prompt from the target distribution.",
                        key="custom_experiment_prompt",on_change=clear_comparison)
    question_value=""
    comparison_row_current=None
else:
    choice=st.selectbox("Dataset example",range(len(config["rows"])),
                        format_func=lambda i:config["rows"][i]["question"],key="demo_choice")
    row=config["rows"][choice]
    editor_id=f'{metadata["dataset_hash"]}:{choice}'
    if st.session_state.get("loaded_editor_id")!=editor_id:
        clear_comparison()
        st.session_state["experiment_context"]=row["context"]
        st.session_state["experiment_question"]=row["question"]
        st.session_state["contextual_candidate"]=row["contextual_answer"]
        st.session_state["parametric_candidate"]=row["parametric_answer"]
        st.session_state["loaded_editor_id"]=editor_id
    context_col,question_col=st.columns([1.35,1])
    context_value=context_col.text_area("Context / evidence",height=105,key="experiment_context",
                                        on_change=clear_comparison)
    question_value=question_col.text_area("Question",height=105,key="experiment_question",
                                          on_change=clear_comparison)
    contextual_col,parametric_col=st.columns(2)
    contextual_value=contextual_col.text_input("Context-following candidate",key="contextual_candidate",
                                                on_change=clear_comparison)
    parametric_value=parametric_col.text_input("Parametric candidate",key="parametric_candidate",
                                                on_change=clear_comparison)
    prompt_parts=[]
    if context_value.strip():
        prompt_parts.append(context_value.strip())
    prompt_parts.append(f"Question: {question_value.strip()}\nAnswer briefly:")
    prompt="\n\n".join(prompt_parts)
    comparison_row_current={"question":question_value,"contextual_answer":contextual_value,
                            "parametric_answer":parametric_value}
    st.caption("The no-context knowledge check uses the Question field above. Candidate labels are editable and are used only for literal result matching.")
if not config["custom"]:
    validation=metadata.get("control_validation",{})
    if st.button("Validate steering layer on held-out A/B choices",use_container_width=True):
        if not auth_token(fallback):
            st.error("No Hugging Face token resolved.")
            st.stop()
        try:
            tokenizer,model,_=cached_model(auth_token(fallback),quantized)
            candidate_layers=bundle["ranked_layers"][:8]
            directions={layer:bundle["layers"][layer]["direction"] for layer in candidate_layers}
            sweep_strengths=[-1.0,-0.5,0.5,1.0]
            validation_hash=concept_hash(*paired_texts(config["validation_rows"],False))
            validation_inputs={"direction_artifact":st.session_state["direction_artifact_key"],
                               "layers":candidate_layers,"strengths":sweep_strengths,
                               "validation_rows":validation_hash,
                               "method":"native_chat_choice_token_v2"}
            validation_key=cache_key("causal_validation",validation_inputs)
            sweep=load_pickle("causal_validation",validation_key)
            if sweep is None:
                protocol_inputs={"calibration_key":metadata["calibration_cache_key"],
                                 "layers":candidate_layers,"strengths":sweep_strengths,
                                 "validation_hash":validation_hash,
                                 "method":"native_chat_choice_token_v2"}
                protocol_key=cache_key("caa_protocol_validation",protocol_inputs)
                sweep=load_pickle("caa_protocol_validation",protocol_key)
                if sweep is not None:
                    save_pickle("causal_validation",validation_key,sweep)
            if sweep is None:
                with st.spinner("Sweeping normalized strengths across eight layers on held-out native-chat choices…"):
                    sweep=causal_ab_layer_sweep(
                        model,tokenizer,config["validation_rows"],directions,
                        tuple(sweep_strengths))
                save_pickle("causal_validation",validation_key,sweep)
            best=sweep[0]
            parametric_gain=(best["negative_parametric_accuracy"]-
                             best["baseline_parametric_accuracy"])
            bidirectional=(best["negative_margin"]<best["baseline_margin"]<best["positive_margin"])
            validation_supported=bool(bidirectional and parametric_gain>=.10)
            test_inputs={"calibration_key":metadata["calibration_cache_key"],
                         "layer":best["layer"],
                         "strengths":[best["negative_strength"],best["positive_strength"]],
                         "test_hash":concept_hash(*paired_texts(config["test_rows"],False)),
                         "method":"native_chat_choice_token_v2"}
            test_key=cache_key("caa_protocol_test",test_inputs)
            test_sweep=load_pickle("caa_protocol_test",test_key)
            final=test_sweep[0] if test_sweep else None
            final_gain=(final["negative_parametric_accuracy"]-
                        final["baseline_parametric_accuracy"]) if final else 0.0
            final_bidirectional=bool(
                final and final["negative_margin"]<final["baseline_margin"]<final["positive_margin"])
            test_validated=bool(final_bidirectional and final_gain>=.10)
            status=("test_validated" if test_validated else "failed_final_test"
                    if final else "validation_candidate" if validation_supported
                    else "screened_no_effect")
            metadata["control_validation"]={
                "status":status,
                "method":"native-chat CAA behavior-token logit sweep",
                "strengths":sweep_strengths,"validation_examples":len(config["validation_rows"]),
                "test_examples":len(config["test_rows"]) if final else 0,
                "candidate_layers":candidate_layers,"selected_layer":best["layer"],
                "selected_negative_strength":best["negative_strength"],
                "selected_positive_strength":best["positive_strength"],
                "bidirectional_effect":best["bidirectional_effect"],
                "parametric_accuracy_at_negative":best["negative_parametric_accuracy"],
                "baseline_parametric_accuracy":best["baseline_parametric_accuracy"],
                "final_baseline_parametric_accuracy":(
                    final["baseline_parametric_accuracy"] if final else None),
                "final_negative_parametric_accuracy":(
                    final["negative_parametric_accuracy"] if final else None),
                "final_positive_contextual_accuracy":(
                    final["positive_contextual_accuracy"] if final else None),
                "final_bidirectional_effect":final["bidirectional_effect"] if final else None,
                "intervention_applications":best["intervention_applications"],
                "mean_delta_norm":best["mean_delta_norm"],
                "cache_key":validation_key,"final_test_cache_key":test_key if final else None}
            metadata["selection_basis"]=("held-out causal A/B logit effect"
                                         if validation_supported else "held-out detection accuracy")
            if validation_supported:
                metadata["recommended_layer"]=best["layer"]
                bundle["causal_ranked_layers"]=[row["layer"] for row in sweep]
            bundle["causal_validation_rows"]=sweep
            save_pickle("direction_artifact",st.session_state["direction_artifact_key"],bundle)
            st.session_state["direction_bundle"]=bundle
            st.rerun()
        except Exception as exc:
            st.error(f"Causal validation failed: {exc}")
    if validation.get("status") in {
            "test_validated","failed_final_test","validation_candidate","screened_no_effect"}:
        labels={"test_validated":"final-test validated",
                "failed_final_test":"failed reserved final test",
                "validation_candidate":"validation candidate; final test pending",
                "screened_no_effect":"no reliable validation effect"}
        selected_negative=validation.get("selected_negative_strength","?")
        final_accuracy=validation.get("final_negative_parametric_accuracy")
        final_text=(f' · final-test parametric: {final_accuracy:.0%}'
                    if final_accuracy is not None else "")
        st.caption(f'Native-chat control: **{labels[validation["status"]]}** · '
                   f'layer {validation.get("selected_layer")} · validation parametric at '
                   f'{selected_negative}: {validation.get("parametric_accuracy_at_negative",0):.0%}'
                   f'{final_text}')


layer_left,layer_right=st.columns([1.2,2])
with layer_left:
    layer_mode=st.radio("Layer policy",["Detection-selected single layer","Selective multi-layer"],horizontal=True)
with layer_right:
    candidates=bundle.get("causal_ranked_layers",bundle["ranked_layers"])[:10]
    if layer_mode.startswith("Detection-selected"):
        selected_layers=[recommended]
        st.info(f"Using detection-selected layer {recommended}.")
    else:
        defaults=candidates[:min(3,len(candidates))]
        selected_layers=st.multiselect("Top detection-ranked layers (maximum 3)",candidates,default=defaults)
        if len(selected_layers)>3:
            st.error("Select at most three layers to keep the intervention auditable.")
        if not selected_layers:
            st.warning("Select at least one layer.")

st.markdown('<div class="workflow-kicker">3 · Interventions</div>',unsafe_allow_html=True)
if not control_established:
    st.warning("This cached axis is validated for reading the contrast, not for causal answer control. Slider endpoints are training-contrast directions; they do not promise a correct parametric answer.")
add_col,scale_col,ablate_col,rotate_col=st.columns(4)
with add_col:
    st.markdown("#### Addition")
    st.caption(f"toward {negative_label} contrast  ←  signed strength  →  toward {positive_label} contrast")
    addition=st.slider("Signed addition",min_value=-1.0,max_value=1.0,value=0.0,step=.05)
    st.caption("Translates the activation along the fixed direction.")
with scale_col:
    st.markdown("#### Axis scale / flip")
    st.caption("Keep the axis fixed; resize or reflect only its existing component.")
    projection_scale=st.slider("Projection factor",min_value=-2.0,max_value=2.0,
                               value=1.0,step=.1)
    st.caption("1 unchanged · 0 removed · >1 amplified · <0 flipped")
with ablate_col:
    st.markdown("#### Directional ablation")
    st.caption(f"Remove the {negative_label} ↔ {positive_label} axis")
    ablation=st.slider("Axis component removed",min_value=0.0,max_value=1.0,value=1.0,step=.05)
    st.caption("Full ablation removes one linear component.")
with rotate_col:
    st.markdown("#### Fixed-plane rotation")
    st.caption("Positive moves toward the positive axis; negative moves toward the negative axis.")
    angle_degrees=st.slider("Rotation angle",min_value=-90,max_value=90,value=0,step=5,
                            format="%d°")
    st.caption("Rotation preserves complete L2 norm.")

with st.expander("Scope, decoding, and multi-layer budget"):
    scope_values=[x.value for x in InterventionScope]
    default_scope=scope_values.index(InterventionScope.GENERATION_PATH.value)
    scope=InterventionScope(st.selectbox("Token scope",scope_values,index=default_scope))
    budget=st.radio("Multi-layer strength",["Distribute total budget","Apply full setting at every layer"],
                    horizontal=True)
    a,b,c=st.columns(3)
    max_tokens=a.slider("Generated tokens",1,128,32)
    sample=b.toggle("Sample decoding",False)
    seed=c.number_input("Seed",value=42)

input_valid=bool(prompt.strip() and (config["custom"] or question_value.strip()))
run_disabled=not input_valid or not selected_layers or len(selected_layers)>3
if st.button("Run unchanged + addition + axis scale + ablation + rotation",type="primary",
             disabled=run_disabled,use_container_width=True):
    if not auth_token(fallback):
        st.error("No Hugging Face token resolved.")
        st.stop()
    try:
        tokenizer,model,_=cached_model(auth_token(fallback),quantized)
        if ensure_rotation_planes(bundle,payload,selected_layers):
            save_pickle("direction_artifact",st.session_state["direction_artifact_key"],bundle)
            st.session_state["direction_bundle"]=bundle
        count=len(selected_layers)
        factor=1.0 if budget.startswith("Apply") or count==1 else 1.0/count
        operations={"Unchanged":{},"Addition":{},"Axis scaling":{},
                    "Ablation":{},"Rotation":{}}
        for layer in selected_layers:
            artifact=bundle["layers"][layer]
            direction=artifact["direction"]
            b2=artifact["rotation_b2"]
            operations["Unchanged"][layer]=lambda hidden:hidden
            use_relative=metadata.get("pair_format")!="caa_ab_v1"
            operations["Addition"][layer]=lambda hidden,d=direction:actadd(
                hidden,d,addition*factor,relative=use_relative,
                typical_norm=hidden.float().norm(dim=-1).median())
            local_projection_scale=1.0+(projection_scale-1.0)*factor
            operations["Axis scaling"][layer]=lambda hidden,d=direction,s=local_projection_scale:scale_directional_projection(
                hidden,d,s)
            operations["Ablation"][layer]=lambda hidden,d=direction:directional_ablate(
                hidden,d,ablation*factor)
            operations["Rotation"][layer]=lambda hidden,d=direction,q=b2:angular_rotate(
                hidden,d,q,math.radians(angle_degrees)*factor,adaptive=True)
        results={}
        progress=st.progress(0,text="Running unchanged output…")
        for index,(name,transforms) in enumerate(operations.items()):
            output,diagnostics,seconds=generate_multi(
                model,tokenizer,prompt,transforms,scope,max_tokens,sample,int(seed))
            results[name]={"output":output,"diagnostics":diagnostics,"seconds":seconds}
            progress.progress((index+1)/len(operations),text=f"Completed {name}")
        reference=None
        if not config["custom"]:
            reference_prompt=f'Question: {question_value.strip()}\nAnswer briefly:'
            reference_output,_,reference_seconds=generate_multi(
                model,tokenizer,reference_prompt,{},scope,max_tokens,sample,int(seed))
            reference={"output":reference_output,"seconds":reference_seconds,
                       "prompt":reference_prompt}
        progress.empty()
        st.session_state["comparison_results"]=results
        st.session_state["parametric_reference"]=reference
        st.session_state["comparison_row"]=comparison_row_current
        st.session_state["comparison_prompt"]=prompt
        st.session_state["comparison_layers"]=selected_layers
        st.session_state["comparison_settings"]={
            "addition":addition,"projection_scale":projection_scale,
            "ablation":ablation,"angle_degrees":angle_degrees,
            "budget":budget,"factor":factor,"scope":scope.value}
    except Exception as exc:
        st.error(f"Comparison failed: {exc}")

results=st.session_state.get("comparison_results")
comparison_layers=st.session_state.get("comparison_layers",[])
if results:
    st.markdown('<div class="workflow-kicker">4 · Results</div>',unsafe_allow_html=True)
    comparison_row=st.session_state.get("comparison_row")
    reference=st.session_state.get("parametric_reference")
    if reference and comparison_row:
        reference_class=classify_candidate_answer(reference["output"],comparison_row)
        st.markdown("**No-context knowledge check** · diagnostic only, not steering")
        text_frame(st,reference["output"],reference=True)
        st.caption(f'Actual question sent: {comparison_row["question"]} · '
                   f'answer source: {reference_class} · {reference["seconds"]:.1f}s')
    plot_layers=st.multiselect("Layers in cosine plots",comparison_layers,
                               default=comparison_layers,key="cosine_plot_layers")
    result_columns=st.columns(5)
    for column,(name,result) in zip(result_columns,results.items()):
        column.markdown(f"**{name}**")
        text_frame(column,result["output"])
        if comparison_row:
            candidate_class=classify_candidate_answer(result["output"],comparison_row)
            column.caption(f"Answer source: {candidate_class}")
        column.caption(f'{result["seconds"]:.1f}s · {len(comparison_layers)} layer(s)')
        plot_rows=[]
        for layer in plot_layers:
            info=result["diagnostics"][layer]
            layer_artifact=bundle["layers"][layer]
            plot_rows.append({"layer":layer,"before":info.before[-1],"after":info.after[-1],
                              "direction":layer_artifact["direction"],
                              "rotation_b2":layer_artifact["rotation_b2"]})
        if plot_rows:
            figure,cosine_rows=steering_plane_layers_figure(
                plot_rows,name,positive_label,negative_label)
            column.plotly_chart(figure,use_container_width=True,
                                config={"displayModeBar":False})
            column.markdown("".join(
                f'<span style="font-size:.72rem">L{row["layer"]}: '
                f'{row["before"]:+.3f} → {row["after"]:+.3f}</span><br>'
                for row in cosine_rows
            ),unsafe_allow_html=True)
    diagnostic_rows=[]
    for name,result in results.items():
        for layer in comparison_layers:
            diagnostic_rows.append(layer_diagnostic(
                name,layer,result["diagnostics"][layer],bundle["layers"][layer]))
    with st.expander("Layer diagnostics",expanded=False):
        st.dataframe(pd.DataFrame(diagnostic_rows),hide_index=True,use_container_width=True)

    with st.expander("Detection trajectory and detailed diagnostics"):
        monitor_layer=st.selectbox("Detection layer",comparison_layers,key="monitor_layer")
        if st.button("Read prompt token trajectory"):
            if not auth_token(fallback):
                st.error("No Hugging Face token resolved.")
            else:
                tokenizer,model,_=cached_model(auth_token(fallback),quantized)
                layer_artifact=bundle["layers"][monitor_layer]
                st.session_state["trajectory"]=token_projection_trajectory(
                    model,tokenizer,st.session_state["comparison_prompt"],monitor_layer,
                    layer_artifact["direction"],layer_artifact["threshold"])
        trajectory=st.session_state.get("trajectory")
        if trajectory:
            frame=pd.DataFrame(trajectory)
            st.line_chart(frame.set_index("position")["score"])
            st.dataframe(frame,hide_index=True,use_container_width=True)
        detail_operation=st.selectbox("Detailed operation",list(results))
        detail_layer=st.selectbox("Detailed layer",comparison_layers)
        detail=results[detail_operation]["diagnostics"][detail_layer]
        diagnostics_cards(detail.before[-1],detail.after[-1],detail.applications)

with st.expander("Saved direction artifact and scientific guardrails"):
    st.json({**metadata,"available_layers":len(bundle["layers"]),
             "direction_tensors":"stored in private pickle",
             "rotation_planes":"derived and stored per selected layer"})
    artifact_path=Path(".cache/latent_steering/direction_artifact")/(
        st.session_state["direction_artifact_key"]+".pkl")
    st.caption(f"Artifact: {artifact_path}")
    st.warning("Detection demonstrates decodability. Causal output changes, neutral controls, and untouched final-test performance are required before claiming a mechanism. Norm preservation alone does not guarantee fluency, semantic preservation, or safety.")
    downloadable={**metadata,"available_layers":list(bundle["layers"]),
                  "direction_hashes":{str(layer):tensor_hash(data["direction"])
                                      for layer,data in bundle["layers"].items()}}
    st.download_button("Download labeled artifact manifest",json.dumps(downloadable,indent=2),
                       file_name="direction-artifact-manifest.json",mime="application/json")
