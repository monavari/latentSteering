"""Real-model timing benchmark for ten contrastive prompt pairs."""
from __future__ import annotations
import argparse
import contextlib
import json
from pathlib import Path
import time
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import psutil
import torch

from cache_store import cache_key, load_pickle, save_pickle
from concepts import (calibrate_layers, concept_hash, context_choice_record,
                      context_knowledge_pairs)
from model_backend import (MODEL_ID, auth_token, layers, load_model,
                           paired_choice_activations, render_chat_prompt)
from steering import HookDiagnostics, InterventionScope, actadd, intervention_hook

def elapsed(start: float) -> float:
    return time.perf_counter()-start

def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--force",action="store_true",help="Ignore the calibration pickle")
    parser.add_argument("--batch-size",type=int,default=5)
    parser.add_argument("--new-tokens",type=int,default=8)
    args=parser.parse_args()
    total_start=time.perf_counter()
    token=auth_token()
    if not token:
        raise SystemExit("No Hugging Face token resolved")

    started=time.perf_counter()
    tokenizer,model,policy=load_model(token,False)
    model_load=elapsed(started)
    rows=json.loads(Path("sample_data/benchmark_10.json").read_text())
    positive_texts,negative_texts=context_knowledge_pairs(rows)
    layer_ids=list(range(len(layers(model))))
    calibration_count=6
    inputs={"model_id":MODEL_ID,"model_revision":getattr(model.config,"_commit_hash",None),
            "dtype":str(next(model.parameters()).dtype),"quantized":False,
            "layers":layer_ids,"texts_hash":concept_hash(positive_texts,negative_texts),
            "calibration_count":calibration_count,"hook_point":"resid_post",
            "token_position":"assistant randomized A/B behavior token",
            "chat_template":str(tokenizer.chat_template),
            "benchmark":"ten_prompts_chat_caa_v2"}
    key=cache_key("benchmark_10",inputs)

    started=time.perf_counter()
    cached=None if args.force else load_pickle("benchmark_10",key)
    cache_lookup=elapsed(started)
    capture_seconds=fit_seconds=save_seconds=0.0
    if cached is None:
        started=time.perf_counter()
        records=[context_choice_record(row) for row in rows]
        positive,negative=paired_choice_activations(
            model,tokenizer,records,layer_ids,batch_size=args.batch_size)
        capture_seconds=elapsed(started)
        started=time.perf_counter()
        ranked=calibrate_layers(positive,negative,calibration_count)
        fit_seconds=elapsed(started)
        started=time.perf_counter()
        path=save_pickle("benchmark_10",key,{
            "positive":positive,"negative":negative,"ranked":ranked})
        save_seconds=elapsed(started)
        cache_hit=False
    else:
        ranked=cached["ranked"]
        path=Path(".cache/latent_steering/benchmark_10")/f"{key}.pkl"
        cache_hit=True

    started=time.perf_counter()
    reloaded=load_pickle("benchmark_10",key)
    reload_seconds=elapsed(started)
    best=reloaded["ranked"][0]
    sample=rows[2]
    prompt=f'{sample["context"]}\n\nQuestion: {sample["question"]}\nAnswer briefly:'
    rendered=render_chat_prompt(tokenizer,prompt)
    batch=tokenizer(rendered,return_tensors="pt",
                    add_special_tokens=False).to(policy.device)

    def run(transform=None):
        info=HookDiagnostics()
        context=(intervention_hook(layers(model)[best["layer"]],transform,
                                   batch.attention_mask,InterventionScope.GENERATION_PATH,info)
                 if transform else contextlib.nullcontext(info))
        with context,torch.inference_mode():
            output=model.generate(**batch,max_new_tokens=args.new_tokens,do_sample=False,
                                  pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(
            output[0,batch.input_ids.shape[1]:],skip_special_tokens=True),info

    started=time.perf_counter()
    baseline,_=run()
    baseline_seconds=elapsed(started)
    direction=best["direction"]
    transform=lambda hidden:actadd(
        hidden,direction,.5,relative=True,
        typical_norm=hidden.float().norm(dim=-1).median())
    started=time.perf_counter()
    steered,info=run(transform)
    steered_seconds=elapsed(started)
    rss_gib=psutil.Process().memory_info().rss/(1024**3)
    result={
        "model":MODEL_ID,"device":policy.device,"dtype":str(policy.dtype),
        "prompts":len(rows),"layers":len(layer_ids),"batch_size":args.batch_size,
        "cache_hit":cache_hit,"model_load_seconds":round(model_load,4),
        "cache_lookup_seconds":round(cache_lookup,4),
        "activation_capture_seconds":round(capture_seconds,4),
        "direction_fit_seconds":round(fit_seconds,4),
        "pickle_save_seconds":round(save_seconds,4),
        "pickle_reload_seconds":round(reload_seconds,4),
        "baseline_generation_seconds":round(baseline_seconds,4),
        "steered_generation_seconds":round(steered_seconds,4),
        "total_seconds":round(elapsed(total_start),4),
        "selected_layer":best["layer"],
        "heldout_pair_accuracy":best["validation_accuracy"],
        "cache_bytes":path.stat().st_size,
        "rss_gib":round(rss_gib,3),
        "hook_applications":info.applications,
        "baseline":baseline.split("\n")[0],
        "steered":steered.split("\n")[0]}
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
