"""Run the full native-chat CAA calibration and held-out causal screen."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch

from cache_store import cache_key, load_pickle, save_pickle
from calibration import grouped_split
from concepts import (calibrate_layers, concept_hash, context_choice_record,
                      context_knowledge_pairs)
from evaluation import causal_ab_layer_sweep
from model_backend import (MODEL_ID, auth_token, layers, load_model,
                           paired_choice_activations)


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",default="sample_data/knowledge_conflicts_100.json")
    parser.add_argument("--force",action="store_true")
    parser.add_argument("--batch-size",type=int,default=4)
    parser.add_argument("--causal-batch-size",type=int,default=20)
    parser.add_argument("--candidate-layers",type=int,default=8)
    parser.add_argument("--skip-causal",action="store_true")
    parser.add_argument("--final-test",action="store_true",
                        help="Evaluate the once-reserved test split with selected settings")
    args=parser.parse_args()
    token=auth_token()
    if not token:
        raise SystemExit("No Hugging Face token resolved")

    started=time.perf_counter()
    tokenizer,model,policy=load_model(token,False)
    rows=json.loads(Path(args.dataset).read_text())
    splits=grouped_split(rows)
    direction_rows=splits["calibration"]+splits["validation"]
    positive_texts,negative_texts=context_knowledge_pairs(direction_rows)
    layer_ids=list(range(len(layers(model))))
    inputs={"model_id":MODEL_ID,
            "model_revision":getattr(model.config,"_commit_hash",None),
            "quantized":False,"dtype":str(next(model.parameters()).dtype),
            "layers":layer_ids,
            "texts_hash":concept_hash(positive_texts,negative_texts),
            "calibration_count":len(splits["calibration"]),
            "hook_point":"resid_post",
            "token_position":"assistant randomized A/B behavior token",
            "pair_format":"caa_chat_ab_v2",
            "chat_template":str(tokenizer.chat_template)}
    calibration_key=cache_key("calibration",inputs)
    calibration=None if args.force else load_pickle("calibration",calibration_key)
    capture_seconds=0.0
    if calibration is None:
        capture_started=time.perf_counter()
        records=[context_choice_record(row) for row in direction_rows]
        positive,negative=paired_choice_activations(
            model,tokenizer,records,layer_ids,batch_size=args.batch_size)
        ranked=calibrate_layers(
            positive,negative,len(splits["calibration"]))
        calibration={"positive":positive,"negative":negative,"ranked":ranked}
        save_pickle("calibration",calibration_key,calibration)
        capture_seconds=time.perf_counter()-capture_started

    ranked=calibration["ranked"]
    result={"model":MODEL_ID,"device":policy.device,
            "calibration_cache_key":calibration_key,
            "cache_hit":capture_seconds==0.0,
            "capture_seconds":round(capture_seconds,3),
            "fit_pairs":len(splits["calibration"]),
            "validation_pairs":len(splits["validation"]),
            "test_pairs_reserved":len(splits["test"]),
            "readout_layer":ranked[0]["layer"],
            "readout_pair_accuracy":ranked[0]["validation_accuracy"]}
    if not args.skip_causal:
        candidate_layers=[row["layer"] for row in ranked[:args.candidate_layers]]
        directions={layer:next(row["direction"] for row in ranked
                               if row["layer"]==layer)
                    for layer in candidate_layers}
        causal_inputs={"calibration_key":calibration_key,
                       "layers":candidate_layers,
                       "strengths":[-1.0,-0.5,0.5,1.0],
                       "validation_hash":concept_hash(
                           *context_knowledge_pairs(splits["validation"])),
                       "method":"native_chat_choice_token_v2"}
        causal_key=cache_key("caa_protocol_validation",causal_inputs)
        sweep=None if args.force else load_pickle("caa_protocol_validation",causal_key)
        causal_seconds=0.0
        if sweep is None:
            causal_started=time.perf_counter()
            sweep=causal_ab_layer_sweep(
                model,tokenizer,splits["validation"],directions,
                strengths=(-1.0,-0.5,0.5,1.0),batch_size=args.causal_batch_size)
            causal_seconds=time.perf_counter()-causal_started
            save_pickle("caa_protocol_validation",causal_key,sweep)
        best=sweep[0]
        result.update({
            "causal_cache_key":causal_key,
            "causal_seconds":round(causal_seconds,3),
            "causal_layer":best["layer"],
            "negative_strength":best["negative_strength"],
            "positive_strength":best["positive_strength"],
            "baseline_parametric_accuracy":best["baseline_parametric_accuracy"],
            "negative_parametric_accuracy":best["negative_parametric_accuracy"],
            "positive_contextual_accuracy":best["positive_contextual_accuracy"],
            "bidirectional_effect":best["bidirectional_effect"],
            "hook_applications":best["intervention_applications"],
            "mean_delta_norm":best["mean_delta_norm"]})
        if args.final_test:
            test_inputs={"calibration_key":calibration_key,
                         "layer":best["layer"],
                         "strengths":[best["negative_strength"],best["positive_strength"]],
                         "test_hash":concept_hash(
                             *context_knowledge_pairs(splits["test"])),
                         "method":"native_chat_choice_token_v2"}
            test_key=cache_key("caa_protocol_test",test_inputs)
            test_sweep=load_pickle("caa_protocol_test",test_key)
            if test_sweep is None:
                test_sweep=causal_ab_layer_sweep(
                    model,tokenizer,splits["test"],
                    {best["layer"]:directions[best["layer"]]},
                    strengths=(best["negative_strength"],best["positive_strength"]),
                    batch_size=args.causal_batch_size)
                save_pickle("caa_protocol_test",test_key,test_sweep)
            final=test_sweep[0]
            result.update({
                "final_test_cache_key":test_key,
                "final_test_layer":final["layer"],
                "final_baseline_parametric_accuracy":final["baseline_parametric_accuracy"],
                "final_negative_parametric_accuracy":final["negative_parametric_accuracy"],
                "final_positive_contextual_accuracy":final["positive_contextual_accuracy"],
                "final_bidirectional_effect":final["bidirectional_effect"]})
    result["total_seconds"]=round(time.perf_counter()-started,3)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
