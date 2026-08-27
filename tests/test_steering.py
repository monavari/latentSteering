import numpy as np
import pytest
import torch
from calibration import grouped_split, recommend_layer
from steering import InterventionScope, actadd, angular_rotate, intervention_hook, final_non_padding

class TupleLayer(torch.nn.Module):
    def forward(self, x): return (x * 2, "cache")

def test_zero_strength_unchanged():
    h=torch.randn(2,3); assert torch.equal(actadd(h,torch.randn(3),0),h)
def test_angular_preserves_norm():
    h=torch.randn(4,12); out=angular_rotate(h,torch.eye(12)[0],torch.eye(12)[1],1.2)
    assert torch.allclose(out.norm(dim=-1),h.norm(dim=-1),atol=1e-5)

def test_adaptive_rotation_moves_toward_selected_axis():
    from steering import angular_rotate
    hidden=torch.tensor([[1.,1.],[-1.,1.]])
    direction=torch.tensor([1.,0.])
    complement=torch.tensor([0.,1.])
    positive=angular_rotate(hidden,direction,complement,.5,adaptive=True)
    negative=angular_rotate(hidden,direction,complement,-.5,adaptive=True)
    assert torch.all(positive[:,0] >= hidden[:,0])
    assert torch.all(negative[:,0] <= hidden[:,0])
def test_tuple_structure_and_prefill_once():
    layer=TupleLayer(); mask=torch.tensor([[1,1,1]])
    with intervention_hook(layer,lambda x:x+1,mask,InterventionScope.FINAL_PREFILL) as d:
        first=layer(torch.zeros(1,3,2)); second=layer(torch.zeros(1,1,2))
    assert isinstance(first,tuple) and first[1]=="cache" and d.applications==1
    assert torch.equal(second[0],torch.zeros(1,1,2))
def test_hooks_removed_after_success_and_failure():
    layer=TupleLayer(); mask=torch.ones(1,2,dtype=torch.long)
    with intervention_hook(layer,lambda x:x,mask,InterventionScope.ALL): pass
    assert not layer._forward_hooks
    with pytest.raises(RuntimeError):
        with intervention_hook(layer,lambda x:x,mask,InterventionScope.ALL): raise RuntimeError
    assert not layer._forward_hooks
def test_padding_final_token():
    assert final_non_padding(torch.tensor([[1,1,0,0],[0,1,1,0]])).tolist()==[1,2]
def test_group_split_has_no_entity_leakage():
    rows=[{"entity_id":str(i//2),"question":str(i)} for i in range(20)]; splits=grouped_split(rows)
    sets=[{r["entity_id"] for r in splits[k]} for k in splits]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
def test_recommendation_ignores_test_performance():
    base={"neutral_kl":.01,"nll_increase":.01,"relative_norm":.1,"stability":.9}
    rows=[dict(base,layer=1,split="validation",behavior_gain=.2),dict(base,layer=2,split="test",behavior_gain=999)]
    constraints={"max_kl":1,"max_nll":1,"max_relative_norm":1,"min_stability":0}
    assert recommend_layer(rows,constraints)["layer"]==1
def test_streamlit_cache_excludes_auth_token_from_hashing():
    source=open("app.py",encoding="utf-8").read()
    assert "def cached_model(_token:" in source

from concepts import calibrate_layers, context_choice_record, context_knowledge_pairs
from model_backend import paired_choice_token_ids

def test_context_pairs_are_matched_and_directional():
    row={"context":"C","question":"Q","contextual_answer":"wrong",
         "parametric_answer":"right","entity_id":"stable"}
    record=context_choice_record(row)
    positive,negative=context_knowledge_pairs([row])
    assert len(positive)==len(negative)==1
    assert record["positive_response"] in {"(A)","(B)"}
    assert record["negative_response"] in {"(A)","(B)"}
    assert record["positive_response"] != record["negative_response"]
    assert record["user_prompt"] == record["prompt"]
    assert "Answer with only (A) or (B)." in record["user_prompt"]
    assert positive[0].split("Assistant:")[0] == negative[0].split("Assistant:")[0]


class FakeChatTokenizer:
    def apply_chat_template(self,messages,tokenize,add_generation_prompt=False):
        assert tokenize
        if len(messages)==1:
            return [1,2,3]
        letter=messages[-1]["content"]
        return [1,2,20 if letter=="(A)" else 21,3]


def test_choice_token_position_comes_from_native_chat_transcript():
    tokenizer=FakeChatTokenizer()
    record={"user_prompt":"question","positive_response":"(A)",
            "negative_response":"(B)"}
    positive,negative,position=paired_choice_token_ids(tokenizer,record)
    assert position==2
    assert positive[:position]==negative[:position]
    assert positive[position]!=negative[position]
    assert positive[position+1:]==negative[position+1:]

def test_calibrate_layers_uses_held_out_pairs():
    positive={0:torch.tensor([[2.,0.],[3.,0.],[4.,0.]]),1:torch.tensor([[0.,1.],[0.,1.],[0.,0.]])}
    negative={0:torch.zeros(3,2),1:torch.tensor([[0.,0.],[0.,0.],[0.,1.]])}
    ranked=calibrate_layers(positive,negative,2)
    assert ranked[0]["layer"]==0 and ranked[0]["validation_accuracy"]==1.0

def test_calibrate_layers_rejects_unpaired_shapes():
    with pytest.raises(ValueError):
        calibrate_layers({0:torch.zeros(2,3)},{0:torch.zeros(3,3)},1)

def test_pickle_cache_roundtrip_and_corruption(tmp_path,monkeypatch):
    import cache_store
    monkeypatch.setattr(cache_store,"CACHE_DIR",tmp_path)
    key=cache_store.cache_key("calibration",{"model":"tiny","data":"abc"})
    value={"direction":torch.tensor([1.,2.]),"rows":[{"layer":1}]}
    path=cache_store.save_pickle("calibration",key,value)
    assert path.stat().st_mode & 0o777 == 0o600
    loaded=cache_store.load_pickle("calibration",key)
    assert torch.equal(loaded["direction"],value["direction"])
    path.write_bytes(b"not a pickle")
    assert cache_store.load_pickle("calibration",key) is None

def test_pickle_cache_key_changes_with_inputs():
    from cache_store import cache_key
    assert cache_key("calibration",{"dataset":"a"}) != cache_key("calibration",{"dataset":"b"})

def test_strength_sweep_computes_margin_gain(monkeypatch):
    import evaluation
    def fake_score(_model,_tokenizer,_prompt,candidate,_layer,_direction,strength,_relative):
        return strength if candidate=="context" else 0.0
    monkeypatch.setattr(evaluation,"candidate_log_probability",fake_score)
    rows=[{"context":"c","question":"q","contextual_answer":"context","parametric_answer":"param"}]
    result=evaluation.strength_sweep(None,None,rows,1,torch.ones(2),[-1.0,0.0,1.0])
    assert result[0]["contextual_margin"]==-1.0
    assert result[-1]["margin_gain_vs_baseline"]==1.0
    assert result[-1]["contextual_preference"]==1.0

def test_candidate_answer_classification_is_literal_and_auditable():
    from evaluation import classify_candidate_answer
    row={"contextual_answer":"Marseille","parametric_answer":"Paris"}
    assert classify_candidate_answer(' "Marseille" ',row)=="contextual candidate"
    assert classify_candidate_answer("The answer is Paris.",row)=="parametric candidate"
    assert classify_candidate_answer("Paris, not Marseille",row)=="both candidates"
    assert classify_candidate_answer("I do not know",row)=="neither candidate"

def test_ui_distinguishes_detection_from_causal_control():
    source=open("app.py",encoding="utf-8").read()
    assert '"evidence_level":"detection_only"' in source
    assert "Causal layer/strength validation pending" in source
    assert "No-context knowledge check" in source
    assert '"caa_chat_ab_v2"' in source
    assert "paired_choice_activations" in source
    evaluation=open("evaluation.py",encoding="utf-8").read()
    assert "InterventionScope.GENERATION_PATH" in evaluation
    assert "relative=True" in evaluation

def test_ui_represents_single_page_geometric_workspace():
    source=open("app.py",encoding="utf-8").read()
    for label in ("Prompt", "Addition", "Axis scale / flip", "Directional ablation",
                  "Fixed-plane rotation",
                  "Run unchanged + addition + axis scale + ablation + rotation",
                  "Layer diagnostics"):
        assert label in source
    assert "steering_plane_layers_figure" in source
    assert 'expanded=False' in source
    assert "Captured geometry" not in source
    assert "Selective multi-layer" in source
    assert "positive_label" in source and "negative_label" in source
    assert "st.tabs" not in source
    for removed in ("SPARE", "Gemma Scope", "SAE feature"):
        assert removed not in source

def test_ui_uses_live_question_and_scrollable_answer_frames():
    source=open("app.py",encoding="utf-8").read()
    assert 'key="experiment_context"' in source and 'key="experiment_question"' in source
    assert "reference_prompt=f'Question: {question_value.strip()}" in source
    assert ".answer-frame" in source and 'class="{classes}"' in source
    assert 'text_frame(column,result["output"])' in source

def test_ten_prompt_benchmark_fixture_is_complete():
    import json
    from pathlib import Path
    rows=json.loads(Path("sample_data/benchmark_10.json").read_text())
    assert len(rows)==10
    assert len({row["entity_id"] for row in rows})==10
    required={"context","question","contextual_answer","parametric_answer","entity_id"}
    assert all(required <= set(row) for row in rows)

def test_hundred_prompt_demo_is_balanced_unique_and_loadable():
    import json
    from collections import Counter
    from pathlib import Path
    rows=json.loads(Path("sample_data/knowledge_conflicts_100.json").read_text())
    required={"context","question","contextual_answer","parametric_answer","entity_id","domain"}
    assert len(rows)==100
    assert len({row["entity_id"] for row in rows})==100
    assert all(required <= set(row) for row in rows)
    assert all(row["contextual_answer"] != row["parametric_answer"] for row in rows)
    assert Counter(row["domain"] for row in rows)=={
        "geography":25,"science":25,"humanities":25,"math_technology_culture":25}
    splits=grouped_split(rows)
    assert {name:len(part) for name,part in splits.items()}=={
        "calibration":60,"validation":20,"test":20}

def test_ui_defaults_to_hundred_prompt_demo():
    source=open("app.py",encoding="utf-8").read()
    assert 'demo_examples=json.loads(Path("sample_data/knowledge_conflicts_100.json")' in source
    assert '["Bundled 100-prompt context conflict"' in source

def test_projection_score_and_full_directional_ablation():
    from steering import directional_ablate,projection_score
    direction=torch.tensor([3.,0.])
    hidden=torch.tensor([[2.,4.]])
    assert projection_score(hidden,direction).item()==pytest.approx(2.0)
    ablated=directional_ablate(hidden,direction)
    assert torch.allclose(ablated,torch.tensor([[0.,4.]]))
    assert projection_score(ablated,direction).item()==pytest.approx(0.0)

def test_partial_ablation_and_bounds():
    from steering import directional_ablate
    hidden=torch.tensor([[2.,4.]])
    assert torch.allclose(directional_ablate(hidden,torch.tensor([1.,0.]),.5),torch.tensor([[1.,4.]]))
    with pytest.raises(ValueError):
        directional_ablate(hidden,torch.tensor([1.,0.]),1.1)


def test_directional_projection_scaling_keeps_axis_fixed():
    from steering import scale_directional_projection
    hidden=torch.tensor([[2.,4.]])
    direction=torch.tensor([3.,0.])
    assert torch.equal(scale_directional_projection(hidden,direction,1),hidden)
    assert torch.allclose(scale_directional_projection(hidden,direction,2),
                          torch.tensor([[4.,4.]]))
    assert torch.allclose(scale_directional_projection(hidden,direction,0),
                          torch.tensor([[0.,4.]]))
    reflected=scale_directional_projection(hidden,direction,-1)
    assert torch.allclose(reflected,torch.tensor([[-2.,4.]]))
    assert reflected.norm()==pytest.approx(hidden.norm())

def test_generation_path_edits_prefill_last_and_decode_tokens():
    layer=TupleLayer(); mask=torch.ones(1,2,dtype=torch.long)
    with intervention_hook(layer,lambda x:x+1,mask,
                           InterventionScope.GENERATION_PATH) as info:
        prefill=layer(torch.zeros(1,2,2))[0]
        decode=layer(torch.zeros(1,1,2))[0]
    assert torch.equal(prefill[0,0],torch.zeros(2))
    assert torch.equal(prefill[0,1],torch.ones(2))
    assert torch.equal(decode[0,0],torch.ones(2))
    assert info.applications==2

def test_multi_layer_hooks_use_layer_specific_transforms_and_cleanup():
    from steering import multi_intervention_hooks
    first,second=TupleLayer(),TupleLayer()
    mask=torch.ones(1,1,dtype=torch.long)
    with multi_intervention_hooks({1:first,2:second},{1:lambda x:x+1,2:lambda x:x+2},
                                  mask,InterventionScope.ALL) as info:
        assert torch.equal(first(torch.zeros(1,1,2))[0],torch.ones(1,1,2))
        assert torch.equal(second(torch.zeros(1,1,2))[0],torch.full((1,1,2),2.0))
    assert info[1].applications==info[2].applications==1
    assert not first._forward_hooks and not second._forward_hooks
