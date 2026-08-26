import numpy as np
import pytest
import torch
from calibration import cumulative_mi_features, grouped_split, recommend_layer
from steering import InterventionScope, actadd, angular_rotate, intervention_hook, jump_relu, final_non_padding

class TupleLayer(torch.nn.Module):
    def forward(self, x): return (x * 2, "cache")

def test_jump_relu_retains_full_preactivation():
    assert torch.equal(jump_relu(torch.tensor([.5,1.5,3.]),1.),torch.tensor([0.,1.5,3.]))
def test_zero_strength_unchanged():
    h=torch.randn(2,3); assert torch.equal(actadd(h,torch.randn(3),0),h)
def test_angular_preserves_norm():
    h=torch.randn(4,12); out=angular_rotate(h,torch.eye(12)[0],torch.eye(12)[1],1.2)
    assert torch.allclose(out.norm(dim=-1),h.norm(dim=-1),atol=1e-5)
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
def test_cumulative_mi_is_not_feature_percentage(monkeypatch):
    monkeypatch.setattr("calibration.mutual_info_classif",lambda *a,**k:np.array([9.,1.,0.,0.]))
    chosen,_=cumulative_mi_features(np.zeros((4,4)),np.array([0,1,0,1]),.8)
    assert chosen.tolist()==[0]
def test_recommendation_ignores_test_performance():
    base={"neutral_kl":.01,"nll_increase":.01,"relative_norm":.1,"stability":.9}
    rows=[dict(base,layer=1,split="validation",behavior_gain=.2),dict(base,layer=2,split="test",behavior_gain=999)]
    constraints={"max_kl":1,"max_nll":1,"max_relative_norm":1,"min_stability":0}
    assert recommend_layer(rows,constraints)["layer"]==1
def test_streamlit_cache_excludes_auth_token_from_hashing():
    source=open("app.py",encoding="utf-8").read()
    assert "def cached_model(_token:" in source
