import streamlit as st
import torch
def mechanism_pipeline(method: str, layer: int):
    labels=["Prompt tokens",f"Residual · layer {layer}",method,"Edited activation","Remaining layers","Token probabilities"]
    st.markdown(" → ".join(f"`{x}`" for x in labels))
def diagnostics_cards(before: torch.Tensor, after: torch.Tensor, applications: int):
    b,a=before.float().flatten(),after.float().flatten(); d=a-b
    cosine=torch.nn.functional.cosine_similarity(b[None],a[None]).item(); cols=st.columns(6)
    vals=[("Cosine",cosine),("Original L2",b.norm().item()),("Edited L2",a.norm().item()),("Relative Δnorm",((a.norm()-b.norm())/(b.norm()+1e-12)).item()),("Intervention ratio",(d.norm()/(b.norm()+1e-12)).item()),("Applications",applications)]
    for c,(name,val) in zip(cols,vals): c.metric(name,f"{val:.4g}")
