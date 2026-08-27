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

def steering_plane_figure(before: torch.Tensor,after: torch.Tensor,b1: torch.Tensor,b2: torch.Tensor,
                          operation: str,positive_label: str,negative_label: str):
    """Editable Plotly view of the real captured activation in its fixed steering plane."""
    import math
    import plotly.graph_objects as go
    h0=before.float().reshape(-1,before.shape[-1]).mean(0)
    h1=after.float().reshape(-1,after.shape[-1]).mean(0)
    q1=torch.nn.functional.normalize(b1.float(),dim=-1)
    q2=torch.nn.functional.normalize(
        b2.float()-(b2.float()@q1)*q1,dim=-1)
    x0,y0=float(h0@q1),float(h0@q2)
    x1,y1=float(h1@q1),float(h1@q2)
    radius=(x0*x0+y0*y0)**.5
    theta0,theta1=math.atan2(y0,x0),math.atan2(y1,x1)
    circle_x=[radius*math.cos(i*2*math.pi/120) for i in range(121)]
    circle_y=[radius*math.sin(i*2*math.pi/120) for i in range(121)]
    figure=go.Figure()
    figure.add_trace(go.Scatter(x=circle_x,y=circle_y,mode="lines",name="Original planar norm",
                                line={"color":"#9ca3af","dash":"dot"}))
    figure.add_trace(go.Scatter(x=[0,x0],y=[0,y0],mode="lines+markers",name="Before",
                                line={"color":"#6d28d9","width":4}))
    figure.add_trace(go.Scatter(x=[0,x1],y=[0,y1],mode="lines+markers",name="After",
                                line={"color":"#0f766e","width":4}))
    figure.add_trace(go.Scatter(x=[x0,x1],y=[y0,y1],mode="lines",name=operation,
                                line={"color":"#2563eb","width":3,"dash":"dash"}))
    limit=max(radius,(x1*x1+y1*y1)**.5,1.0)*1.2
    figure.add_annotation(x=limit*.92,y=0,text=f"+ {positive_label}",showarrow=False)
    figure.add_annotation(x=-limit*.92,y=0,text=f"− {negative_label}",showarrow=False)
    figure.update_layout(title=f"{operation}: captured activation projected into the fixed plane",
                         xaxis_title="behavior axis b1",yaxis_title="complement axis b2",
                         xaxis={"scaleanchor":"y","scaleratio":1,"range":[-limit,limit]},
                         yaxis={"range":[-limit,limit]},height=470,
                         margin={"l":30,"r":30,"t":55,"b":35},
                         legend={"orientation":"h"})
    before_cos=float((h0@q1)/(h0.norm()+1e-12))
    after_cos=float((h1@q1)/(h1.norm()+1e-12))
    return figure,{"before_cosine":before_cos,"after_cosine":after_cos,
                   "before_plane_norm":radius,
                   "after_plane_norm":(x1*x1+y1*y1)**.5,
                   "angle_before_degrees":math.degrees(theta0),
                   "angle_after_degrees":math.degrees(theta1)}

def steering_plane_layers_figure(rows: list[dict], operation: str,
                                 positive_label: str, negative_label: str):
    """Plot before and after vectors for all selected layers in one plane view."""
    import plotly.graph_objects as go
    import plotly.colors as colors
    import math

    palette=colors.qualitative.Safe
    figure=go.Figure()
    geometry_rows=[]
    max_radius=0.0
    for index,row in enumerate(rows):
        before=row["before"].float().reshape(-1,row["before"].shape[-1]).mean(0)
        after=row["after"].float().reshape(-1,row["after"].shape[-1]).mean(0)
        q1=torch.nn.functional.normalize(row["direction"].float(),dim=-1)
        q2=torch.nn.functional.normalize(
            row["rotation_b2"].float()-(row["rotation_b2"].float()@q1)*q1,dim=-1)
        x0,y0=float(before@q1),float(before@q2)
        x1,y1=float(after@q1),float(after@q2)
        radius=max((x0*x0+y0*y0)**.5,1e-12)
        max_radius=max(max_radius,radius,(x1*x1+y1*y1)**.5)
        circle_x=[radius*math.cos(i*2*math.pi/120) for i in range(121)]
        circle_y=[radius*math.sin(i*2*math.pi/120) for i in range(121)]
        color=palette[index%len(palette)]
        figure.add_trace(go.Scatter(x=circle_x,y=circle_y,mode="lines",
                                    line={"color":color,"dash":"dot","width":1},
                                    name=f"Layer {row['layer']} norm",showlegend=False,
                                    hoverinfo="skip"))
        for label,x,y,dash in (("before",x0,y0,"dot"),("after",x1,y1,"solid")):
            figure.add_trace(go.Scatter(x=[0,x],y=[0,y],mode="lines+markers",
                                        name=f"L{row['layer']} {label}",
                                        line={"color":color,"dash":dash,"width":3},
                                        legendgroup=f"layer-{row['layer']}"))
        geometry_rows.append({
            "layer":row["layer"],
            "before":float((before@q1)/(before.norm()+1e-12)),
            "after":float((after@q1)/(after.norm()+1e-12)),
        })
    limit=max(max_radius,1e-12)*1.05
    annotation_style={"size":9}
    figure.add_annotation(x=limit*.78,y=0,text=f"+<br>{positive_label}",
                         showarrow=False,font=annotation_style,align="center")
    figure.add_annotation(x=-limit*.78,y=0,text=f"−<br>{negative_label}",
                         showarrow=False,font=annotation_style,align="center")
    figure.update_layout(title=f"{operation}: cosine by layer",
                         xaxis_title="behavior axis b1",yaxis_title="complement axis b2",
                         xaxis={"scaleanchor":"y","scaleratio":1,"range":[-limit,limit]},
                         yaxis={"range":[-limit,limit]},height=430,
                         margin={"l":25,"r":15,"t":55,"b":35},legend={"orientation":"h"})
    return figure,geometry_rows
