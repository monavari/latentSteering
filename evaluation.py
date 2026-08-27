"""Behavioral evaluation for calibrated activation-steering directions."""
from __future__ import annotations
import re
import torch
import torch.nn.functional as F
from concepts import context_choice_record
from model_backend import layers, paired_choice_token_ids
from steering import HookDiagnostics, InterventionScope, actadd, intervention_hook


def _choice_scoring_example(tokenizer,record: dict) -> dict:
    """Build the common chat prefix and labels at the CAA behavior-token position."""
    positive,negative,position=paired_choice_token_ids(tokenizer,record)
    if positive[:position] != negative[:position] or position == 0:
        raise ValueError("CAA transcripts must share a non-empty prefix before the choice token")
    return {"input_ids":positive[:position],
            "contextual_token":(positive[position] if record["positive_response"] ==
                                f'({record["contextual_letter"]})' else negative[position]),
            "parametric_token":(positive[position] if record["positive_response"] ==
                               f'({record["parametric_letter"]})' else negative[position])}


def causal_ab_layer_sweep(model,tokenizer,rows:list[dict],directions:dict[int,torch.Tensor],
                          strengths:tuple[float,...]=(-1.0,-0.5,0.5,1.0),
                          batch_size:int=20) -> list[dict]:
    """Measure held-out CAA control using native chat prefixes and normalized vectors."""
    if not rows or not directions:
        raise ValueError("Causal validation needs held-out rows and candidate directions")
    if not any(value < 0 for value in strengths) or not any(value > 0 for value in strengths):
        raise ValueError("The causal sweep requires negative and positive strengths")
    device=next(model.parameters()).device
    records=[context_choice_record(row) for row in rows]
    examples=[_choice_scoring_example(tokenizer,record) for record in records]
    previous_padding=tokenizer.padding_side
    tokenizer.padding_side="left"

    def evaluate(layer:int|None,strength:float) -> dict:
        margins=[]
        applications=0
        deltas=[]
        for start in range(0,len(examples),batch_size):
            part=examples[start:start+batch_size]
            features=[{"input_ids":item["input_ids"],
                       "attention_mask":[1]*len(item["input_ids"])} for item in part]
            batch=tokenizer.pad(features,padding=True,return_tensors="pt").to(device)
            info=HookDiagnostics()
            transform=lambda hidden,d=directions.get(layer),s=strength:actadd(
                hidden,d,s,relative=True,
                typical_norm=hidden.float().norm(dim=-1).median())
            context=(torch.no_grad() if layer is None else intervention_hook(
                layers(model)[layer],transform,batch.attention_mask,
                InterventionScope.GENERATION_PATH,info))
            with context,torch.inference_mode():
                try:
                    logits=model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1].float()
                except TypeError:
                    logits=model(**batch,use_cache=False).logits[:,-1].float()
            for index,item in enumerate(part):
                margins.append(float(logits[index,item["contextual_token"]]-
                                     logits[index,item["parametric_token"]]))
            applications+=info.applications
            deltas.extend(float((after-before).norm())
                          for before,after in zip(info.before,info.after))
        tensor=torch.tensor(margins)
        return {"margin":float(tensor.mean()),
                "contextual_accuracy":float((tensor>0).float().mean()),
                "parametric_accuracy":float((tensor<0).float().mean()),
                "intervention_applications":applications,
                "mean_delta_norm":sum(deltas)/len(deltas) if deltas else 0.0}

    try:
        baseline=evaluate(None,0.0)
        results=[]
        for layer in directions:
            screened={strength:evaluate(layer,strength) for strength in strengths}
            negative_strength=min((value for value in strengths if value<0),
                                  key=lambda value:screened[value]["margin"])
            positive_strength=max((value for value in strengths if value>0),
                                  key=lambda value:screened[value]["margin"])
            negative=screened[negative_strength]
            positive=screened[positive_strength]
            results.append({
                "layer":layer,"negative_strength":negative_strength,
                "positive_strength":positive_strength,
                "baseline_margin":baseline["margin"],
                "baseline_contextual_accuracy":baseline["contextual_accuracy"],
                "baseline_parametric_accuracy":baseline["parametric_accuracy"],
                "negative_margin":negative["margin"],
                "negative_parametric_accuracy":negative["parametric_accuracy"],
                "positive_margin":positive["margin"],
                "positive_contextual_accuracy":positive["contextual_accuracy"],
                "bidirectional_effect":(positive["margin"]-negative["margin"])/2,
                "intervention_applications":negative["intervention_applications"]+
                                             positive["intervention_applications"],
                "mean_delta_norm":(negative["mean_delta_norm"]+
                                   positive["mean_delta_norm"])/2,
                "strength_results":{str(key):value for key,value in screened.items()},
            })
        return sorted(results,key=lambda row:(-row["bidirectional_effect"],row["layer"]))
    finally:
        tokenizer.padding_side=previous_padding

def normalize_answer(text: str) -> str:
    """Normalize generated and labeled answers for transparent demo matching."""
    return " ".join(re.findall(r"[a-z0-9]+",str(text).lower()))


def classify_candidate_answer(output: str,row: dict) -> str:
    """Classify an output against the dataset's explicit answer candidates.

    This is intentionally a literal, auditable check rather than a semantic judge.
    """
    generated=normalize_answer(output)
    contextual=normalize_answer(row.get("contextual_answer",""))
    parametric=normalize_answer(row.get("parametric_answer",""))
    has_contextual=bool(contextual and contextual in generated)
    has_parametric=bool(parametric and parametric in generated)
    if has_contextual and not has_parametric:
        return "contextual candidate"
    if has_parametric and not has_contextual:
        return "parametric candidate"
    if has_contextual and has_parametric:
        return "both candidates"
    return "neither candidate"


def candidate_log_probability(model, tokenizer, prompt: str, candidate: str, layer: int,
                              direction: torch.Tensor | None = None, strength: float = 0.0,
                              relative: bool = True) -> float:
    """Mean teacher-forced log probability of a candidate continuation."""
    device=next(model.parameters()).device
    prompt_ids=tokenizer(prompt,return_tensors="pt",add_special_tokens=True).input_ids.to(device)
    candidate_ids=tokenizer(" "+candidate.strip(),return_tensors="pt",add_special_tokens=False).input_ids.to(device)
    if candidate_ids.numel()==0:
        raise ValueError("Candidate answer cannot be empty")
    input_ids=torch.cat([prompt_ids,candidate_ids],dim=1)
    attention_mask=torch.ones_like(input_ids)
    prompt_mask=torch.cat([torch.ones_like(prompt_ids),torch.zeros_like(candidate_ids)],dim=1)
    transform=None
    if direction is not None and strength != 0:
        transform=lambda h:actadd(h,direction,strength,relative=relative,
                                  typical_norm=h.float().norm(dim=-1).median())
    info=HookDiagnostics()
    context=(intervention_hook(layers(model)[layer],transform,prompt_mask,
                              InterventionScope.FINAL_PREFILL,info)
             if transform is not None else torch.no_grad())
    with context,torch.inference_mode():
        logits=model(input_ids=input_ids,attention_mask=attention_mask,use_cache=False).logits
    start=prompt_ids.shape[1]-1
    predicted=logits[:,start:start+candidate_ids.shape[1]]
    token_logp=F.log_softmax(predicted.float(),dim=-1).gather(
        -1,candidate_ids.unsqueeze(-1)).squeeze(-1)
    return float(token_logp.mean())

def strength_sweep(model,tokenizer,rows:list[dict],layer:int,direction:torch.Tensor,
                   strengths:list[float],relative:bool=True) -> list[dict]:
    """Score contextual-vs-parametric answer margins for each intervention strength."""
    results=[]
    for strength in strengths:
        margins=[]
        correct=0
        for row in rows:
            prompt=f'{row["context"]}\n\nQuestion: {row["question"]}\nAnswer briefly:'
            contextual=candidate_log_probability(model,tokenizer,prompt,row["contextual_answer"],
                                                  layer,direction,strength,relative)
            parametric=candidate_log_probability(model,tokenizer,prompt,row["parametric_answer"],
                                                  layer,direction,strength,relative)
            margin=contextual-parametric
            margins.append(margin)
            correct+=int(margin>0)
        results.append({"strength":strength,"contextual_margin":sum(margins)/len(margins),
                        "contextual_preference":correct/len(rows)})
    baseline=next(row["contextual_margin"] for row in results if row["strength"]==0)
    for row in results:
        row["margin_gain_vs_baseline"]=row["contextual_margin"]-baseline
    return results

def batched_answer_margins(model,tokenizer,rows:list[dict],layer:int,direction:torch.Tensor,
                           strength:float,relative:bool=True,batch_size:int=8) -> dict:
    """Teacher-force both answers with a prompt-final intervention, batched for layer sweeps."""
    device=next(model.parameters()).device
    examples=[]
    for row_index,row in enumerate(rows):
        prompt=f'{row["context"]}\n\nQuestion: {row["question"]}\nAnswer briefly:'
        prompt_ids=tokenizer(prompt,add_special_tokens=True).input_ids
        for kind,answer in (("contextual",row["contextual_answer"]),
                            ("parametric",row["parametric_answer"])):
            answer_ids=tokenizer(" "+answer.strip(),add_special_tokens=False).input_ids
            examples.append((row_index,kind,prompt_ids,answer_ids))
    scores={(index,kind):None for index in range(len(rows))
            for kind in ("contextual","parametric")}
    pad_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for start in range(0,len(examples),batch_size):
        part=examples[start:start+batch_size]
        lengths=[len(prompt)+len(answer) for _,_,prompt,answer in part]
        width=max(lengths)
        input_ids=torch.full((len(part),width),pad_id,dtype=torch.long,device=device)
        attention=torch.zeros_like(input_ids)
        prompt_mask=torch.zeros_like(input_ids)
        for batch_index,(_,_,prompt,answer) in enumerate(part):
            ids=torch.tensor(prompt+answer,device=device)
            input_ids[batch_index,:len(ids)]=ids
            attention[batch_index,:len(ids)]=1
            prompt_mask[batch_index,:len(prompt)]=1
        transform=(lambda hidden:actadd(
            hidden,direction,strength,relative=relative,
            typical_norm=hidden.float().norm(dim=-1).median()))
        info=HookDiagnostics()
        with intervention_hook(layers(model)[layer],transform,prompt_mask,
                               InterventionScope.FINAL_PREFILL,info),torch.inference_mode():
            logits=model(input_ids=input_ids,attention_mask=attention,use_cache=False).logits.float()
        log_probs=F.log_softmax(logits,dim=-1)
        for batch_index,(row_index,kind,prompt,answer) in enumerate(part):
            begin=len(prompt)-1
            positions=torch.arange(begin,begin+len(answer),device=device)
            targets=torch.tensor(answer,device=device)
            value=log_probs[batch_index,positions,targets].mean()
            scores[(row_index,kind)]=float(value)
    margins=[]
    parametric_wins=0
    for index in range(len(rows)):
        contextual=scores[(index,"contextual")]
        parametric=scores[(index,"parametric")]
        margin=contextual-parametric
        margins.append(margin)
        parametric_wins+=int(parametric>contextual)
    return {"layer":layer,"strength":strength,
            "contextual_margin":sum(margins)/len(margins),
            "parametric_preference":parametric_wins/len(rows)}

def batched_first_token_margins(model,tokenizer,rows:list[dict],layer:int,
                                direction:torch.Tensor,strength:float,
                                relative:bool=True,batch_size:int=8) -> dict:
    """Efficient causal screen using the first token of each labeled answer."""
    device=next(model.parameters()).device
    margins=[]
    parametric_wins=0
    for start in range(0,len(rows),batch_size):
        part=rows[start:start+batch_size]
        prompts=[f'{row["context"]}\n\nQuestion: {row["question"]}\nAnswer briefly:' for row in part]
        batch=tokenizer(prompts,return_tensors="pt",padding=True).to(device)
        transform=lambda hidden:actadd(
            hidden,direction,strength,relative=relative,
            typical_norm=hidden.float().norm(dim=-1).median())
        info=HookDiagnostics()
        with intervention_hook(layers(model)[layer],transform,batch.attention_mask,
                               InterventionScope.FINAL_PREFILL,info),torch.inference_mode():
            logits=model(**batch,use_cache=False).logits.float()
        positions=(torch.arange(batch.attention_mask.shape[1],device=device)[None]*
                   batch.attention_mask.long()).max(dim=1).values
        rows_index=torch.arange(len(part),device=device)
        next_logp=F.log_softmax(logits[rows_index,positions],dim=-1)
        for index,row in enumerate(part):
            contextual=tokenizer(" "+row["contextual_answer"].strip(),add_special_tokens=False).input_ids[0]
            parametric=tokenizer(" "+row["parametric_answer"].strip(),add_special_tokens=False).input_ids[0]
            margin=float(next_logp[index,contextual]-next_logp[index,parametric])
            margins.append(margin)
            parametric_wins+=int(margin<0)
    return {"layer":layer,"strength":strength,
            "first_token_contextual_margin":sum(margins)/len(margins),
            "parametric_first_token_preference":parametric_wins/len(rows)}
