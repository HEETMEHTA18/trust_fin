import json, math
import pandas as pd
import numpy as np

BASE = "artifacts/phase3/predictions"
EXPS = {"E1":"Base Qwen3-1.7B (zero-shot)",
        "E2":"Base Qwen3-1.7B (few-shot)",
        "E5":"Fine-tuned E5 (joint QLoRA)",
        "E6":"Base Phi-4-mini (zero-shot)",
        "E7":"Base Phi-4-mini (few-shot)",
        "E8":"Fine-tuned Phi-4-mini (joint QLoRA)"}

def ece(conf, correct, bins=10):
    conf = np.asarray(conf, float); correct = np.asarray(correct, float)
    m = np.isfinite(conf)
    conf, correct = conf[m], correct[m]
    if len(conf)==0: return None, None
    edges = np.linspace(0,1,bins+1)
    e=0.0; n=len(conf)
    for i in range(bins):
        lo,hi=edges[i],edges[i+1]
        sel=(conf>=lo)&(conf<hi if i<bins-1 else conf<=hi)
        if sel.sum()==0: continue
        e += sel.sum()/n*abs(correct[sel].mean()-conf[sel].mean())
    brier = float(np.mean((conf-correct)**2))
    return float(e), brier

def selective(conf, correct, target=0.80):
    conf=np.asarray(conf,float); correct=np.asarray(correct,float)
    m=np.isfinite(conf); conf,correct=conf[m],correct[m]
    order=np.argsort(-conf)
    k=max(1,int(round(target*len(conf))))
    acc=correct[order[:k]].mean()
    return float(1-acc), float(k/len(conf)), int(k)

def aurc(conf, correct):
    conf=np.asarray(conf,float); correct=np.asarray(correct,float)
    m=np.isfinite(conf); conf,correct=conf[m],correct[m]
    order=np.argsort(-conf); c=correct[order]
    risks=1-np.cumsum(c)/np.arange(1,len(c)+1)
    return float(np.trapezoid(risks, np.arange(1,len(c)+1)/len(c)))

rows=[]
for exp,name in EXPS.items():
    df=pd.read_csv(f"{BASE}/{exp}.csv")
    for task in ["FinQA","FiQA"]:
        d=df[df["dataset"]==task]
        if task=="FinQA":
            rec={"experiment":exp,"name":name,"task":task,"n":len(d),
                 "parse_success":float(d["parse_success"].mean()),
                 "answer_accuracy":float(d["answer_correct"].fillna(False).mean()),
                 "program_accuracy":float(d["program_correct"].fillna(False).mean()),
                 "execution_accuracy":float(d["execution_correct"].fillna(False).mean()),
                 "written_exec_agreement":float((d["answer_correct"].fillna(False)==d["execution_correct"].fillna(False)).mean())}
            # calibration of raw confidence against execution correctness
            e,b=ece(d["confidence"].values, d["execution_correct"].fillna(False).values)
            rec.update(ece_exec=e,brier_exec=b)
            sr,cov,k=selective(d["confidence"].values, d["execution_correct"].fillna(False).values)
            rec.update(sel_risk_80=sr,sel_cov_80=cov,sel_n_80=k,aurc=aurc(d["confidence"].values, d["execution_correct"].fillna(False).values))
        else:
            rec={"experiment":exp,"name":name,"task":task,"n":len(d),
                 "parse_success":float(d["parse_success"].mean()),
                 "mae":float(d["absolute_error"].mean()),
                 "mse":float((d["absolute_error"]**2).mean()),
                 "r2":float(1-((d["pred_score"]-d["gold_score"])**2).sum()/((d["gold_score"]-d["gold_score"].mean())**2).sum())}
        rows.append(rec)

out=pd.DataFrame(rows)
out.to_csv("deliverables/trust_report/phase3_base_vs_finetuned_metrics.csv", index=False)
pd.set_option("display.width",200); pd.set_option("display.max_columns",50)
print(out.to_string(index=False))
