import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("deliverables/trust_report/trust_dims.json"))
m = pd.read_csv("deliverables/trust_report/phase3_base_vs_finetuned_metrics.csv")
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
plt.rcParams.update({'font.size': 11})

# (a) FinQA success rates
lab = ["parse", "written acc", "program acc", "execution acc"]
series = {
 "Base zero-shot": [0.01359,0.00453,0.0,0.0],
 "Base few-shot":  [0.0,0.0,0.0,0.0],
 "E5 fine-tuned":  [1.0,0.37599,0.61155,0.67497],
}
x = np.arange(len(lab)); w=0.26
for i,(k,v) in enumerate(series.items()):
    ax[0,0].bar(x+(i-1)*w, v, w, label=k)
ax[0,0].set_xticks(x); ax[0,0].set_xticklabels(lab)
ax[0,0].set_ylim(0,1.08); ax[0,0].set_ylabel("rate")
ax[0,0].set_title("(a) FinQA task success on validation (n=883)")
ax[0,0].legend(fontsize=9); ax[0,0].grid(axis='y', alpha=.25)

# (b) calibration & selective risk
lab2=["ECE (exec)","Brier (exec)","Risk @ 80% coverage"]
base=[d["E1"]["ece_exec"],d["E1"]["brier_exec"],d["E1"]["risk@80"]]
ft=[d["E5"]["ece_exec"],d["E5"]["brier_exec"],d["E5"]["risk@80"]]
x=np.arange(len(lab2))
ax[0,1].bar(x-0.19,base,0.38,label="Base zero-shot")
ax[0,1].bar(x+0.19,ft,0.38,label="E5 fine-tuned")
for i,(b,f) in enumerate(zip(base,ft)):
    ax[0,1].text(i-0.19,b+.015,f"{b:.3f}",ha='center',fontsize=8)
    ax[0,1].text(i+0.19,f+.015,f"{f:.3f}",ha='center',fontsize=8)
ax[0,1].set_xticks(x); ax[0,1].set_xticklabels(lab2)
ax[0,1].set_ylim(0,1.1); ax[0,1].set_ylabel("lower is better")
ax[0,1].set_title("(b) Calibration and selective risk")
ax[0,1].legend(fontsize=9); ax[0,1].grid(axis='y', alpha=.25)

# (c) FiQA
f1=m[(m.experiment=="E1")&(m.task=="FiQA")].iloc[0]
f5=m[(m.experiment=="E5")&(m.task=="FiQA")].iloc[0]
ax[1,0].bar(["MAE\n(lower better)","R²\n(higher better)"],[f1.mae,f1.r2],0.35,label="Base zero-shot",color="#c44")
ax[1,0].bar(["MAE\n(lower better)","R²\n(higher better)"],[f5.mae,f5.r2],0.35,label="E5 fine-tuned",color="#2a7",alpha=.85)
ax[1,0].axhline(0,color='k',lw=.8)
for i,(a,b) in enumerate(zip([f1.mae,f1.r2],[f5.mae,f5.r2])):
    ax[1,0].text(i-0.17,a+(.03 if a>=0 else -.09),f"{a:.3f}",ha='center',fontsize=8)
    ax[1,0].text(i+0.17,b+(.03 if b>=0 else -.09),f"{b:.3f}",ha='center',fontsize=8)
ax[1,0].set_title("(c) FiQA sentiment regression (n=117)")
ax[1,0].legend(fontsize=9); ax[1,0].grid(axis='y', alpha=.25)

# (d) risk-coverage
for exp,color,label in [("E1","#c44","Base zero-shot"),("E5","#2a7","E5 fine-tuned")]:
    df=pd.read_csv(f"artifacts/phase3/predictions/{exp}.csv")
    df=df[df.dataset=="FinQA"].copy()
    y=df.execution_correct.fillna(False).astype(float).values
    c=df.confidence.values
    o=np.argsort(-np.nan_to_num(c,nan=0))
    covs=np.linspace(.05,1,40)
    risks=[1-y[o[:max(1,int(round(q*len(y))))]].mean() for q in covs]
    ax[1,1].plot(covs,risks,marker='.',label=label,color=color)
ax[1,1].axhline(0.325,ls='--',color='gray',lw=1,label="full-coverage error")
ax[1,1].set_xlabel("coverage"); ax[1,1].set_ylabel("selective error")
ax[1,1].set_title("(d) Risk-coverage (confidence ranking)")
ax[1,1].set_ylim(0,1.05); ax[1,1].legend(fontsize=9); ax[1,1].grid(alpha=.25)

plt.tight_layout()
plt.savefig("deliverables/trust_report/base_vs_finetuned.png",dpi=150,bbox_inches='tight')
print("saved deliverables/trust_report/base_vs_finetuned.png")
