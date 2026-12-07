import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

s=json.load(open("deliverables/trust_report/live_summary.json"))
f=s["finetuned"]; b=s["base"]
fig,ax=plt.subplots(1,3,figsize=(15,4.4))
plt.rcParams.update({'font.size':10})

# A executable / verified
labels=["executable\nprogram","verified-correct\nanswer"]
base=[0,0]; ft=[f["numeric_executable_rate"], f["numeric_value_accuracy_incl_fractions"]]
x=[0,1]
ax[0].bar([i-0.18 for i in x],base,0.36,label="Base Qwen3-1.7B")
ax[0].bar([i+0.18 for i in x],ft,0.36,label="TrustFin E5")
for i,v in enumerate(base): ax[0].text(i-0.18,v+.02,f"{v:.0%}",ha='center',fontsize=9)
for i,v in enumerate(ft): ax[0].text(i+0.18,v+.02,f"{v:.0%}",ha='center',fontsize=9)
ax[0].set_xticks(x); ax[0].set_xticklabels(labels); ax[0].set_ylim(0,1.1)
ax[0].set_title("(a) Live test: 12 numeric questions"); ax[0].legend(fontsize=8)
ax[0].grid(axis='y',alpha=.25)

# B FT disposition
vals=[f["numeric_accepted"], 12-f["numeric_accepted"]-f["numeric_accepted_wrong"], f["numeric_accepted_wrong"]]
lab=["accepted\n(correct)","abstained","wrong answer\nreleased"]
colors=["#2a7","#f0ad4e","#c44"]
ax[1].bar(lab,vals,color=colors)
for i,v in enumerate(vals): ax[1].text(i,v+.1,str(v),ha='center')
ax[1].set_ylim(0,8); ax[1].set_title("(b) E5 + guardrail disposition")
ax[1].grid(axis='y',alpha=.25)

# C policy reasons for FT
reasons={}
for line in open("deliverables/trust_report/high_level_results.jsonl"):
    r=json.loads(line)
    if r["model"]=="finetuned" and r["guardrail_decision"]=="abstain":
        k=r.get("guardrail_policy") or "abstain"
        reasons[k]=reasons.get(k,0)+1
ks=sorted(reasons,key=reasons.get)
ax[2].barh(ks,[reasons[k] for k in ks],color="#4a7")
for i,k in enumerate(ks): ax[2].text(reasons[k]+.05,i,str(reasons[k]),va='center')
ax[2].set_title("(c) Why the guardrail abstained (FT)")
ax[2].set_xlabel("cases"); ax[2].grid(axis='x',alpha=.25)

plt.tight_layout()
plt.savefig("deliverables/trust_report/live_test.png",dpi=150,bbox_inches='tight')
print("saved deliverables/trust_report/live_test.png")
