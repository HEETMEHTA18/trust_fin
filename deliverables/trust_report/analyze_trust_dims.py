import json, math
import pandas as pd, numpy as np

def num(x):
    try: return float(str(x).replace(',','').replace('$','').replace('%',''))
    except: return None

def ece(conf, y, bins=10):
    conf=np.asarray(conf,float); y=np.asarray(y,float); m=np.isfinite(conf); conf,y=conf[m],y[m]
    e=0; n=len(conf); edges=np.linspace(0,1,bins+1)
    for i in range(bins):
        s=(conf>=edges[i])&(conf<(edges[i+1] if i<bins-1 else edges[i+1]+1e-9))
        if s.sum(): e+=s.sum()/n*abs(y[s].mean()-conf[s].mean())
    return e

def risk_at(conf,y,cov):
    conf=np.asarray(conf,float); y=np.asarray(y,float); m=np.isfinite(conf); conf,y=conf[m],y[m]
    o=np.argsort(-conf); k=max(1,int(round(cov*len(conf))))
    return float(1-y[o[:k]].mean()), int(k), len(conf)

out={}
for exp in ["E1","E5"]:
    d=pd.read_csv(f"artifacts/phase3/predictions/{exp}.csv")
    f=d[d.dataset=="FinQA"].copy()
    f["exec"]=f.execution_correct.fillna(False).astype(bool)
    f["ans"]=f.answer_correct.fillna(False).astype(bool)
    f["prog"]=f.program_correct.fillna(False).astype(bool)
    # written vs executed numeric agreement
    wa=f.pred_answer.map(num); ea=f.executed_answer.map(num)
    agree=((wa.notna())&(ea.notna())&(np.isclose(wa,ea,rtol=1e-3,atol=1e-4))).mean()
    conf=f.confidence.values
    out[exp]={
      "n":len(f),
      "parse_success":float(f.parse_success.mean()),
      "execution_accuracy":float(f.exec.mean()),
      "written_accuracy":float(f.ans.mean()),
      "written_equals_executed_rate":float(agree),
      "program_right_answer_wrong_rate":float((f.prog & ~f.ans).mean()),
      "program_right_answer_wrong_share_of_program_right":float((f.prog & ~f.ans).sum()/max(1,f.prog.sum())),
      "execution_right_written_wrong_rate":float((f.exec & ~f.ans).mean()),
      "mean_conf_correct":float(f.loc[f.exec,"confidence"].mean()),
      "mean_conf_incorrect":float(f.loc[~f.exec,"confidence"].mean()),
      "ece_exec":float(ece(conf,f.exec.values)),
      "brier_exec":float(np.mean((np.nan_to_num(conf,nan=0)-f.exec.values)**2)),
      "risk@50":risk_at(conf,f.exec.values,0.5)[0],
      "risk@70":risk_at(conf,f.exec.values,0.7)[0],
      "risk@80":risk_at(conf,f.exec.values,0.8)[0],
      "risk@90":risk_at(conf,f.exec.values,0.9)[0],
    }
json.dump(out,open("deliverables/trust_report/trust_dims.json","w"),indent=2)
print(json.dumps(out,indent=2))
