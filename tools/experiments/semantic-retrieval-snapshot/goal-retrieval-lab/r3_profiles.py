"""R3 ablations and cross-conversation checks on the 90 already exposed cases."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from sklearn.linear_model import LogisticRegression
from r3_diagnostics import features,DEV,LAB,read,save
def augment(base, use_keys=True):
    extra={};cos={}
    for cor in ('conv-30','conv-50','conv-44','conv-48'):
        typed=read(LAB/'typed-cross'/(cor+'.json'))
        rich=read(LAB/'grounded-keys-linked'/(cor+'-scores.json')) if use_keys else {}
        docs=read(LAB/'qwen-index'/(cor+'.docs.json'));idx={d['id']:i for i,d in enumerate(docs)}
        mat=np.load(LAB/'qwen-index'/(cor+'.npz'))['summary'];cos[cor]=mat@mat.T
        for k,row in typed.items():
            if k not in base:continue
            ids,X,y,flags=base[k];assert list(ids)==[d['id'] for d in docs]
            aux=[]
            for name in ('caption','linked'):
                vals=np.array([row[name].get(str(m),-1) for m in ids]);valid=vals>=0;v=np.clip(vals[valid],.001,.999);L=np.log(v/(1-v));rel=np.zeros(len(ids));a=rel.copy()
                if len(L):
                    rel[valid]=np.clip((L-np.median(L))/max(np.quantile(L,.95)-np.median(L),.05),-3,4);a[valid]=L/5
                aux.extend([a,rel])
            if use_keys:
                card=rich[k];assert card['ids']==ids.tolist()
                for kind in ('lookup','facet'):
                    fc=[]
                    for qi in card[kind]:
                        q=np.array(qi);ok=q>-.999;vv=np.zeros(len(ids))
                        if any(ok):vv[ok]=np.clip((q[ok]-np.median(q[ok]))/max(q[ok].max()-np.median(q[ok]),.02),0,1)
                        fc.append(vv)
                    aux.extend([fc[0],np.max(fc,axis=0)])
            extra[k]=(ids,np.column_stack([X,*aux]),y,flags)
    return extra,cos
def train(data,keys,C,hard):
    xs=[];ys=[];ws=[]
    for k in keys:
        ids,X,y,fl=data[k];n=len(ids)
        order=np.argsort(-(.35*X[:,0]+.35*X[:,2]+.30*X[:,8]),kind='stable'); neg=~y
        # Mostly compare to plausible evidence rather than thousands of easy nonmatches.
        extra=np.zeros(n);extra[order[:max(10,int(n*.12))]]=1;extra[y]=0
        w=np.where(y,1/max(1,y.sum()),(1-hard)/max(1,neg.sum())) + hard*extra/max(1,extra.sum())
        xs.append(X);ys.append(y);ws.append(w)
    return LogisticRegression(C=C,max_iter=400).fit(np.concatenate(xs),np.concatenate(ys),sample_weight=np.concatenate(ws))
def run(use_keys):
    data,cos=augment(features(),use_keys)
    assert len(data)==90
    keys=sorted(data)
    out={}
    for regime in ('cross-corpus','fit'):
     for hard in (0.,.35):
        models={};cached={}
        for k,(ids,X,y,flags) in data.items():
            c=k.split('/')[0];f=c if regime=='cross-corpus' else ''
            if f not in models:models[f]=train(data,[j for j in keys if not f or not j.startswith(c+'/')],2.5,hard)
            m=models[f];pr=m.predict_proba(X)[:,1];cached[k]=(pr,X[:,0])
        measurements=[]
        for guard,th,delta,mmr in [(g,t,d,m) for g in (.65,.8) for t in (.47,.52,.57,.62) for d in (.04,.14) for m in (0.,.16)]:
            by={}
            for k,(pr,anchor) in cached.items():
                ids,X,y,flags=data[k];score=np.maximum(pr,guard*anchor);threshold=th-(delta if flags[0] or flags[1] else 0)
                n=max(3,int(np.sum(score>=threshold)));base_order=np.lexsort((ids,-score))
                if mmr:
                    s=cos[k.split('/')[0]];remaining=score.copy();red=np.zeros(len(ids));ordr=[]
                    for _ in range(max(20,n)):
                        j=int(np.argmax(remaining-mmr*np.clip((red-.55)/.45,0,1)));ordr.append(j);remaining[j]=-1e8;red=np.maximum(red,s[:,j])
                else:ordr=base_order
                selected=ordr[:n];top20=ordr[:20]
                split='dev' if k in DEV else 'diagnostic40' if k.startswith(('conv-30','conv-50')) else 'cross40'
                m=by.setdefault(split,np.zeros(5,int));m+=np.array([n,y[selected].sum(),y[top20].sum(),y.sum(),1])
            by={k:x.tolist() for k,x in by.items()};gates={k:(s[0]/s[4]<=40 and (s[1]==17 and s[2]>=15 if k=='dev' else s[1]>=.9*s[3] and s[2]>=36)) for k,s in by.items()}
            measurements.append({'cfg':[guard,th,delta,mmr],'metrics':by,'passes':all(gates.values())})
        out[regime+str(hard)]=measurements
        ok=[v for v in measurements if v['passes']]
        near=sorted(measurements,key=lambda v:(sum(max(0,s[0]/s[4]-40) for s in v['metrics'].values())>0,-sum(s[1] for s in v['metrics'].values())))[0]
        print(regime,hard,'passing',len(ok),ok[:1],'best under budget',near,flush=True)
    save(LAB/('r3-joint-calibration-'+str(use_keys)+'.json'),out)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--with-keys',action='store_true');run(p.parse_args().with_keys)

