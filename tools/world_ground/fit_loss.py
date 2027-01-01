"""Formulas for the loss and the spreads from the lines: fit_loss.py -> model.json, with a test on places not used."""
import numpy as np, json
from math import erf
np.set_printoptions(linewidth=200,precision=2,suppress=True)
R=''; lg=np.log10; C=299792458.0
Phi=lambda x:0.5*(1+np.vectorize(erf)(np.asarray(x,float)/2**.5))
VIEW={'Mars-plains':(907,.74,.42,1.61,.80),'Mars-hills':(215,.60,.27,2.14,.47),'Moon-pole':(260,.56,.24,4.83,.48)}
def load(kind):
    a,b,e=('moonlines','moonsol','moonecho') if kind=='Moon-pole' else ('lines','sol','echo')
    L,S,E=np.load(R+a+'.npz'),np.load(R+b+'.npz'),np.load(R+e+'.npz')
    i=S['line']; rel=10**L['relief'][:,0]; st=float(S['step']); r=20.0+np.arange(S['seen'].shape[-1])*st; k=np.unique(np.geomspace(3,len(r)-1,40).astype(int))
    row={int(q):n for n,q in enumerate(i)}; sel=[(row[int(q)],n,int(q)) for n,q in enumerate(E['line']) if int(q) in row and (kind=='Moon-pole' or (rel[int(q)]<6)==(kind=='Mars-plains'))]
    s=np.array([q[0] for q in sel]); n=np.array([q[1] for q in sel]); pl=L['place'][[q[2] for q in sel]]
    return dict(loss=S['loss'][s][...,k].astype(float),seen=S['seen'][s][...,k].astype(float),d=r[k],f=S['f'],hb=S['masts'],hu=S['rx'],place=pl,sums=E['sums'][n,0].astype(float),de=E['dist'],all=S['loss'][s],allseen=S['seen'][s],step=st)
def fill(D):
    """Echo relative to free space (dB) at the distances, and the loss of wave and echoes together."""
    e=10*lg(np.maximum(D['sums'][...,0],1e-14)); e=np.where(np.isfinite(D['sums'][...,0]),e,np.nan)
    D['echo']=np.array([np.interp(lg(D['d']),lg(D['de'])[np.isfinite(q)],q[np.isfinite(q)]) if np.isfinite(q).sum()>1 else np.full(len(D['d']),np.nan) for q in e])
    g=np.array([0 if f<=2.4e9 else 8*lg(f/2.4e9) for f in D['f']])
    w=D['loss']; x=(D['echo'][:,None,:]+g[None,:,None])[:,None,:,None,:]; D['tot']=-10*lg(10**(-w/10)+10**(x/10)); return D
def view(kind,d,hb,hu):
    D0,a,b,p,t=VIEW[kind]; A=D0*(max(hb,hu)/10)**a*(min(hb,hu)/1.5)**b; return (1+(d/A)**p)**(-t/p)
def rows(D,m):
    out=[]
    for a,hb in enumerate(D['hb']):
        for b,f in enumerate(D['f']):
            for c,hu in enumerate(D['hu']):
                for j in range(0,len(D['d'])-1,2):
                    x=D['tot'][m,a,b,c][:,j:j+2].ravel(); s=D['seen'][m,a,c][:,j:j+2].ravel(); d=(D['d'][j]*D['d'][j+1])**.5; ok=np.isfinite(x)
                    for st in (1,0):
                        v=x[ok&(s==st)]
                        if len(v)>=40: q=np.percentile(v,[10,50,90]); out.append((st,d,hb,hu,f/1e9,*q,len(v)))
    return np.array(out)
def lsq(A,y,w): return np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]
def basis(T):
    d,hb,hu,f=T[:,1],T[:,2],T[:,3],T[:,4]; return np.c_[np.ones(len(d)),lg(d/1000),lg(f),lg(hb/10),lg(hu/1.5),lg(d/1000)*lg(f),lg(d/1000)**2]
def fit(T):
    w=np.sqrt(T[:,-1]); V,H=T[:,0]==1,T[:,0]==0; P={}
    x=(T[:,1]*0.299792458/T[:,4]/(T[:,2]*T[:,3]))[V]; y=T[V,6]; best=None
    for x0 in np.geomspace(1,60,28):
        for q in np.linspace(.6,2.2,17):
            z=10*lg(1+(x/x0)**q); c=np.average(y-z,weights=T[V,-1]); e=np.average((y-z-c)**2,weights=T[V,-1])
            if best is None or e<best[0]: best=(e,x0,q,c)
    P['view']=[round(float(v),3) for v in best[1:]]; P['view_rms']=round(best[0]**.5,2)
    sv=(T[V,7]-T[V,5])/2.563; P['view_sigma']=[round(float(v),3) for v in lsq(np.c_[np.ones(V.sum()),lg(T[V,1]/1000),lg(T[V,4])],sv,w[V])]
    B=basis(T[H]); P['hidden']=[round(float(v),3) for v in lsq(B,T[H,6],w[H])]; P['hidden_rms']=round(float(np.average((B@P['hidden']-T[H,6])**2,weights=T[H,-1]))**.5,2)
    P['hidden_sigma']=[round(float(v),3) for v in lsq(B[:,:5],(T[H,6]-T[H,5])/1.2816,w[H])]; return P
def model(P,d,hb,hu,f):
    x=d*0.299792458/f/(hb*hu); x0,q,c=P['view']; mv=c+10*lg(1+(x/x0)**q); s=P['view_sigma']; sv=np.clip(s[0]+s[1]*lg(d/1000)+s[2]*lg(f),1,12)
    b=np.array([np.ones_like(d),lg(d/1000),lg(f)*np.ones_like(d),lg(hb/10)*np.ones_like(d),lg(hu/1.5)*np.ones_like(d),lg(d/1000)*lg(f),lg(d/1000)**2])
    mh=np.maximum(np.array(P['hidden'])@b,mv); sh=np.clip(np.array(P['hidden_sigma'])@b[:5],3,30); return mv,sv,mh,sh
T5=np.array([10.,20,30,40,50]); KEYS=('view','view_sigma','hidden','hidden_sigma')
def refine(P,kind,D,m):
    """Levenberg-Marquardt on the shares of places in view, and hidden, that lose less than 10 to 50 dB: what a network needs."""
    combos=[(a,b,c) for a in range(len(D['hb'])) for b in range(len(D['f'])) for c in range(len(D['hu']))]; real=[]
    for a,b,c in combos:
        x=D['tot'][m,a,b,c]; s=D['seen'][m,a,c]; n=np.isfinite(x).sum(0); real.append([[((x<q)&(s==v)).sum(0)/n for q in T5] for v in (1,0)])
    real=np.array(real); cut=np.cumsum([0]+[len(P[k]) for k in KEYS]); th=np.concatenate([P[k] for k in KEYS]); free=np.r_[1,3:len(th)]          # the corner and the level in view stay
    def un(th): q={k:th[i:j].copy() for k,i,j in zip(KEYS,cut[:-1],cut[1:])}; return q
    def res(th):
        q=un(th); out=[]
        for (a,b,c),r in zip(combos,real):
            mv,sv,mh,sh=model(q,D['d'],D['hb'][a],D['hu'][c],D['f'][b]/1e9); p=view(kind,D['d'],D['hb'][a],D['hu'][c]); z=lambda m_,s_:Phi((T5[:,None]-m_)/s_)
            out.append([p*z(mv,sv)-r[0],(1-p)*z(mh,sh)-r[1]])
        return np.array(out).ravel()
    e=res(th); mu=1e-2
    for _ in range(25):
        J=np.array([(res(th+1e-3*np.eye(len(th))[i])-e)/1e-3 for i in free]).T; A=J.T@J; g=J.T@e; ok=False
        for _ in range(6):
            n=th.copy(); n[free]-=np.linalg.solve(A+mu*np.diag(np.diag(A)),g); f=res(n)
            if f@f<e@e: ok=(e@e-f@f)>1e-5*(e@e); th,e,mu=n,f,mu/4; break
            mu*=5
        if not ok: break
    return {**P,**{k:[round(float(v),3) for v in q] for k,q in un(th).items()}}
def test(kind,P,D,m,show=False):
    E=[]
    for a,hb in enumerate(D['hb']):
        for b,f in enumerate(D['f']):
            for c,hu in enumerate(D['hu']):
                x=D['tot'][m,a,b,c]; ok=np.isfinite(x); mv,sv,mh,sh=model(P,D['d'],hb,hu,f/1e9); p=view(kind,D['d'],hb,hu)
                for t in (10,20,30,40,50):
                    real=np.array([np.mean(x[ok[:,j],j]<t) for j in range(x.shape[1])]); mod=p*Phi((t-mv)/sv)+(1-p)*Phi((t-mh)/sh); E.append(mod-real)
                    if show and hb==10 and hu==1.5 and abs(f-2.4e9)<1 and t in (20,40): print('   share below',t,'dB at',D['d'][8::6],'ground',real[8::6],'formula',mod[8::6])
    E=np.array(E); return [round(float(v),3) for v in (np.sqrt((E**2).mean()),E.mean(),np.percentile(abs(E),95))]
def spreads(D):
    out={}; a=int(np.argmin(abs(D['hb']-10))); c=1; J=[int(np.argmin(abs(D['d']-v))) for v in D['de']]
    for st in ('LOS','NLOS'):
        rowsf=[]
        for b,f in enumerate(D['f']):
            S=D['sums']; g=1 if f<=2.4e9 else (f/2.4e9)**.8; pd=10**(-D['loss'][:,a,b,c][:,J]/10); pe=S[...,0]*g; s=D['seen'][:,a,c][:,J]==(st=='LOS'); far=(D['de']>=150)&(D['de']<=3500)
            T=pd+pe; ds=np.sqrt(np.maximum(S[...,2]*g/T-(S[...,1]*g/T)**2,0)); r1=np.hypot(pd+S[...,3]*g,S[...,4]*g)/T; r2=np.hypot(pd+S[...,5]*g,S[...,6]*g)/T; z1=(pd+S[...,7]*g)/T; z2=(pd+S[...,8]*g)/T
            A=lambda r:np.degrees(np.sqrt(-2*np.log(np.clip(r,1e-9,1-1e-12)))); m=s&far&np.isfinite(ds)&(ds>0)&np.isfinite(pd)
            q=dict(DS=lg(ds[m]),ASD=lg(A(r1)[m]),ASA=lg(A(r2)[m]),ZSD=lg(A(z1)[m]),ZSA=lg(A(z2)[m]),K=10*lg(pd[m]/pe[m])); rowsf.append((f/1e9,{k:(float(np.median(v)),float((np.percentile(v,84)-np.percentile(v,16))/2)) for k,v in q.items()}))
            if abs(f-2.4e9)<1:
                mv,_,mh,_=model(D['P'],D['de'],10.,1.5,2.4); X=np.array([-(D['tot'][:,a,b,c][:,J]-(mv if st=='LOS' else mh))[m],*[q[k] for k in ('K','DS','ASD','ASA','ZSD','ZSA')]]); rk=np.argsort(np.argsort(X,1),1); out[st+'_corr']=np.corrcoef(rk).round(1).tolist()
        F=lg([q[0] for q in rowsf]); out[st]={k:[*(round(float(v),3) for v in np.polyfit(F,[q[1][k][0] for q in rowsf],1)[::-1]),round(float(np.mean([q[1][k][1] for q in rowsf])),3)] for k in rowsf[0][1]}
    return out
def sfcorr(D,P):
    a,b,c=int(np.argmin(abs(D['hb']-10))),3,1; x=D['all'][:,a,b,c].astype(float); s=D['allseen'][:,a,c]; d=20.0+np.arange(x.shape[1])*D['step']; mv,_,mh,_=model(P,d,10.,1.5,2.4); o={}
    for st in (1,0):
        e=np.where((s==st)&np.isfinite(x),np.clip(x,-10,90)-(mv if st else mh),np.nan); e=e-np.nanmean(e); v=np.nanmean(e*e); o['view' if st else 'hidden']=[round(float(np.nanmean(e[:,n:]*e[:,:-n])/v),2) for n in [max(1,round(v/D['step'])) for v in (40,80,200,400)]]
    return o
if __name__=='__main__':
    import sys
    out={}
    for kind in (sys.argv[1].split(',') if len(sys.argv)>1 else VIEW):
        D=fill(load(kind)); u=np.unique(D['place']); half=np.isin(D['place'],u[::2]); P1=refine(fit(rows(D,half)),kind,D,half); P=refine(fit(rows(D,np.ones(len(half),bool))),kind,D,np.ones(len(half),bool))
        print(kind,len(half),'lines',len(u),'places'); print('  ',P); print('   error of shares (rms, mean, 95 %): all',test(kind,P,D,np.ones(len(half),bool),True),' other half, fitted on the first',test(kind,P1,D,~half),' sampling: half against half',[round(float(np.sqrt(np.nanmean([(np.nanmean(D['tot'][half][:,a,b,1]<t,0)-np.nanmean(D['tot'][~half][:,a,b,1]<t,0))**2 for a in range(4) for b in range(5) for t in (10,20,30,40,50)]))),3)])
        D['P']=P; P['spread']=spreads(D); P['sf_corr']=sfcorr(D,P); L=np.arange(30,1500,5.); P['corr_dist']={n:float(L[np.argmin([sum((np.exp(-x/l)-c)**2 for x,c in zip((40,80,200,400),P['sf_corr'][k])) for l in L])]) for n,k in (('LOS','view'),('NLOS','hidden'))}; P['view_corr_dist']={'Mars-plains':1200.,'Mars-hills':1400.,'Moon-pole':2400.}[kind]; print('   ',P['corr_dist']); print('  ',P['spread']); print('   shadowing along the line at 40, 80, 200, 400 m',P['sf_corr']); P['view_chance']=VIEW[kind]; out[kind]=P
        q=[int(v) for v in range(4,len(D['d']),3)]; a=int(np.argmin(abs(D['hb']-10))); sh={}
        for b in (1,3): x=D['tot'][:,a,b,1][:,q]; sh[f"{D['f'][b]/1e9:g}"]={f'{t:g}':[round(float(v),3) for v in (x<t).sum(0)/np.isfinite(x).sum(0)] for t in T5}
        out[kind]=dict(model={k:P[k] for k in ('view_chance','view','view_sigma','hidden','hidden_sigma','spread','corr_dist','view_corr_dist')},check=dict(lines=len(half),places=len(u),error_all=test(kind,P,D,np.ones(len(half),bool)),error_other_places=test(kind,P1,D,~half),shares=dict(mast_m=10,user_m=1.5,distance_m=[round(float(v)) for v in D['d'][q]],ground=sh)))
    import os
    for name,part in (('world_ground_model.json','model'),('world_ground_check.json','check')):
        old=json.load(open(R+name)) if os.path.exists(R+name) else {}; old.update({k:v[part] for k,v in out.items()}); json.dump(old,open(R+name,'w'),indent=None,separators=(',',': ')); open(R+name,'a').write('\n')
