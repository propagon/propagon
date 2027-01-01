"""Three masts on real ground (kept 1 m maps of Mars, every 10 m): loss to the best one, against the formulas. three_masts.py DIR lines.npz"""
import sys, glob, os, numpy as np
from multiprocessing import Pool
from propagon.fullwave import TerrainWave
from propagon import planets as pp
from propagon.scenarios import get_scenario
w=pp._world('mars'); G=pp.regolith(w); FILES=sorted(glob.glob(sys.argv[1]+'/*.npz')); F=2.4e9; HB,HU=10.0,1.5; N=14
def at(z,x,y):
    c=(len(z)-1)/2; u,v=x/10+c,y/10+c; i,j=np.clip(u.astype(int),0,len(z)-2),np.clip(v.astype(int),0,len(z)-2); a,b=u-i,v-j
    return (z[j,i]*(1-a)+z[j,i+1]*a)*(1-b)+(z[j+1,i]*(1-a)+z[j+1,i+1]*a)*b
def one(k):
    z=np.asarray(np.load(FILES[k])['a'],float); rng=np.random.default_rng(k); t=rng.uniform(0,2*np.pi)+np.arange(3)*2*np.pi/3; M=1500/3**.5*np.c_[np.cos(t),np.sin(t)]      # 1.5 km apart
    U=[]
    while len(U)<N:
        q=rng.uniform(-1700,1700,2)
        if 50<np.hypot(*(M-q).T).min()<866: U.append(q)
    U=np.array(U); out=np.zeros((N,3))
    for a in range(N):
        for b in range(3):
            v=U[a]-M[b]; L=np.hypot(*v); x=np.arange(0,L+80,10.0); h=at(z,M[b][0]+v[0]/L*x,M[b][1]+v[1]/L*x)
            if not np.isfinite(h).all(): return k,U,M,out*np.nan
            out[a,b]=TerrainWave(x,h-h[0],F,height=HB,ground=G,radius=w.effective_radius,detail=0.2).loss_db(np.array([L]),HU,'vertical')[0]+20*np.log10(4*np.pi*np.hypot(L,HB-HU)*F/299792458.0)
    return k,U,M,out
if __name__=='__main__':
    d=np.load(sys.argv[2]); rel={int(p):10**r for p,r in zip(d['place'],d['relief'][:,0])}; import json; names=[p['map'].split('/')[-2] for p in json.load(open(sys.argv[3]))['places']]; no=[names.index(os.path.basename(f)[:-4]) if os.path.basename(f)[:-4] in names else -1 for f in FILES]
    with Pool(4) as p: res=p.map(one,range(len(FILES)),chunksize=4)
    rng=np.random.default_rng(0); T=(100,110,120,130,140)
    for name,ok in (('Mars-plains',lambda r:r<6),('Mars-hills',lambda r:r>=6)):
        s=get_scenario(name); R=[q for q in res if no[q[0]] in rel and ok(rel[no[q[0]]]) and np.isfinite(q[3]).all()]; real=np.concatenate([q[3] for q in R]); D=np.concatenate([np.hypot(*(q[1][:,None]-q[2][None]).transpose(2,0,1)) for q in R])
        los=rng.random((200,*D.shape))<s.los_probability(D,HU,HB); m,sg=s.pathloss(D,np.hypot(D,HB-HU),HB,HU,F/1e9,los); mod=m+sg*rng.standard_normal(los.shape)
        per=np.array([(q[3].min(1)[:,None]<np.array(T)).mean(0) for q in R])
        print(name,len(R),'places; loss to the best of three masts below',T,'dB\n   ground ',(real.min(1)[:,None]<np.array(T)).mean(0).round(3),'+-',(per.std(0)/len(R)**.5).round(3),'\n   formula',[round(float((mod.min(2)<t).mean()),3) for t in T],'\n   one mast, ground ',[round(float((real<t).mean()),3) for t in T],'formula',[round(float((mod<t).mean()),3) for t in T])
