import numpy as np
np.set_printoptions(linewidth=200,precision=3,suppress=True)
HB=np.array([2,5,10,20,30,50.]); HU=np.array([0.5,1.5,5,10.])
def nm(f,x0,it=4000):
    n=len(x0); S=[np.array(x0,float)]+[np.array(x0,float)+np.eye(n)[i]*0.15 for i in range(n)]; F=[f(s) for s in S]
    for _ in range(it):
        o=np.argsort(F); S=[S[i] for i in o]; F=[F[i] for i in o]
        if F[-1]-F[0]<1e-9: break
        c=np.mean(S[:-1],0); r=c+(c-S[-1]); fr=f(r)
        if fr<F[0]:
            e=c+2*(c-S[-1]); fe=f(e); S[-1],F[-1]=(e,fe) if fe<fr else (r,fr)
        elif fr<F[-2]: S[-1],F[-1]=r,fr
        else:
            k=c+0.5*(S[-1]-c); fk=f(k)
            if fk<F[-1]: S[-1],F[-1]=k,fk
            else: S=[S[0]]+[S[0]+0.5*(s-S[0]) for s in S[1:]]; F=[F[0]]+[f(s) for s in S[1:]]
    return S[0],F[0]
def model(q,d,hb,hu):
    a,g,h,be,ka=q; D=np.exp(a+g*np.log(np.maximum(hb,hu)/10)+h*np.log(np.minimum(hb,hu)/1.5)); return (1+(d/D)**np.exp(be))**(-np.exp(ka))
for f in ('lines.npz','moonlines.npz'):
    q=np.load('view_'+f); x,V,cls=q['x'],q['V'],q['cls']; W=np.where(V<0,np.nan,V.astype(np.float32)); b=np.geomspace(15,5000,25)
    for lo,hi in (((0,2),(2,6),(6,15),(15,40),(40,1e3),(0,6),(6,1e3)) if f=='lines.npz' else ((0,1e3),)):
        m=(cls>=lo)&(cls<hi); P=[];d=[];H=[];U=[]
        for a,hb in enumerate(HB):
            for c,hu in enumerate(HU):
                for p,r in zip(b[:-1],b[1:]):
                    k=(x>=p)&(x<r)
                    if k.any(): P.append(np.nanmean(W[m,a,c][:,k])); d.append(np.sqrt(p*r)); H.append(hb); U.append(hu)
        P,d,H,U=map(np.array,(P,d,H,U)); C=np.clip(P,0.002,0.998)
        cost=lambda q:-np.mean(P*np.log(np.clip(model(q,d,H,U),1e-6,1-1e-9))+(1-P)*np.log(np.clip(1-model(q,d,H,U),1e-6,1)))+np.mean(P*np.log(C)+(1-P)*np.log(1-C))
        s,c=nm(cost,[np.log(900),0.6,0.2,0.5,-0.5]); M=model(s,d,H,U)
        print(f,lo,hi,int(m.sum()),'D0 %.0f m, mast^%.2f, user^%.2f, power %.2f, tail %.2f'%(np.exp(s[0]),s[1],s[2],np.exp(s[3]),np.exp(s[3]+s[4])),'| rms error %.3f, largest %.3f'%(np.sqrt(np.mean((M-P)**2)),np.abs(M-P).max()), '| at mast 10 user 1.5:',np.round((M-P)[(H==10)&(U==1.5)][::3],2))
