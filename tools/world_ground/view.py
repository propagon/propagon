"""The chance of a free view on real ground, and formulas for it."""
import numpy as np
np.set_printoptions(linewidth=200,precision=3,suppress=True)
HB=np.array([2,5,10,20,30,50.]); HU=np.array([0.5,1.5,5,10.])
def views(f,R0):
    d=np.load(f); Z=d['z'].astype(float); rel=10**d['relief']; x=np.arange(1,Z.shape[1])*10.0
    res=np.zeros((2*len(Z),len(HB),len(HU),len(x)),np.int8)-1; cls=np.zeros(2*len(Z)); pl=np.r_[d['place'],d['place']]; la=np.abs(np.r_[d['lat'],d['lat']])
    for rev in (0,1):
        for i,z in enumerate(Z):
            n=int(np.isfinite(z).sum()); z=z[:n][::-1] if rev else z[:n]; j=rev*len(Z)+i; cls[j]=rel[i,rev]; xx=x[:n-1]; zz=z[1:]-z[0]-xx**2/(2*R0)
            for a,h in enumerate(HB):
                up=np.maximum.accumulate((zz-h)/xx); up=np.r_[-np.inf,up[:-1]]
                for b,u in enumerate(HU): res[j,a,b,:n-1]=(zz+u-h)/xx>=up
    return x,res,cls,pl,la
if __name__=='__main__':
    for f,R0 in (('lines.npz',3389500.),('moonlines.npz',1737400.)):
        x,V,cls,pl,la=views(''+f,R0); np.savez_compressed('view_'+f,x=x,V=V,cls=cls,pl=pl,la=la)
        b=np.geomspace(20,5000,13); mid=np.sqrt(b[1:]*b[:-1]); print(f,V.shape,'distance',mid.round(0))
        W=np.where(V<0,np.nan,V.astype(np.float32))
        for lo,hi in ((0,2),(2,6),(6,15),(15,40),(40,1e3)):
            m=(cls>=lo)&(cls<hi)
            if m.sum()<50: continue
            for h in (1,2,4): print(f'  relief {lo}-{hi} ({m.sum()}) mast {HB[h]:.0f}:',np.array([np.nanmean(W[m,h,1][:,(x>=p)&(x<q)]) for p,q in zip(b[:-1],b[1:])]).round(2))
