"""Lines of real ground for the statistics: from the 1 m maps of Mars every 10 m, up to 5 km long, and the relief around both ends on the global map."""
import json, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from propagon import planets as pp, small_hills as sh
from propagon.picture_maps import _BUCKET
warnings.simplefilter('ignore')
P=json.load(open('../../docs/small-hills.json'))['places']
T=sh._table('global'); W=np.arange(-11,12)*200.0
def relief(lat,lon):
    s='mars-463m' if pp._wrong('mars-200m',lat,lon) else 'mars-200m'
    X,Y=np.meshgrid(W,W)
    z=np.asarray(pp._heights(s,*pp.travel(pp.MARS,(lat,lon),np.degrees(np.arctan2(X,Y)),np.hypot(X,Y)),None,200.0,True),float)
    return float(sh._relief(pp._filled(z),T)[0].mean())
def one(k):
    p=P[k]; url=_BUCKET+p['map']; rng=np.random.default_rng(k); g=np.arange(-12000,12001,200.0)
    for _ in range(3):
        try:
            X,Y=np.meshgrid(g[np.abs(g)<=6000],g)
            on=np.isfinite(np.asarray(pp._heights(url,*pp.travel(pp.MARS,(p['lat'],p['lon']),np.degrees(np.arctan2(X,Y)),np.hypot(X,Y)),None,200.0,True),float))
            ys,xs=np.nonzero(on); out=[]
            for L in (5000.0,3500.0):
                for _t in range(400):
                    if len(out)==8: break
                    i=rng.integers(len(ys)); a=rng.uniform(0,360); x0,y0=X[ys[i],xs[i]]+rng.uniform(-90,90),Y[ys[i],xs[i]]+rng.uniform(-90,90)
                    t=np.linspace(0,L,26); x,y=x0+t*np.sin(np.radians(a)),y0+t*np.cos(np.radians(a))
                    c,r=np.rint((x-X[0,0])/200).astype(int),np.rint((y-Y[0,0])/200).astype(int)
                    if (c<0).any() or (r<0).any() or (c>=on.shape[1]).any() or (r>=on.shape[0]).any() or not on[r,c].all(): continue
                    la,lo=pp.travel(pp.MARS,(p['lat'],p['lon']),float(np.degrees(np.arctan2(x0,y0))),float(np.hypot(x0,y0)))
                    b=pp.travel(pp.MARS,(float(la),float(lo)),a,np.arange(0,L+1,10.0))
                    z=np.asarray(pp._heights(url,*b,None,10.0,True),float)
                    if np.isnan(z).mean()>0.01: continue
                    out.append((k,L,a,float(la),float(lo),relief(float(la),float(lo)),relief(float(b[0][-1]),float(b[1][-1])),pp._filled(z)))
            return out
        except OSError:
            time.sleep(2)
    return []
if __name__=='__main__':
    t=time.time(); ks=list(range(len(P))) if len(sys.argv)<2 else list(range(int(sys.argv[1])))
    with ThreadPoolExecutor(24) as pool: rows=[r for q in pool.map(one,ks) for r in q]
    print(len(rows),'lines at',len({r[0] for r in rows}),'places',round(time.time()-t),'s')
    L=np.array([r[1] for r in rows]); print('5 km:',(L==5000).sum())
    Z=np.full((len(rows),501),np.nan,np.float32)
    for i,r in enumerate(rows): Z[i,:len(r[7])]=r[7]
    np.savez('lines.npz',place=[r[0] for r in rows],length=L,azimuth=[r[2] for r in rows],lat=[r[3] for r in rows],lon=[r[4] for r in rows],relief=[[r[5],r[6]] for r in rows],z=Z)
