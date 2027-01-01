"""Echoes of the hills for links on the lines: sums from which spreads follow for any strength of the direct wave. echoes.py LINES WIDE OUT world masts every"""
import sys, time, numpy as np
from multiprocessing import Pool
from propagon import planets as pp, surface
from propagon.picture_maps import _from_middle
from propagon.terrain import Terrain
LINES,WIDE,OUT,WORLD=sys.argv[1:5]; MASTS=[float(v) for v in sys.argv[5].split(',')]; EVERY=int(sys.argv[6])
RX=1.5; DIST=np.round(np.geomspace(60,4000,10)); w=pp._world(WORLD); D=dict(np.load(LINES)); W=np.load(WIDE,mmap_mode='r'); MID=np.load(sys.argv[7]) if len(sys.argv)>7 else None
import json
P=[(p['lat'],p['lon']) for p in json.load(open('../../docs/small-hills.json'))['places']] if MID is None else [tuple(q) for q in MID]
STEP=80.0; HALF=150
def one(i):
    k=int(D['place'][i]); Z=W[k]; n=Z.shape[0]; c=(n-1)//2
    x0,y0=(float(v) for v in _from_middle(w,*P[k],D['lat'][i],D['lon'][i])); a=np.radians(D['azimuth'][i]); u=np.array([np.sin(a),np.cos(a)]); L=float(D['length'][i])
    mx,my=x0+u[0]*L/2,y0+u[1]*L/2; ci=int(np.clip(round(mx/STEP)+c,HALF,n-1-HALF)); cj=int(np.clip(round(my/STEP)+c,HALF,n-1-HALF))
    z=np.array(Z[cj-HALF:cj+HALF+1,ci-HALF:ci+HALF+1],float); g=np.arange(-HALF,HALF+1)*STEP; ox,oy=(ci-c)*STEP,(cj-c)*STEP
    X,Y=np.meshgrid(g,g); z=z-(X**2+Y**2)/(2*w.radius)
    T=Terrain(g,g.copy(),z,material=pp.regolith(w).name) if not np.isnan(z).any() else None
    out=np.full((len(MASTS),len(DIST),11),np.nan)
    if T is None: return i,out
    tx=np.array([x0-ox,y0-oy])
    for m,h in enumerate(MASTS):
        for j,d in enumerate(DIST):
            if d>L-50: continue
            rx=tx+u*d
            e=surface.echoes(T,(tx[0],tx[1],h),(rx[0],rx[1],RX),1e9,direct=False)
            p,t=e.power,e.delay
            if not len(p): continue
            ht,hr=float(T.height(*tx))+h,float(T.height(*rx))+RX; zz=T.height(e.place[:,0],e.place[:,1])
            vt=np.c_[e.place-tx,zz-ht]; vr=np.c_[e.place-rx,zz-hr]; los=np.r_[rx-tx,hr-ht]
            def ang(v,ref): return np.arctan2(v[:,0]*ref[1]-v[:,1]*ref[0],v[:,:2]@ref[:2]), np.arctan2(v[:,2],np.hypot(v[:,0],v[:,1]))-np.arctan2(ref[2],np.hypot(ref[0],ref[1]))
            (pd,td),(pa,ta)=ang(vt,los),ang(vr,-los)
            s=lambda q:(p*np.exp(1j*q)).sum()
            out[m,j]=[p.sum(),(p*t).sum(),(p*t*t).sum(),*(f(s(q)) for q in (pd,pa) for f in (np.real,np.imag)),abs(s(td)),abs(s(ta)),t[np.argsort(t)][min(np.searchsorted(np.cumsum(p[np.argsort(t)]),0.5*p.sum()),len(t)-1)],len(p)]
    return i,out
if __name__=='__main__':
    t=time.time(); ks=range(0,len(D['place']),EVERY)
    with Pool(4) as pool: res=pool.map(one,ks,chunksize=2)
    np.savez_compressed(OUT,line=[r[0] for r in res],sums=np.stack([r[1] for r in res]),masts=MASTS,dist=DIST); print(len(res),'lines',round(time.time()-t),'s')
