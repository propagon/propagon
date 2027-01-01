"""Loss and view along the lines: loss.py LINES OUT world direction(s) masts freqs receivers every"""
import sys, time, numpy as np
from multiprocessing import Pool
from propagon.fullwave import TerrainWave
from propagon import planets as pp
SRC,OUT,WORLD=sys.argv[1:4]
DIRS=[int(v) for v in sys.argv[4].split(',')]; MASTS=[float(v) for v in sys.argv[5].split(',')]; F=[float(v)*1e9 for v in sys.argv[6].split(',')]; RX=[float(v) for v in sys.argv[7].split(',')]; EVERY=int(sys.argv[8]); STEP=float(sys.argv[9]) if len(sys.argv)>9 else 20.0
w=pp._world(WORLD); ground=pp.regolith(w); D=np.load(SRC); Z=D['z'].astype(float); DX=float(D['step']) if 'step' in D else 10.0
def one(q):
    i,rev=q; z=Z[i]; n=int(np.isfinite(z).sum()); z=z[:n]; z=z[::-1] if rev else z; z=z-z[0]; x=np.arange(n)*DX
    R=np.arange(20.0,(Z.shape[1]-1)*DX-60,STEP); r=R[R<=x[-1]-60]
    loss=np.full((len(MASTS),len(F),len(RX),len(R)),np.nan,np.float32); seen=np.zeros((len(MASTS),len(RX),len(R)),np.int8)-1
    for a,h in enumerate(MASTS):
        for b,f in enumerate(F):
            t=TerrainWave(x,z,f,height=h,ground=ground,radius=w.effective_radius,detail=0.2)
            for c,rx in enumerate(RX): loss[a,b,c,:len(r)]=t.loss_db(r,rx,'vertical')
        for c,rx in enumerate(RX): seen[a,c,:len(r)]=t.visible(r,np.interp(r,x,z)+rx)
    return i,rev,loss,seen
if __name__=='__main__':
    t0=time.time(); jobs=[(i,d) for d in DIRS for i in range(0,len(Z),EVERY)]
    with Pool(4) as p: res=p.map(one,jobs,chunksize=4)
    np.savez_compressed(OUT,line=[q[0] for q in res],rev=[q[1] for q in res],loss=np.stack([q[2] for q in res]),seen=np.stack([q[3] for q in res]),masts=MASTS,f=F,rx=RX,step=STEP)
    print(len(jobs),'lines',round(time.time()-t0),'s')
