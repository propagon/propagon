"""The ground 44 km around each place every 80 m: the 1 m map, and the global map beyond it."""
import json, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from propagon import planets as pp
from propagon.picture_maps import _BUCKET
warnings.simplefilter('ignore')
P=json.load(open('../../docs/small-hills.json'))['places']; G=np.arange(-275,276)*80.0
def one(k):
    p=P[k]; url=_BUCKET+p['map']; X,Y=np.meshgrid(G,G)
    for _ in range(3):
        try: return pp._complete(pp.MARS,url,True,*pp.travel(pp.MARS,(p['lat'],p['lon']),np.degrees(np.arctan2(X,Y)),np.hypot(X,Y)),None,80.0)[0].astype(np.float32)
        except OSError: time.sleep(2)
    return np.full(X.shape,np.nan,np.float32)
if __name__=='__main__':
    t=time.time(); ks=list(range(len(P))) if len(sys.argv)<2 else list(range(int(sys.argv[1])))
    with ThreadPoolExecutor(12) as pool: Z=list(pool.map(one,ks))
    np.save('wide.npy',np.stack(Z)); print(len(Z),'places',int(sum(np.isnan(z).any() for z in Z)),'missing',round(time.time()-t),'s')
