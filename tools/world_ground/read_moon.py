"""The same for the south of the Moon: 5 m maps of the laser altimeter, at random places south of 87 degrees and around the sites that missions look at."""
import re, sys, time, warnings, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from propagon import planets as pp, small_hills as sh
warnings.simplefilter('ignore')
B="https://astrogeo-ard.s3.us-west-2.amazonaws.com/"; F="moon/lro/lola/barker_south_pole_dems/"
names=re.findall(r'<Prefix>'+F+r'([^<]+)/</Prefix>',urllib.request.urlopen(f"{B}?list-type=2&prefix={F}&delimiter=/",timeout=30).read().decode())
names=[n for n in names if n!='Site20']                                             # Site20v2 is its better version
w=pp.MOON; T=sh._table('global'); S=np.arange(-11,12)*200.0; G=np.arange(-275,276)*80.0
def relief(lat,lon):
    X,Y=np.meshgrid(S,S)
    z=np.asarray(pp._heights('moon-118m',*pp.travel(w,(lat,lon),np.degrees(np.arctan2(X,Y)),np.hypot(X,Y)),None,200.0,True),float)
    return float(sh._relief(pp._filled(z),T)[0].mean())
def middle(i):
    x,y=i['x0']+i['dx']*i['width']/2,i['y0']-i['dy']*i['height']/2; rho=np.hypot(x,y)
    return -90+2*float(np.degrees(np.arctan(rho/(2*w.radius)))),float(np.degrees(np.arctan2(x,y)))
def one(q):
    k,name,lat,lon,src,reach=q; rng=np.random.default_rng(5000+k)
    for _ in range(3):
        try:
            g=np.arange(-reach,reach+1,200.0); X,Y=np.meshgrid(g,g)
            on=np.isfinite(np.asarray(pp._heights(src,*pp.travel(w,(lat,lon),np.degrees(np.arctan2(X,Y)),np.hypot(X,Y)),None,200.0,True),float))
            ys,xs=np.nonzero(on); out=[]
            if len(ys)<50: return out,None
            for _t in range(600):
                if len(out)==(8 if name is None else 16): break
                i=rng.integers(len(ys)); a=rng.uniform(0,360); L=5000.0; x0,y0=X[ys[i],xs[i]]+rng.uniform(-90,90),Y[ys[i],xs[i]]+rng.uniform(-90,90)
                t=np.linspace(0,L,26); x,y=x0+t*np.sin(np.radians(a)),y0+t*np.cos(np.radians(a)); c,r=np.rint((x-g[0])/200).astype(int),np.rint((y-g[0])/200).astype(int)
                if (c<0).any() or (r<0).any() or (c>=len(g)).any() or (r>=len(g)).any() or not on[r,c].all(): continue
                la,lo=pp.travel(w,(lat,lon),float(np.degrees(np.arctan2(x0,y0))),float(np.hypot(x0,y0)))
                # the direction at the mast itself: from the place to its end
                la2,lo2=pp.travel(w,(lat,lon),float(np.degrees(np.arctan2(x[-1],y[-1]))),float(np.hypot(x[-1],y[-1])))
                xx,z=pp.fetch_profile('moon',(float(la),float(lo)),(float(la2),float(lo2)),spacing=10.0,source=src)
                z=z[:501]
                if len(z)<490 or np.isnan(z).any(): continue
                out.append((k,L,a,float(la),float(lo),relief(float(la),float(lo)),relief(float(la2),float(lo2)),z))
            X,Y=np.meshgrid(G,G)
            return out,pp._complete(w,src,True,*pp.travel(w,(lat,lon),np.degrees(np.arctan2(X,Y)),np.hypot(X,Y)),None,80.0)[0].astype(np.float32)
        except OSError: time.sleep(2)
    return [],None
if __name__=='__main__':
    t=time.time(); rng=np.random.default_rng(1); n=int(sys.argv[1]) if len(sys.argv)>1 else 150
    r=w.radius*np.radians(3)*np.sqrt(rng.uniform(0,0.94,n)); th=rng.uniform(0,360,n)
    places=[(k,None,-90+float(np.degrees(r[k]/w.radius)),float(th[k]),'moon-south-5m',4000.0) for k in range(n)]
    print(len(names),names)
    if n>=100:
        for j,m in enumerate(names):
            url=f'{B}{F}{m}/{m}.tif'; la,lo=middle(pp._info(url)); print(m,round(la,2),round(lo,1)); places.append((n+j,m,la,lo,url,8000.0))
    with ThreadPoolExecutor(16) as pool: res=list(pool.map(one,places))
    rows=[r for q,_ in res for r in q]; print(len(rows),'lines',round(time.time()-t),'s')
    np.savez('moonlines.npz',place=[r[0] for r in rows],length=[r[1] for r in rows],azimuth=[r[2] for r in rows],lat=[r[3] for r in rows],lon=[r[4] for r in rows],relief=[[r[5],r[6]] for r in rows],z=np.stack([r[7] for r in rows]).astype(np.float32))
    wide=[q if q is not None else np.full((551,551),np.nan,np.float32) for _,q in res]; np.save('moonwide.npy',np.stack(wide)); np.save('moonmid.npy',[(q[2],q[3]) for q in places]); print('all',round(time.time()-t),'s')
