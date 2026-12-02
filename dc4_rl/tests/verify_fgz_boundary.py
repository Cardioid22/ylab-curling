"""Which free-guard-zone boundary matches simulator.so? Run from dc4_rl/: python tests/verify_fgz_boundary.py runs/verify_edge"""
import sys, math, numpy as np
sys.path.insert(0,'.')
from dcrl import rules
from dcrl.env import dcsim
R=rules.STONE_RADIUS; T=rules.TEE_Y
def inhouse(p): return math.hypot(p[0],p[1]-T) < rules.HOUSE_RADIUS+R
defs={'y+r<tee':lambda p: not inhouse(p) and p[1]+R<T,'y<tee':lambda p: not inhouse(p) and p[1]<T,'y-r<tee':lambda p: not inhouse(p) and p[1]-R<T}
for D in sys.argv[1:] or ('runs/verify','runs/verify2'):
    d=dict(np.load(D+'/cases.npz')); s=np.load(D+'/server.npz')['pos']; n=len(d['shot'])
    restored=np.all(np.isclose(np.where(d['present'][:,:,None],d['pos'],0.0),s,atol=1e-6),axis=(1,2))
    idx=np.flatnonzero(d['shot']<5)
    raw={i:dcsim.simulate(d['pos'][i].astype(np.float32),d['present'][i],int(d['team'][i]*8+d['shot'][i]//2),*map(float,d['v'][i]))[:2] for i in idx}
    for name,fz in defs.items():
        res={}
        for rule in (0,1):
            m=[i for i in idx if d['rule'][i]==rule]; bad=[]
            for i in m:
                t=int(d['team'][i]); o=1-t; p,pr=d['pos'][i],d['present'][i]; rp,rpr=raw[i]; foul=False
                for k in range(8):
                    j=o*8+k
                    if pr[j] and fz(p[j]):
                        if not rpr[j]: foul=True
                        elif rule==1 and abs(p[j][0])<R and not abs(rp[j][0])<R: foul=True
                if foul!=restored[i]: bad.append(int(i))
            res[rule]=(len(bad),len(m),bad[:5])
        print(D,name,res,flush=True)
