import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from orm_hbre.latent import *
from orm_hbre.compress import apply_compression
from orm_hbre.procedural import generate_orm
shape=(512,512)
rough=LatentChannel('roughness',shape,octave_specs(6,5,0.55),'sigmoid')
occ=LatentChannel('occlusion',shape,octave_specs(4,3,0.6),'power')
met=generate_orm(shape,seed=5).as_rgb_uint8()[:,:,2]
def make(c,kb,seed):
    r=np.random.default_rng(seed); u=r.random(c.n)
    ks=np.zeros(c.n,int)
    for o,k in kb.items(): ks[c.off[o]:c.off[o+1]]=k
    bits=r.integers(0,2,int(ks.sum())); v=encode_lattice(bits,ks,u)
    return bits,v,ks,u
def run(kbr,kbo,store,sig):
    br,vr,ksr,ur=make(rough,kbr,1); bo,vo,kso,uo=make(occ,kbo,2)
    rgb=np.stack([occ.to_u8(occ.render(vo)),rough.to_u8(rough.render(vr)),met],-1)
    out=rgb if store=='lossless' else apply_compression(rgb,'BC7')
    res=[]
    for c,ks,v,u,b,i in ((rough,ksr,vr,ur,br,1),(occ,kso,vo,uo,bo,0)):
        vh=c.estimate(out[:,:,i],known_mask=(ks==0),v_known=v,noise_sigma_u8=sig)
        got=np.concatenate([x for _,x in decode_lattice(vh,ks,u)]); res.append((len(b),np.mean(b!=got)))
    return res
print('lossless, payload oct3..5 k=2,2,1 ; occ 1..3 k=3')
print(run({3:2,4:2,5:1},{1:3,2:3,3:3},'lossless',0.29))
print('lossless, occ k=4')
print(run({3:2,4:2,5:1},{1:4,2:4,3:4},'lossless',0.29))
for kbr in ({3:1,4:1},{3:2,4:1},{3:2,4:2},{4:1},{3:1,4:2}):
    print('BC7 rough',kbr, run(kbr,{1:2,2:2,3:2},'bc7',2.0))
