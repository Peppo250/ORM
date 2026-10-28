import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, scipy.sparse as sp
from orm_hbre.latent import *
shape=(512,512)
rough=LatentChannel('roughness',shape,octave_specs(6,5,0.55),'sigmoid')
occ=LatentChannel('occlusion',shape,octave_specs(4,3,0.6),'power')
def pool(h,w,f):
    H,W=h//f,w//f
    rows=np.repeat(np.arange(H*W),f*f)
    yy,xx=np.indices((H,W)); base=(yy*f*w+xx*f).ravel()
    off=(np.arange(f)[:,None]*w+np.arange(f)[None,:]).ravel()
    cols=(base[:,None]+off[None,:]).ravel()
    return sp.csr_matrix((np.full(len(rows),1.0/(f*f)),(rows,cols)),shape=(H*W,h*w))
def make(c,kb,seed):
    r=np.random.default_rng(seed); u=r.random(c.n); ks=np.zeros(c.n,int)
    for o,k in kb.items(): ks[c.off[o]:c.off[o+1]]=k
    bits=r.integers(0,2,int(ks.sum())); return bits,encode_lattice(bits,ks,u),ks,u
for name,c,kb in (('roughness',rough,{2:1,3:1}),('roughness',rough,{3:1,4:1}),('occlusion',occ,{1:2,2:2,3:2})):
    bits,v,ks,u=make(c,kb,3); img=c.to_u8(c.render(v))
    row=[]
    for f in (1,2,4):
        if f==1: im=img; A=c.A
        else:
            P=pool(512,512,f); im=np.clip(np.round((P@img.reshape(-1).astype(float))),0,255).astype(np.uint8); A=(P@c.A).tocsr()
        # decoder at reduced res: temporarily swap A, pixel count
        vh=c.estimate(im,known_mask=(ks==0),v_known=v,noise_sigma_u8=0.35,A=A)
        got=np.concatenate([x for _,x in decode_lattice(vh,ks,u)])
        row.append(f'mip{ {1:0,2:1,4:2}[f] }: BER={np.mean(bits!=got):.4f}')
    print(name,kb,f'bits={len(bits)}','  '.join(row))
