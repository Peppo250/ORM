import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, time
from scipy import stats
from orm_hbre.latent import *
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
shape=(512,512)
chs={'roughness':LatentChannel('roughness',shape,octave_specs(6,5,0.55),'sigmoid'),
     'occlusion':LatentChannel('occlusion',shape,octave_specs(4,3,0.6),'power')}
KB={'roughness':{3:2,4:2,5:1},'occlusion':{1:4,2:4,3:4}}
def lattice(name,rng,stego):
    c=chs[name]
    if not stego: return rng.standard_normal(c.n)
    u=rng.random(c.n); ks=np.zeros(c.n,int)
    for o,k in KB[name].items(): ks[c.off[o]:c.off[o+1]]=k
    bits=rng.integers(0,2,int(ks.sum()))      # whitened ciphertext
    return encode_lattice(bits,ks,u)
def feats(img):
    x=img.astype(np.float64); f=[]
    h=np.bincount(img.ravel(),minlength=256)/img.size
    f+=list(np.add.reduceat(h,np.arange(0,256,8)))
    f+=[x.mean(),x.std(),stats.skew(x.ravel()),stats.kurtosis(x.ravel())]
    for d in (np.diff(x,axis=0),np.diff(x,axis=1),x[1:,1:]-x[:-1,:-1]):
        a=np.abs(d).ravel(); f+=[a.mean(),a.std(),stats.kurtosis(d.ravel()),(d==0).mean(),(np.abs(d)>=2).mean()]
    F=np.abs(np.fft.fftshift(np.fft.fft2(x-x.mean())))**2
    yy,xx=np.indices(F.shape); r=np.hypot(yy-256,xx-256).astype(int)
    rad=np.bincount(r.ravel(),F.ravel())/np.maximum(np.bincount(r.ravel()),1)
    f+=list(np.log1p(np.add.reduceat(rad[:256],np.arange(0,256,16))))
    xc=x-x.mean(); v=(xc**2).mean()
    f+=[(xc[:,:-k]*xc[:,k:]).mean()/v for k in (1,2,3,4,8)]
    # LSB / parity statistics
    f+=[(img&1).mean(), ((img[:,1:]^img[:,:-1])&1).mean()]
    return f
N=200
X={n:[] for n in chs}; Y=[]
t=time.time()
for s in range(2*N):
    stego=s%2==1; rng=np.random.default_rng(1000+s); Y.append(int(stego))
    for n,c in chs.items(): X[n].append(feats(c.to_u8(c.render(lattice(n,rng,stego)))))
print('features',round(time.time()-t),'s')
Y=np.array(Y); cv=StratifiedKFold(5,shuffle=True,random_state=42)
def auc(F,model):
    p=cross_val_predict(model,F,Y,cv=cv,method='predict_proba')[:,1]; a=roc_auc_score(Y,p); return max(a,1-a)
for n in list(chs)+['joint']:
    F=np.hstack([np.array(X[k]) for k in chs]) if n=='joint' else np.array(X[n])
    g=auc(F,GradientBoostingClassifier(n_estimators=100,max_depth=3,random_state=42))
    r=auc(F,RandomForestClassifier(n_estimators=200,random_state=42))
    print(f'{n:10s} corrected AUC  GBM={g:.3f}  RF={r:.3f}   ({F.shape[1]} features, {N} covers + {N} stegos)')
