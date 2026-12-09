"""Factorized keypose ACT. No simulator import, geometry truth, expert or seed argument."""
from collections import deque
import numpy as np
import torch
from torch import nn
from sense import small,survey
from tracker import WorldModel
KCH=12; EXEC=4; HIST=4; POSES=[39,67,137,187,231]; WIDTH=40

def dist(a,b):return ((a[:,None]-b[None])**2).sum(-1)
def radial(a,b):
    d=dist(a,b);return .5*d*np.log(np.maximum(d,1e-16))
def affine(a):return np.column_stack([np.ones(len(a)),a])
def quad(a):
    u,v=a.T
    return np.column_stack([np.ones(len(u)),u,v,u*u,u*v,v*v])
def basis_init(xx):
    mu=xx.mean(0);sd=xx.std(0).clip(.001);xx=(xx-mu)/sd;a=affine(xx);n=len(a)
    G=np.block([[radial(xx,xx)+.018*np.eye(n),a],[a.T,np.zeros((3,3))]])
    return [mu,sd,xx,np.linalg.solve(G,np.vstack([np.eye(n),np.zeros((3,n))]))]
def basis_eval(x,pars):
    mu,sd,centers,coef=pars;x=(x-mu)/sd
    return affine(x),np.column_stack([radial(x,centers),affine(x)])@coef

def fit_parts(x,y,agree):
    models=[];bases=[];res=[];sc=[]
    for k,t in enumerate(POSES):
        incl=agree if k<3 else np.ones(len(y),bool);xx=x[:,:2] if k<3 else x[:,2:];p=basis_init(xx[incl]);a,h=basis_eval(xx,p);v=y[:,t,:7].astype(float);coef=np.linalg.lstsq(a[incl],v[incl],rcond=None)[0];rr=v[incl]-a[incl]@coef;scale=np.abs(rr).max(0).clip(.0002);models.append((p,coef));sc.append(scale);res.append(np.pad(rr/scale,((0,40-len(rr)),(0,0))));bases.append(a@coef)
    # Estimate each clock's arm blend from the archived TRAIN actions, not expert code at runtime.
    # Columns: survey, pregrasp, approach, lift, hover, lower. Open/withdraw reuse lower/hover.
    ends=[(10,0,0),(40,0,1),(68,1,2),(94,2,2),(138,2,3),(188,3,4),(232,4,5),(252,5,5),(290,5,4)]
    pose=y[:,[0,*POSES],:7].astype(float);blend=np.zeros((290,6));st=0
    for end,l,r in ends:
        if l==r:blend[st:end,r]=1
        else:
            diff=pose[:,r]-pose[:,l];v=y[:,st:end,:7]-pose[:,None,l];alpha=(v*diff[:,None]).sum((0,2))/(diff**2).sum();alpha=alpha.clip(0,1);blend[st:end,l]=1-alpha;blend[st:end,r]=alpha
        st=end
    assert np.max(np.abs((blend@pose)-y[:,:,:7]))<1e-5;assert np.ptp(y[:,:,7],axis=0).max()==0
    return dict(models=models,sc=np.asarray(sc),blend=blend,home=pose[0,0],jaw=y[0,:,7],nodes=np.asarray(res))
def geom(x,parts):
    keys=[];h=[]
    for k,(p,coef) in enumerate(parts['models']):
        a,w=basis_eval(x[:,:2] if k<3 else x[:,2:],p);keys.append(a@coef);h.append(np.pad(w,((0,0),(0,40-w.shape[1]))));
    return np.stack(keys,1),np.stack(h,1)

class ACT(nn.Module):
    """A recurrent encoder and CVAE action decoder. Five learned keypose queries yield
    spatial coefficient fields; frozen train-centered TPS cardinal coordinates contract
    those fields, then clock blend yields the 12-tick chunk. No stored residual labels at deploy."""
    def __init__(self):
        super().__init__();d=WIDTH;self.vision=nn.Sequential(nn.Conv2d(4,8,3,2,1),nn.GELU(),nn.Conv2d(8,12,3,2,1),nn.GELU(),nn.AdaptiveAvgPool2d((2,3)),nn.Flatten(),nn.Linear(72,20));self.obs=nn.Sequential(nn.Linear(20+32+4+6,d),nn.LayerNorm(d),nn.GELU());self.gru=nn.GRU(d,d,batch_first=True);self.query=nn.Parameter(torch.randn(5,d)*.35);self.z=nn.Linear(6,d);self.post=nn.Sequential(nn.Linear(KCH*7+d,48),nn.GELU(),nn.Linear(48,12));self.dec=nn.TransformerDecoderLayer(d,4,96,dropout=0,batch_first=True);self.out=nn.Linear(d,40*7);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def encode(self,img,st,cue,clock):
        b,h=img.shape[:2];v=self.vision(img.reshape(-1,18,32,4).permute(0,3,1,2).float()/255).reshape(b,h,-1);tok=self.obs(torch.cat([v,st,cue[:,None].expand(-1,h,-1),clock],-1));return self.gru(tok)[0]
    def decode(self,h,z,w):
        # Full sensor sequence is preceding-or-current only; no future action token at inference.
        mem=torch.cat([h,self.z(z)[:,None]],1);f=self.out(self.dec(self.query[None].expand(len(h),-1,-1),mem)).view(-1,5,40,7);return (f*w[...,None]).sum(2),f
    def posterior(self,h,y):
        mu,lv=self.post(torch.cat([h[:,-1],y.flatten(1)],-1)).chunk(2,-1);lv=lv.clamp(-8,6);return mu+torch.randn_like(mu)*torch.exp(lv*.5),.5*(mu.square()+lv.exp()-1-lv).sum(1).mean()

def thaw(obj):
    if isinstance(obj,torch.Tensor):return obj.detach().cpu().numpy()
    if isinstance(obj,dict):return {k:thaw(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [thaw(i) for i in obj]
    return obj

def frozen(obj):
    if isinstance(obj,np.ndarray):return torch.tensor(obj)
    if isinstance(obj,dict):return {k:frozen(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [frozen(i) for i in obj]
    return obj

class Stream:
    def __init__(self,ck,mode='full'):
        pack=torch.load(ck,map_location='cpu',weights_only=True);assert pack['format']=='pg1-key-act-v1' and mode in ('full','affine','no_history');self.mode=mode;self.net=ACT().eval();self.net.load_state_dict(pack['net']);self.parts=thaw(pack['parts']);self.mem=deque(maxlen=HIST)
    def reset(self,rgb,z,cue,request):
        self.mem.clear();self.tick=0;self.request=request;self.cue=np.asarray(cue,'f4');p=self.parts
        if self.cue[-1]!=1:return False
        u,v=(self.cue[:2]*[640,360]).astype(int)
        if (rgb[v,u,2]>rgb[v,u,0])!=(request=='blue'):return False
        x=survey(rgb,z,self.cue,p['K'],p['T'])
        # At the far reach edge, use a more proximal seat with extra near-rim clearance.
        # Apply before all placement fields (affine, TPS/ACT, bias); pickup is untouched.
        mu,sd,*_=p['models'][4][0]
        self.shift=min(.025,max(0.,x[2]-(mu[0]+1.5*sd[0])))
        x[2:]+=self.shift*np.array([-1.,.5]);base,w=geom(x[None],p);self.base=base[0]
        for k,(mu,sd,coef) in enumerate(p.get('bias',[])):
            pt=x[:2] if k<3 else x[2:];self.base[k]+=(quad(((pt-mu)/sd)[None])@coef)[0]
        self.weights=torch.tensor(w,dtype=torch.float32);self.track=WorldModel(p['K'],p['T']);return True
    @torch.inference_mode()
    def step(self,rgb,z,q):
        t=self.tick;assert t<290;p=self.parts;s=self.track.update(rgb,z,q,.05*t,self.request).features();st=np.r_[q,s[:21],s[29:]];self.mem.append((small(rgb,z),((st-p['sm'])/p['ss']).clip(-6,6),p['blend'][t]));rows=list(self.mem) if self.mode!='no_history' else [self.mem[-1]];rows=[rows[0]]*(HIST-len(rows))+rows;i,st,cl=[torch.as_tensor(np.stack(a)[None]) for a in zip(*rows)]
        h=self.net.encode(i,st.float(),torch.from_numpy(self.cue[None]),cl.float());pred,_=self.net.decode(h,h.new_zeros(1,6),self.weights);delta=pred[0].numpy()*p['sc'] if self.mode!='affine' else 0.;keys=np.vstack([p['home'],self.base+delta]);j=np.minimum(289,t+np.arange(KCH));self.tick+=EXEC
        # Extend the ACT-predicted seating stroke by 1.5%, preserving the
        # original hover and withdrawal endpoint and all approach commands.
        keys[5]+=0.015*(keys[5]-keys[4])
        arm=p['blend'][j]@keys
        # Cross above clutter using the *current ACT's* lifted target pose; then
        # descend over the selected component, without changing jaw or pickup timing.
        for i,tj in enumerate(j):
            if tj<48:
                a,b,lo,hi=(0,3,4,31) if tj<=31 else (3,1,31,47)
                u=np.clip((tj-lo)/(hi-lo),0,1);u=u*u*(3-2*u);arm[i]=(1-u)*keys[a]+u*keys[b]
            elif tj<68:
                u=(tj-47)/20;u=u*u*(3-2*u);arm[i]=(1-u)*keys[1]+u*keys[2]
        jaw=p['jaw'][j].copy();closing=(j>=68)&(j<94)
        u=(j[closing]-67)/26.;jaw[closing]=p['jaw'][67]+(p['jaw'][93]-p['jaw'][67])*u*u*(3-2*u)
        return np.column_stack([arm,jaw])
