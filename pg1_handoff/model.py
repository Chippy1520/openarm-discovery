"""Observation-only recurrent ACT policy; no simulator or VLM runtime dependencies."""
from collections import deque
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F

OBS = ('rgb', 'depth_mm', 'q', 'world', 'vlm')


@dataclass(frozen=True)
class Config:
    width: int = 64
    chunk: int = 12
    history: int = 8
    latent: int = 16
    image_size: int = 48

    def __post_init__(self):
        if min(vars(self).values()) < 1 or self.width % 4:
            raise ValueError('positive dimensions and width divisible by four required')


class Policy(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = config
        d = config.width
        for key, n in [('state', 40), ('action', 8)]:
            self.register_buffer(key+'_mean', torch.zeros(n))
            self.register_buffer(key+'_std', torch.ones(n))
        self.vision = nn.Sequential(nn.Conv2d(5,16,5,2,2), nn.GELU(), nn.Conv2d(16,32,3,2,1), nn.GELU(), nn.AdaptiveAvgPool2d((3,3)), nn.Flatten(), nn.Linear(288,d))
        self.fuse = nn.Sequential(nn.Linear(d+44,d), nn.LayerNorm(d), nn.GELU())
        self.gru = nn.GRUCell(d,d)
        self.queries = nn.Parameter(torch.randn(config.chunk,d)*0.02)
        self.posterior = nn.GRU(8,d,batch_first=True)
        self.gaussian = nn.Linear(2*d,2*config.latent)
        self.z_token = nn.Linear(config.latent,d)
        layer = nn.TransformerDecoderLayer(d,4,2*d,dropout=0,batch_first=True)
        self.decoder = nn.TransformerDecoder(layer,2)
        self.out = nn.Linear(d,8)

    def encode(self, obs):
        if set(obs) != set(OBS):
            raise ValueError(f'expected observation fields {OBS}')
        rgb = obs['rgb']; b,h = rgb.shape[:2]
        size = (self.config.image_size,)*2
        rgb = F.interpolate(rgb.flatten(0,1).permute(0,3,1,2).float()/255,size,mode='bilinear',align_corners=False)
        depth = F.interpolate(obs['depth_mm'].flatten(0,1).unsqueeze(1).float(), size, mode='nearest')
        valid = (depth > 0) & (depth < 65535)
        image = torch.cat([rgb,torch.where(valid, depth/1000, 0),valid.float()],1)
        state = (torch.cat([obs['q'],obs['world']],-1)-self.state_mean)/self.state_std
        cue = obs['vlm']; cue = torch.where(cue[...,3:] > 0, cue, 0)
        return self.fuse(torch.cat([self.vision(image).reshape(b,h,-1),state,cue],-1))

    def remember(self, tokens, mask):
        hidden = tokens.new_zeros(tokens.size(0),self.config.width)
        for x, valid in zip(tokens.unbind(1),mask.unbind(1)):
            hidden = torch.where(valid[:,None], self.gru(x,hidden),hidden)
        return hidden

    def decode(self, hidden, z):
        memory = torch.stack([hidden,self.z_token(z)],1)
        return self.out(self.decoder(self.queries.expand(hidden.size(0),-1,-1),memory))

    def prior(self, hidden):
        return self.decode(hidden,hidden.new_zeros(hidden.size(0),self.config.latent))*self.action_std+self.action_mean

    def forward(self, obs, history_mask):
        return self.prior(self.remember(self.encode(obs),history_mask))

    def objective(self, obs, history_mask, actions, valid, beta):
        h = self.remember(self.encode(obs),history_mask)
        target = (actions-self.action_mean)/self.action_std
        seq,_ = self.posterior(target)
        last = seq[torch.arange(h.size(0),device=h.device),valid.sum(1)-1]
        mu,logvar = self.gaussian(torch.cat([h,last],-1)).chunk(2,-1)
        logvar = logvar.clamp(-12,8)
        pred = self.decode(h,mu+torch.randn_like(mu)*(0.5*logvar).exp())
        l1 = ((pred-target).abs()*valid[...,None]).sum()/(8*valid.sum())
        kl = 0.5*(mu.square()+logvar.exp()-1-logvar).sum(-1).mean()
        return l1+beta*kl, l1.detach(), kl.detach()


class Stream:
    """One episode per instance. step accepts one unbatched observation; returns Kx8 numpy."""
    def __init__(self, model):
        self.model = model.eval()
        self.tokens = deque(maxlen=model.config.history)

    def reset(self):
        self.tokens.clear()

    @torch.inference_mode()
    def step(self, obs):
        device = self.model.queries.device
        x = {k:torch.as_tensor(v,device=device)[None,None] for k,v in obs.items()}
        self.tokens.append(self.model.encode(x))
        tokens = torch.cat(tuple(self.tokens),1)
        h = self.model.remember(tokens,torch.ones(tokens.shape[:2],device=device,dtype=torch.bool))
        return self.model.prior(h)[0].cpu().numpy()


def load_policy(path, device='cpu'):
    ck = torch.load(path,map_location='cpu',weights_only=True)
    if ck['version'] != 1:
        raise ValueError('unsupported checkpoint')
    m = Policy(Config(**ck['config']))
    m.load_state_dict(ck['model']); return m.to(device).eval()
