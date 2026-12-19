"""Turn7 policy with current RGB and instruction only."""
import math, torch
from torch import nn
from torch.nn import functional as F
from actions import ROOT, CODES, LIB, TURN_NAMES, sha
import lora

POLICY='turn7_no_action_history_hfov90'
LIB_SHA=sha(ROOT/'actions.json')
D=2560
TURN_WEIGHT=math.sqrt(632374/62340)

def geometry():
    feats=[]
    for j,row in enumerate(LIB[:26]):
        x,y=row['xy']
        r=math.hypot(x,y)
        yaw=math.radians(row['yaw_deg_right'])
        assert row['id']==j and len(CODES[j])==row['length'] and r>0 and abs(x)<=y+1.e-7
        feats.append([x,y,r,x/r,y/r,math.sin(yaw),math.cos(yaw),row['length']/4])
    return torch.tensor(feats,dtype=torch.float32)

def encode(processor,images,instructions):
    chats=[processor.apply_chat_template([{'role':'user','content':[{'type':'image'},
        {'type':'text','text':s.strip()}]}],tokenize=False,add_generation_prompt=True) for s in instructions]
    x=dict(processor(images=images,text=chats,padding=True,return_tensors='pt'))
    return x

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        geom = geometry()
        self.register_buffer('geom', geom, persistent=False)
        self.cell_embed = nn.Embedding(26, 256)
        self.query_in = nn.Linear(8 + 256, D)
        self.dec_layers = nn.ModuleList()
        for _ in range(2):
            self.dec_layers.append(nn.ModuleList([
                nn.LayerNorm(D), nn.MultiheadAttention(D, 8, batch_first=True),
                nn.LayerNorm(D), nn.MultiheadAttention(D, 8, batch_first=True),
                nn.LayerNorm(D), nn.Sequential(nn.Linear(D, 5120), nn.GELU(),
                                                nn.Linear(5120, D)),
                nn.LayerNorm(D)
            ]))
        self.trunk = nn.Sequential(nn.Linear(D, 1024), nn.GELU())
        self.hm_head = nn.Linear(1024, 1)
        # Match the original RNG stream for every remaining parameter. The
        # discarded linear layer and two normal draws never enter the model.
        nn.Linear(1024, 1)
        torch.empty((32,D)).normal_()
        torch.empty((32,D)).normal_(std=0.57)
        self.turn_query=nn.Parameter(torch.empty(1,1,D))
        self.stop_query=nn.Parameter(torch.empty(1,1,D))
        for q in (self.turn_query,self.stop_query):
            nn.init.normal_(q,std=self.query_in.weight.detach().norm(dim=1).mean().item())
        self.turn_head=nn.Linear(1024,7)
        self.stop_head=nn.Linear(1024,1)

    def forward(self,memory,attention_mask):
        table=self.query_in(torch.cat((self.cell_embed.weight,self.geom),dim=-1))
        pad = ~attention_mask.bool()
        x=torch.cat((table[None],self.turn_query,self.stop_query),dim=1).expand(memory.size(0),-1,-1)
        for ln1,self_attn,ln2,cross_attn,ln3,ffn,ln4 in self.dec_layers:
            h=ln1(x)
            x=x+self_attn(h,h,h,need_weights=False)[0]
            x=x+cross_attn(ln2(x),memory,memory,key_padding_mask=pad,need_weights=False)[0]
            x=ln4(x+ffn(ln3(x)))
        z=self.trunk(x)
        return self.hm_head(z[:,:26]).squeeze(-1),self.turn_head(z[:,26]),self.stop_head(z[:,27]).squeeze(-1)

class Model(nn.Module):
    def __init__(self,backbone):
        super().__init__()
        self.backbone=backbone.requires_grad_(False)
        assert backbone.config.text_config.hidden_size==D
        with torch.random.fork_rng():
            torch.manual_seed(20261027)
            self.head=Head()
            torch.manual_seed(20261112)
            self.input_projection=nn.Linear(D,D,bias=False)
            torch.manual_seed(20261027)
            self.targets=lora.install(backbone)
        assert len(self.targets)==40
        assert all(('lora_' in k)==p.requires_grad for k,p in backbone.named_parameters())
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})

    def train(self,mode=True):
        super().train(mode)
        self.backbone.eval()
        if mode:
            for m in self.backbone.modules():
                if getattr(m,'gradient_checkpointing',False):m.training=True
        return self

    def forward(self,x):
        if any(key in x for key in ("history_ids", "history_lengths", "tick", "actions")):
            raise ValueError("Action history is disabled")
        h=self.backbone(**x,use_cache=False).last_hidden_state.float()
        return self.head(self.input_projection(h),x['attention_mask'])

    def snapshot(self):
        return dict(policy=POLICY,mapping=LIB_SHA,targets=self.targets,codes=CODES,
                    adapter=lora.adapter_state(self),head=self.head.state_dict(),
                    projection=self.input_projection.state_dict())

    def restore(self,state):
        if (state['policy'],state['mapping'],state['targets'],state['codes'])!=(POLICY,LIB_SHA,self.targets,CODES):
            raise ValueError('Incompatible checkpoint')
        self.head.load_state_dict(state['head'])
        self.input_projection.load_state_dict(state['projection'])
        lora.load_adapter(self,state['adapter'])

def decode(heat,route,stop,threshold=.5):
    score=stop.float().sigmoid().item()
    if not (math.isfinite(score) and torch.isfinite(heat).all() and torch.isfinite(route).all()):raise FloatingPointError()
    h=heat.reshape(26).tolist();r=route.reshape(7).tolist()
    mode=r.index(max(r))
    cid=None if score>=threshold else (25+mode if mode else h.index(max(h)))
    code='S' if cid is None else CODES[cid]
    return dict(stop_score=score,peak=cid,chosen=code,chunk=['SFLR'.index(c) for c in code],
                proposed_route=TURN_NAMES[r.index(max(r))],heat_peak=h.index(max(h)),suppressed=False)

@torch.inference_mode()
def decide(model,processor,rgb,instruction):
    x=encode(processor,[rgb.convert('RGB')],[instruction])
    device=next(model.parameters()).device
    return decode(*model({k:v.to(device) for k,v in x.items()}))

def denominators(y):
    real=y['real']
    w=torch.where(y['route']>0,TURN_WEIGHT,1.)
    return torch.stack((26*y['hm'].sum(),(w*real*(y['route']>=0)).sum(),real.sum())).float()

def loss_sums(outputs,y):
    h,t,s=outputs
    heat=F.binary_cross_entropy_with_logits(h.float(),y['heat'].float(),pos_weight=h.new_tensor(10.),reduction='none')
    turn=F.cross_entropy(t.float(),y['route'],weight=t.new_tensor([1.]+[TURN_WEIGHT]*6,dtype=torch.float32),
                         ignore_index=-1,reduction='none')
    stop=F.binary_cross_entropy_with_logits(s.float(),y['stop'].float(),reduction='none')
    return torch.stack(((heat*y['hm'][:,None]).sum(),(turn*y['real']).sum(),(stop*y['real']).sum()))
