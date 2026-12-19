"""Offline preflight, real JPEG batches and decoder gradients. Never starts a trainer."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from actions import ROOT, CODES, guard, sha
from dataset import Dataset, GLOBAL, MICRO, WORLD, ACCUM, N, UPDATES, plan
from train import Frames, expert_counts, TRAINABLE
from model import Head, decode, loss_sums, denominators, D
from eval_schedule import targets
from eval128 import PANEL_SHA


class TestProcessor:
    """Validate the chat payload before substituting dummy backbone tokens."""
    def apply_chat_template(self, chat, **kwargs):
        assert len(chat) == 1 and chat[0]['role'] == 'user'
        image, text = chat[0]['content']
        assert image == {'type':'image'} and text['type'] == 'text'
        return text['text']

    def __call__(self, images, text, **kwargs):
        assert len(images) == len(text) == MICRO
        assert all(image.size == (640,480) for image in images)
        self.text = text
        return dict(input_ids=torch.zeros(MICRO,1,dtype=torch.long),
                    attention_mask=torch.ones(MICRO,1,dtype=torch.long))


def check_head():
    torch.manual_seed(20261027)
    net = Head()
    assert not any('history' in k for k in net.state_dict())
    assert sum(p.numel() for p in net.parameters()) == 160705545
    # Test the actual two-layer decoder, including masks, without loading Qwen.
    h,t,s = net(torch.randn(2,4,D), torch.tensor([[1,1,1,0],[1,1,1,1]]))
    assert (h.shape,t.shape,s.shape) == ((2,26),(2,7),(2,))
    (h.sum()+t.sum()+s.sum()).backward()
    for k,p in net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), k
    stop = torch.tensor(-1.)
    for move in range(26):
        heat = torch.zeros(26)
        heat[move] = 1.
        for route in range(7):
            turn = torch.zeros(7)
            turn[route] = 1.
            proposal = decode(heat,turn,stop)
            assert guard(proposal,[])['peak'] == (move if not route else route+25)
            assert guard(proposal,[26,30])['peak'] == move
            assert guard(proposal,[26,30])['suppressed'] == bool(route)
            assert guard(decode(heat,turn,-stop),[26,30])['chosen'] == 'S'


def check(base, full=False):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    assert (GLOBAL,MICRO,WORLD,ACCUM,N,UPDATES) == (320,80,4,1,725466,2268)
    assert sha(ROOT/'panel128.json') == PANEL_SHA
    assert sha(base/'panel_val.json.gz') == 'ffd8707b6ce774c7d7ec640085c0adf6bd9df842a14e76d5d111da4de8fb0c07'
    ds = Dataset(base, verify_rgb=full)
    ids,digest = plan()
    assert np.array_equal(np.sort(ids[ids>=0]),np.arange(N))
    valid = np.repeat([len(g['episodes']) for g in ds.groups], np.diff(ds.start))
    assert valid.sum() == N and int(valid[ds.valid].sum()) == ds.heat_valid == 608710
    if full:
        counts = np.zeros(4, dtype=int)
        for n in range(N):
            r = ds.get(n,False)
            assert 'history_ids' not in r and 'history_lengths' not in r
            if r['heat_mask']:
                assert r['route'] == 0 and r['heat'][r['expert']] == 1 and r['heat'].sum() == 1
            else:
                assert not r['heat'].any()
            counts += (int(r['route']==0),int(r['route']>0),r['stop'],r['heat_mask'])
        assert counts.tolist() == [632374,62340,30752,608710]
        check_head()
    proc = TestProcessor()
    frames = Frames(ds,proc,ids[0,0])
    batches = {}
    for step in (1,200,UPDATES):
        active = total = 0
        for rank in range(WORLD):
            indices = ids[step-1,rank::WORLD]
            rows = [frames[i] for i in indices]
            x,y = frames.batch(rows)
            assert set(x) == {'input_ids','attention_mask'}
            assert proc.text == [r['instruction'].strip() for r in rows]
            assert np.array_equal(y['ids'].numpy(),indices)
            assert not (y['hm'] & ~y['real']).any()
            h = torch.zeros_like(y['heat'],requires_grad=True)
            t = torch.zeros(MICRO,7,requires_grad=True)
            s = torch.zeros(MICRO,requires_grad=True)
            loss = loss_sums((h,t,s),y)
            assert denominators(y)[0] == y['hm'].sum()*26 and torch.isfinite(loss).all()
            loss.sum().backward()
            assert (h.grad[~y['hm']] == 0).all()
            assert torch.equal(h.grad < 0,(y['heat']==1) & y['hm'][:,None])
            assert torch.equal(t.grad.ne(0).any(1), y['real'] & (y['route']>=0))
            assert torch.equal(s.grad.ne(0),y['real'])
            # History-derived metric flags must not change inputs or losses.
            for row in rows:
                for key in ('suppress_turn','previous_turn'):
                    row[key] = not row[key]
            x2,y2 = frames.batch(rows)
            assert all(torch.equal(x[k],x2[k]) for k in x)
            assert torch.equal(loss,loss_sums((h,t,s),y2))
            active += int(y['hm'].sum())
            total += int(y['real'].sum())
        batches[step] = (total,active)
    assert batches == {1:(320,275),200:(320,269),2268:(26,23)}
    print(json.dumps(dict(full=full,rows=N,heat=ds.heat_valid,batches=batches,
          batch=GLOBAL,order=digest,history='none',eval_steps=targets(UPDATES),
          expected_trainable=TRAINABLE),indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',required=True,type=Path)
    ap.add_argument('--full',action='store_true')
    a=ap.parse_args()
    check(a.data,a.full)
