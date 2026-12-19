"""Single ID space for executed chunks: 26 translations then 6 pure turns."""
import json, gzip, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
VERSION='turn7_move26_90_v1'
BASE_SHA='814cb8c32318f33e6e9e9e39d787d7e863a242718aa14d1643ff87053bbd2c2d'
LIB=json.loads((ROOT/'actions.json').read_bytes())
CODES=tuple(x['code'] for x in LIB)
INDEX={s:i for i,s in enumerate(CODES)}
TURN_NAMES=('MOVE','L60','L75','L90','R60','R75','R90')
assert len(INDEX)==32 and [x['id'] for x in LIB]==list(range(32))
assert all(s.endswith('F') and len(s)<=4 for s in CODES[:26])
assert CODES[26:]==('LLLL','LLLLL','LLLLLL','RRRR','RRRRR','RRRRRR')
def gate(cid):
    if not 0<=cid<32:raise ValueError(cid)
    return 0 if cid<26 else cid-25

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def lines(p):
    with gzip.open(p) as f:return [json.loads(x) for x in f]

def simplify(a):
    # Retain the original simulator step for every surviving prefix. A cancelled pair has zero net yaw.
    if 'LR' not in a and 'RL' not in a:return a,list(range(len(a)+1)),[]
    stack=[];ticks=[0];pairs=[]
    for i,s in enumerate(a):
        if stack and stack[-1]+s in ('LR','RL'):
            stack.pop();ticks.pop();pairs.append((ticks[-1],i+1))
            ticks[-1]=i+1
        else:
            stack.append(s);ticks.append(i+1)
    return ''.join(stack),ticks,pairs

def split(a):
    if a and not a.endswith('F'):raise ValueError('terminal turn requires explicit treatment')
    clean,source,pairs=simplify(a)
    steps=[0];ids=[];t=0
    while t<len(clean):
        # A 60/75/90-degree block is a turn-only decision. Preserve any residual yaw for the new view.
        for n in range(min(6,len(clean)-t),0,-1):
            cid=INDEX.get(clean[t:t+n])
            if cid is not None:break
        else:raise ValueError((t,clean[t:t+20]))
        ids.append(cid);t+=n;steps.append(t)
    assert ''.join(CODES[j] for j in ids)==clean and source[steps[-1]]==len(a)
    assert not any(min(ids[k:k+3])>=26 for k in range(len(ids)-2))
    return dict(ids=ids,steps=steps,raw=[source[t] for t in steps],cancelled=pairs)

def guard(proposal, completed):
    """Apply the baseline's third-turn override in the simulator, after prediction."""
    cid = proposal["peak"]
    block = (cid is not None and cid >= 26 and len(completed) >= 2
             and min(completed[-2:]) >= 26)
    if block:
        cid = proposal["heat_peak"]
    code = "S" if cid is None else CODES[cid]
    return dict(proposal, peak=cid, chosen=code, suppressed=block,
                chunk=["SFLR".index(c) for c in code])
