"""Score the frozen R2R val_unseen panel using real variable-length Habitat rollouts."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
PANEL_SHA = "2b8c088ab91ebde7865e2b9a634cb5a661c79e7194b1ef318c6aae63cb734a28"


def score(out, panel, update):
    from actions import CODES,TURN_NAMES
    from collections import Counter
    lengths=Counter()
    routes=Counter()
    after=repeat=returned=suppressed=partial=0
    total_f=total_actions=spin=0
    keys = {tuple(k) for k in panel}
    episodes = {}
    for folder in sorted(out.glob("rollouts_*")):
        traces = defaultdict(list)
        for line in (folder/"decisions.jsonl").read_text().splitlines():
            decision = json.loads(line)
            key = (decision["scene"],decision["episode_id"])
            traces[key].append(decision)
        for line in (folder/"results.jsonl").read_text().splitlines():
            row = json.loads(line)
            key = (row["scene"],row["episode_id"])
            if key in episodes or key not in keys:
                raise ValueError(f"Unexpected or repeated episode {key}")
            decisions = traces.pop(key)
            count, stopped = 0, False
            history=[]
            for tick, d in enumerate(decisions):
                chunk, actual = d["chunk"], d["executed"]
                assert tick == d["tick"] and not stopped
                assert d['chosen']==''.join('SFLR'[a] for a in chunk)
                assert 0 <= d['stop_score'] <= 1
                assert history==d['history_ids'] and len(history)==tick
                assert 0<=d['heat_peak']<26
                t=TURN_NAMES.index(d['proposed_route'])
                block=bool(t and len(history)>=2 and min(history[-2:])>=26 and d['stop_score']<.5)
                assert d['suppressed']==block
                suppressed+=int(block)
                if history and history[-1]>=26:
                    after+=1
                    if d['peak'] is not None:
                        repeat+=int(d['peak']>=26)
                        returned+=int(d['peak']<26)
                if d['stop_score']>=.5:
                    assert chunk==[0] and d['peak'] is None
                else:
                    assert d['peak']==(25+t if t and not block else d['heat_peak'])
                    assert 0 <= d["peak"] < 32 and 1<=len(chunk)<=6 and set(chunk)<={1,2,3}
                    routes[TURN_NAMES[d['peak']-25 if d['peak']>=26 else 0]]+=1
                    if actual==chunk:history.append(d['peak'])
                    else:partial+=1
                    assert d['chosen'] == CODES[d['peak']]
                    lengths[len(chunk)]+=1
                    total_actions+=len(actual)
                    total_f+=actual.count(1)
                    spin+=int(d['peak']>=26)
                expected = chunk[:300-count]
                if 0 in expected:
                    expected = expected[:expected.index(0)+1]
                assert actual and actual==expected
                count += len(actual)
                stopped = actual[-1]==0
            assert row["max_chunk"]==6 and row["max_move"]==4 and len(decisions)==row["model_calls"]
            assert row["steps"]==count and stopped==row["stopped"] and (stopped or count==300)
            assert row["truncated"]== (not stopped)
            assert bool(row["success"])==(stopped and row["distance_to_goal"]<3)
            assert not row["success"] or row["oracle_success"]
            episodes[key]=row
        assert not traces
    if set(episodes)!=keys:
        raise ValueError("Rollouts do not cover exactly the requested panel")
    rows=list(episodes.values())
    return dict(update=update, hfov=90, episodes=len(rows),
                reached=sum(int(r['oracle_success']) for r in rows),
                after_turn=after,repeat_turn=repeat,return_to_move=returned,suppressed_third=suppressed,
                p_turn_given_turn=repeat/after if after else None,partial_chunks=partial,route_counts=dict(routes),
                blocked50=sum(r['blocked_forward_steps']>=50 for r in rows), successes=sum(int(r["success"]) for r in rows),
                sr=statistics.mean(r["success"] for r in rows), spl=statistics.mean(r["spl"] for r in rows),
                oracle_success=statistics.mean(r["oracle_success"] for r in rows),
                ne_m=statistics.mean(r["distance_to_goal"] for r in rows),
                stopped=sum(r["stopped"] for r in rows), truncated=sum(r["truncated"] for r in rows),
                max_chunk=6,max_move=4, primitive_action_budget=300, chunk_counts={str(k):lengths[k] for k in range(1,7)},
                collisions=sum(r["collisions"] for r in rows),forward_steps=total_f,
                collisions_per_100F=100*sum(r["collisions"] for r in rows)/max(1,total_f),
                blocked_per_100F=100*sum(r["blocked_forward_steps"] for r in rows)/max(1,total_f),
                turn_chunks=spin,calls_per_100_motion=100*sum(lengths.values())/max(1,total_actions),
                early_stop=sum(r["stopped"] and r["first_entry"] is None for r in rows),
                left_then_stopped=sum(r["stopped"] and r["first_entry"] is not None and r["distance_to_goal"]>=3 for r in rows), panel_source_sha256=PANEL_SHA,
                action_history="none",executor_turn_guard=True,visual_memory=False, threshold=0.5, trace_verified=True)


def run(args):
    env=os.environ.copy()
    panel_bytes=(HERE/"panel128.json").read_bytes()
    if hashlib.sha256(panel_bytes).hexdigest()!=PANEL_SHA:
        raise ValueError("Historical panel changed")
    panel=json.loads(panel_bytes)
    assert len(panel)==len(set(map(tuple,panel)))==128
    if args.smoke:
        panel=panel[:1]
    if args.out.exists():
        cached=score(args.out,panel,args.update)
        if json.loads((args.out/"summary.json").read_text()) != cached:
            raise ValueError("Existing evaluation summary does not match traces")
        return
    args.out.parent.mkdir(exist_ok=True,parents=True)
    out=Path(tempfile.mkdtemp(dir=args.out.parent,prefix=args.out.name+"-work-"))
    (out/"panel.json").write_text(json.dumps(panel,indent=2)+"\n")
    gpu_ids=env["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(gpu_ids)==len(set(gpu_ids)) == 4
    gpu_ids = gpu_ids * int(env.get("WORKERS_PER_GPU","1"))
    if args.smoke:
        gpu_ids = gpu_ids[:1]
    env.update(EGL_PLATFORM="surfaceless",__GLX_VENDOR_LIBRARY_NAME="nvidia",HABITAT_SIM_LOG="quiet",MAGNUM_LOG="quiet")
    children=[]
    with tempfile.TemporaryDirectory(prefix="egg4-eval-") as tmp:
        try:
            for i,gpu in enumerate(gpu_ids):
                sock=str(Path(tmp)/str(i))
                model=[sys.executable,"-u",str(HERE/"stop_server.py"),"--model",env["EGG_MODEL"],
                       "--checkpoint",str(args.checkpoint),"--update",str(args.update),"--socket",sock]
                if not args.smoke or args.smoke_gpu:
                    model+=["--gpu-budget-gib","13"]
                elif args.smoke:
                    model+=["--device","cpu"]
                sim=[env["NAV2_SIM_PYTHON"],"-u",str(HERE/"runner.py"),"--config",env["NAV2_SIM_CONFIG"],
                     "--episodes",env["NAV2_EVAL_EPISODES"],"--scenes",env["NAV2_EVAL_SCENES"],"--panel",str(out/"panel.json"),
                     "--socket",sock,"--out",str(out/f"rollouts_{i}"),"--shard",str(i),"--shards",str(len(gpu_ids))]
                for name,cmd in (("model",model),("sim",sim)):
                    gpu_env=dict(env,CUDA_VISIBLE_DEVICES=gpu.strip())
                    if name=="sim":
                        gpu_env.update(PYTHONPATH=env["NAV2_SIM_PYTHONPATH"],LD_LIBRARY_PATH=env["NAV2_SIM_LD_LIBRARY_PATH"])
                        gpu_env.update(EGL_PLATFORM="surfaceless")
                    elif args.smoke and not args.smoke_gpu:
                        gpu_env.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="4")

                    with (out/f"{name}-{i}.log").open("w") as log:
                        children.append(subprocess.Popen(cmd,env=gpu_env,stdout=log,stderr=subprocess.STDOUT))
            deadline=time.monotonic()+86400
            while any(p.poll() is None for p in children):
                if any(p.poll()==0 and not (out/f"rollouts_{i}/results.jsonl").is_file()
                       for i,p in enumerate(children[1::2])):
                    raise RuntimeError(f"Simulator exited before creating rollouts. Logs at {out}")
                if any(p.returncode not in (None,0) for p in children) or time.monotonic()>deadline:
                    raise RuntimeError(f"Evaluation worker failed or timed out. Logs at {out}")
                time.sleep(2)
            if any(p.returncode for p in children):
                raise RuntimeError(f"Evaluation worker failed. Logs at {out}")
        finally:
            for p in children:
                if p.poll() is None:p.terminate()
            for p in children:
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
    result=score(out,panel,args.update)
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    out.rename(args.out)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--update",required=True,type=int)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--smoke-gpu",action="store_true")
    run(p.parse_args())
