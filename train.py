"""Train on one shuffled pass. Final fixed-shape batch uses explicitly masked filler."""
import argparse,datetime,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from PIL import Image
from model import Model,encode,CODES,POLICY,loss_sums,denominators,TURN_WEIGHT,LIB_SHA
from dataset import VERSION,N,MICRO,WORLD,ACCUM,GLOBAL,SEED,UPDATES,plan
from dataset import Dataset
TRAINABLE=170241033

class Frames:
    def __init__(self,ds,proc,substitute):
        self.ds=ds
        self.proc=proc
        self.substitute=int(substitute)
    def __len__(self):return len(self.ds)
    def __getitem__(self,n):
        n=int(n)
        row=self.ds[n if n>=0 else self.substitute]
        row['id']=n
        return row
    def batch(self,rows):
        x=encode(self.proc,[Image.fromarray(r['rgb']) for r in rows],[r['instruction'] for r in rows])
        ids=torch.tensor([r['id'] for r in rows])
        y=dict(heat=torch.from_numpy(np.stack([r['heat'] for r in rows])),stop=torch.tensor([r['stop'] for r in rows]),
               route=torch.tensor([r['route'] for r in rows]),
               expert=torch.tensor([r['expert'] for r in rows]),
               suppress_turn=torch.tensor([r['suppress_turn'] for r in rows]),
               previous_turn=torch.tensor([r['previous_turn'] for r in rows]),
               hm=torch.tensor([r['heat_mask'] for r in rows])&(ids>=0),real=ids>=0,ids=ids)
        return x,y

def expert_counts(y,peak,selected,stop):
    """Count expert hits even where labels are soft or masked. Match actions.guard."""
    move = (y['route']==0) & y['real']
    peak_hit = (peak==y['expert']) & move
    executed = peak_hit & ~stop & ((selected==0) | y['suppress_turn'])
    masks = torch.stack([move, y['hm'], move & ~y['hm'], move & y['previous_turn']] +
                        [move & (y['expert']==i) for i in range(26)])
    return torch.stack([masks.sum(1),(masks & peak_hit).sum(1),(masks & executed).sum(1)],1)

def expert_report(counts):
    names = ['all_moves','active','masked','after_turn',*CODES[:26]]
    return {name:dict(n=int(n),peak_hit=int(p),chosen_hit=int(c))
            for name,(n,p,c) in zip(names,counts.reshape(-1,3).tolist())}

def write(path,obj):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)

def save(work,net,opt,step,config):
    state=dict(model=net.snapshot(),update=step,config=config,seen=min(step*GLOBAL,N))
    temp=work/'resume.tmp'
    torch.save(dict(**state,optimizer=opt.state_dict()),temp)
    temp.replace(work/'resume.pt')
    if step==1 or step%200==0 or step==UPDATES:
        dst=work/'published'/f'update-{step}.pt'
        torch.save(state,dst.with_suffix('.tmp'))
        dst.with_suffix('.tmp').replace(dst)
        write(dst.parent/'latest.json',dict(update=step,file=dst.name))

def learning_rate(step):
    if step<=30:return 6e-5*step/30
    return 3.e-5*(1+math.cos(math.pi*(step-30)/(UPDATES-30)))

def run(args):
    from transformers import AutoModel, AutoProcessor
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=45))
    rank=dist.get_rank()
    if dist.get_world_size()!=WORLD or (MICRO,WORLD,ACCUM,GLOBAL)!=(80,4,1,320):raise ValueError('batch must be 80 x 4 x 1')
    work=args.work
    ds=Dataset(args.data)
    assert len(ds)==N and UPDATES==2268 and N%GLOBAL==26 and len(CODES)==32
    batches,sha=plan()
    torch.manual_seed(20261211)
    cfg=dict(policy=POLICY,model=str(args.model.resolve()),manifest=ds.manifest,labels=ds.label_version,mapping=LIB_SHA,frame_hash=ds.meta["index"]["frames7.npy"],hfov=90,
             base_labels=VERSION,overlay=ds.overlay_sha256,heat_rows=ds.heat_valid,
             epochs=1,samples=N,steps=UPDATES,seed=SEED,shuffle_hash=sha,sampling='one pass without replacement',
             micro_per_gpu=MICRO,ranks=WORLD,accumulation=ACCUM,global_batch=GLOBAL,tail_actual=N%GLOBAL,
             peak_lr=6e-5,warmup=30,weight_decay=.01,lora_rank=8,lora_alpha=16,heat_pos_weight=10.,
             stop_lambda=1.,stop_rule='last frame',history='none',queries=28,history_size=0,turn_guard=True,eval_at=200,
             move_points=26,route_classes=7,turn_weight=TURN_WEIGHT,max_turn_chunk=6,max_move_chunk=4)
    ck=work/'resume.pt'
    if rank==0:
        print('CONFIG',json.dumps(cfg),flush=True)
        if (work/'config.json').exists() and json.loads((work/'config.json').read_bytes())!=cfg:
            raise ValueError('Config mismatch')
        write(work/'config.json',cfg)
        (work/'published').mkdir(exist_ok=True)
    dist.barrier()
    start=0
    if ck.exists():
        state=torch.load(ck,map_location='cpu',mmap=True,weights_only=True)
        if state['config']!=cfg:raise ValueError('checkpoint mismatch')
        start=state['update']
        assert state['seen']==min(start*GLOBAL,N)
    if start>=args.until:return
    proc=AutoProcessor.from_pretrained(args.model,local_files_only=True)
    base=AutoModel.from_pretrained(args.model,dtype=torch.bfloat16,local_files_only=True)
    net=Model(base.cuda()).cuda().train()
    params=[p for p in net.parameters() if p.requires_grad]
    count=sum(p.numel() for p in params)
    if rank==0:print('TRAINABLE',count,'LoRA modules',len(net.targets),flush=True)
    assert count==TRAINABLE
    opt=torch.optim.AdamW(params,lr=6e-5,weight_decay=.01)
    if start:
        net.restore(state['model'])
        opt.load_state_dict(state['optimizer'])
        del state
    ddp=DistributedDataParallel(net,device_ids=[local],broadcast_buffers=False,gradient_as_bucket_view=True)
    if rank==0 and (work/'metrics.jsonl').exists():
        path=work/'metrics.jsonl'
        prior=path.read_bytes().splitlines()[:start]
        assert len(prior)==start and all(json.loads(row)['step']==k for k,row in enumerate(prior,1))
        backup=work/('metrics-before-restart-%d.jsonl'%time.time_ns())
        backup.write_bytes(path.read_bytes())
        path.write_bytes(b''.join(r+b'\n' for r in prior))
    dist.barrier()
    frames=Frames(ds,proc,batches[0,0])
    local_ids=batches[start:args.until,rank::WORLD]
    assert local_ids.shape==(args.until-start,MICRO)
    loader=DataLoader(frames,batch_sampler=local_ids,collate_fn=frames.batch,num_workers=args.workers,
                      pin_memory=True,multiprocessing_context='fork',prefetch_factor=1)
    last=time.monotonic()
    for step,(x,y) in enumerate(loader,start+1):
        if not np.array_equal(y.pop('ids').numpy(),batches[step-1,rank::WORLD]):raise RuntimeError('dataloader order changed')
        x={k:v.cuda(non_blocking=True) for k,v in x.items()}
        y={k:v.cuda(non_blocking=True) for k,v in y.items()}
        counts=torch.cat((denominators(y),y['heat'].new_tensor([len(y['stop'])])))
        dist.all_reduce(counts)
        real=min(GLOBAL,N-(step-1)*GLOBAL)
        assert int(counts[2])==real and int(counts[3])==GLOBAL and len(y['stop'])==MICRO
        lr=learning_rate(step)
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True)
        outputs=ddp(x)
        means=loss_sums(outputs,y)/counts[:3].clamp_min(1)
        loss=WORLD*means.sum()
        loss.backward()
        if step==1:
            grads=[p.grad.norm().item() for p in (net.head.stop_query,net.head.stop_head.weight,net.head.hm_head.weight,
                net.head.cell_embed.weight,net.input_projection.weight,
                net.head.turn_query,net.head.turn_head.weight)]
            assert all(math.isfinite(u) and u>0 for u in grads)
            if rank==0:print('GRADIENTS stop_query stop heat ID projection turn_query turn',grads,flush=True)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            positive=y['stop'].bool()&y['real']
            pred=(outputs[2]>=0)&y['real']
            peak=outputs[0].argmax(1)
            selected=outputs[1].argmax(1)
            truth=y['route']
            turn=(truth>0)&y['real']
            move=(truth==0)&y['real']
            back=move&y['previous_turn']
            metrics=[positive,pred,positive&pred,(peak==y['heat'].argmax(1))&y['hm'],(peak==0)&y['hm'],
                     turn,turn&(selected>0),turn&(selected==truth),move&(selected>0),back,back&(selected==0),
                     turn&y['previous_turn']]
            by_expert=expert_counts(y,peak,selected,pred)
            values=torch.cat((means.detach(),torch.stack([m.sum() for m in metrics]),by_expert.flatten()))
            dist.all_reduce(values)
            if not torch.isfinite(values).all():raise FloatingPointError('nonfinite loss')
        if rank==0:
            h,t,s,pos,pr,tp,match,straight,turns,det,exact,fp,back,returned,repeat=values[:15].tolist()
            rec=dict(step=step,samples=min(GLOBAL*step,N),global_batch=int(counts[3]),actual_samples=real,
                 micro_per_gpu=len(y['stop']),ranks=dist.get_world_size(),accumulation=ACCUM,
                 heat_valid=int(counts[0])//26,stop_valid=int(counts[2]),lr=lr,loss=h+t+s,heat_loss=h,route_loss=t,stop_loss=s,
                 grad_norm=float(norm),positive=int(pos),predicted_stop=int(pr),true_positive=int(tp),
                 peak_match=int(match),expert=expert_report(values[15:]),pred_ffff=int(straight),turn_targets=int(turns),turn_detected=int(det),
                 turn_exact=int(exact),turn_false_positive=int(fp),turn_recall=det/turns if turns else None,
                 after_turn_move=int(back),after_turn_correct=int(returned),after_turn_move_acc=returned/back if back else None,
                 consecutive_turns=int(repeat),
                 max_allocated_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-last)
            with (work/'metrics.jsonl').open('a') as stream:print(json.dumps(rec,allow_nan=False),file=stream)
            if step<=10 or step%5==0 or step==args.until:print(json.dumps(rec),flush=True)
        if step==1 or step%20==0 or step==args.until:
            if rank==0:save(work,net,opt,step,cfg)
            dist.barrier()
        last=time.monotonic()
    if rank==0 and args.until==UPDATES:
        records=[json.loads(x) for x in (work/'metrics.jsonl').read_text().splitlines()]
        assert len(records)==UPDATES and sum(r['actual_samples'] for r in records)==N
        assert sum(r['heat_valid'] for r in records)==ds.heat_valid and sum(r['positive'] for r in records)==30752
        assert sum(r['expert']['all_moves']['n'] for r in records)==632374
        total=lambda k:sum(r[k] for r in records)
        assert total('turn_targets')==62340 and total('consecutive_turns')==8136
        assert total('after_turn_move')==62340-8136
        write(work/'COMPLETE.json',dict(update=UPDATES,samples=N,turn_recall=total('turn_detected')/62340,
             exact_turn_recall=total('turn_exact')/62340,return_move_acc=total('after_turn_correct')/total('after_turn_move')))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['model','work','data']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--until',type=int,choices=[200,UPDATES],required=True)
    args=p.parse_args()
    try:run(args)
    finally:
        if dist.is_initialized():dist.destroy_process_group()
