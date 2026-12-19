"""HFOV90 Turn7 policy served to a single Habitat worker."""
import argparse
import base64
import io
import json
import socket
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from model import Model,CODES,decide


def serve(args):
    if args.gpu_budget_gib:
        free,total=torch.cuda.mem_get_info()
        budget=int(args.gpu_budget_gib*2**30)
        if free < budget + 3*2**30:
            raise RuntimeError("Insufficient headroom for the concurrent smoke test")
        torch.cuda.set_per_process_memory_fraction(budget/total)
    state = torch.load(args.checkpoint, mmap=True, map_location="cpu", weights_only=True)
    if state["update"] != args.update:
        raise ValueError("Unexpected evaluation checkpoint")
    processor=AutoProcessor.from_pretrained(args.model,local_files_only=True)
    backbone=AutoModel.from_pretrained(args.model,dtype=torch.bfloat16,local_files_only=True)
    net=Model(backbone)
    net.restore(state['model'])
    assert state["config"] == json.load(open("config.json"))
    assert state['config']['history']=='none' and state['config']['history_size']==0
    assert state['config']['hfov']==90 and state['config']['route_classes']==7
    print("Restored",state["update"],state['model']['policy'],flush=True)
    net.to(args.device)
    net.eval()
    del state
    listen(args,net,processor,decide)

def listen(args,net,processor,predict):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(args.socket)
        listener.settimeout(600)
        listener.listen(1)
        conn, _ = listener.accept()
        with conn, conn.makefile("rwb") as stream, torch.inference_mode():
            for line in stream:
                request = json.loads(line)
                if request.get("close"):
                    return
                if request.get("finish"):
                    continue
                rgb = Image.open(io.BytesIO(base64.b64decode(request["rgb"]))).convert("RGB")
                if set(request) != {'instruction','rgb'}:
                    raise ValueError('Expected only current RGB and instruction')
                ans=predict(net,processor,rgb,request['instruction'])
                assert (ans['chosen']=='S' and ans['peak'] is None) or ans['chosen']==CODES[ans['peak']]
                stream.write((json.dumps(ans,allow_nan=False)+"\n").encode())
                stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("checkpoint","model","socket"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--update", required=True, type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-budget-gib",type=float)
    serve(parser.parse_args())
