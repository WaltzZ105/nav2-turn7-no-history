"""Evaluate published Turn7 snapshots between the launcher's first and final evaluations."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from actions import ROOT, sha
from eval128 import PANEL_SHA, score

INTERVAL = 200
POLL = 15
MIN_FREE_MIB = 24 * 1024  # Inference is capped at 13 GiB. Leave room for Habitat and training.


def targets(total):
    return [*range(INTERVAL, total, INTERVAL), total]


def log(*args):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), *args, flush=True)


def read(path):
    return json.loads(path.read_bytes())


def launcher_alive(work, pid):
    try:
        os.kill(pid, 0)
        return (work/'run.pid').read_text().strip() == str(pid)
    except (ProcessLookupError, FileNotFoundError):
        return False


def free_mib():
    lines = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
                                    '--format=csv,noheader,nounits'], text=True).splitlines()
    if len(lines) != 4:
        raise RuntimeError('Expected four A800 GPUs')
    return min(map(int, lines))


def validate(work, panel, step):
    out = work/f'eval-{step}'
    summary = read(out/'summary.json')
    if (read(out/'panel.json') != panel or summary.get('panel_source_sha256') != PANEL_SHA
            or summary != score(out, panel, step)):
        raise ValueError(f'Unverified eval-{step}')
    return summary


def check_metrics(work, cfg, step):
    # Publication uses rename after torch.save. Read only the already committed rows.
    with (work/'metrics.jsonl').open() as stream:
        for i in range(1, step + 1):
            row = json.loads(next(stream))
            if (row['step'] != i or row['global_batch'] != cfg['global_batch']
                    or row['micro_per_gpu'] * row['ranks'] * row['accumulation'] != row['global_batch']
                    or row['actual_samples'] != min(cfg['global_batch'], cfg['samples']-(i-1)*cfg['global_batch'])
                    or row['expert']['active']['n'] != row['heat_valid']):
                raise ValueError(f'Unexpected training metrics at {i}')


def evaluate(work, step):
    ck = work/'published'/f'update-{step}.pt'
    args = [sys.executable, '-Bu', str(ROOT/'eval128.py'), '--checkpoint', str(ck),
            '--update', str(step), '--out', str(work/f'eval-{step}')]
    with (work/'logs'/f'eval{step}.log').open('a') as out:
        subprocess.run(args, cwd=work, env=dict(os.environ, WORKERS_PER_GPU='1'),
                       stdout=out, stderr=subprocess.STDOUT, check=True)


def run(work, mode):
    cfg = read(work/'config.json')
    steps = targets(cfg['steps'])
    if (steps[0] != cfg['eval_at'] or cfg['steps'] != 2268 or cfg['hfov'] != 90
            or sha(ROOT/'panel128.json') != PANEL_SHA or not __debug__):
        raise ValueError('Unexpected evaluation configuration')
    panel = read(ROOT/'panel128.json')
    check_metrics(work, cfg, steps[0])
    first = validate(work, panel, steps[0])
    log('Verified', steps[0], 'episodes', first['episodes'], 'schedule', steps)
    if mode == 'check':
        log('Free MiB per GPU (minimum)', free_mib())
        return
    pid = int((work/'run.pid').read_text())
    done = [steps[0]]
    status_path = work/'eval_schedule.json'
    previous = None

    def status(state, step, **detail):
        nonlocal previous
        msg = dict(state=state, step=step, completed=done, schedule=steps, final_by_launcher=steps[-1],
                   watcher_pid=os.getpid(), train_pid=pid, labels=cfg['labels'],
                   updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'), **detail)
        tmp = status_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(msg, indent=2))
        tmp.replace(status_path)
        if previous != (step, state):
            log(state, step, detail)
            previous = (step, state)

    for step in steps[1:-1]:
        ck = work/'published'/f'update-{step}.pt'
        out = work/f'eval-{step}'
        while not ck.is_file():
            if mode == 'drain' or not launcher_alive(work, pid) or (work/'COMPLETE.json').exists():
                status('missing_checkpoint', step)
                raise RuntimeError(f'Missing {ck}')
            status('waiting_for_checkpoint', step)
            time.sleep(POLL)
        check_metrics(work, cfg, step)
        attempts = 0
        while not out.exists():
            if mode == 'watch' and not launcher_alive(work, pid) and not (work/'COMPLETE.json').exists():
                status('training_stopped', step)
                raise RuntimeError('Training process stopped')
            try:
                free = free_mib()
                if free < MIN_FREE_MIB:
                    status('waiting_for_gpu_memory', step, free_mib=free)
                    time.sleep(POLL)
                    continue
                if read(work/'config.json') != cfg:
                    raise ValueError('Training configuration changed')
                status('evaluating', step, free_mib=free)
                evaluate(work, step)
                if not out.is_dir():
                    raise RuntimeError('Evaluation returned without publishing a result')
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                attempts += 1
                status('retry' if attempts < 4 else 'failed', step, error=str(exc), attempts=attempts)
                if attempts >= 4:
                    raise
                time.sleep(30 * attempts)
        result = validate(work, panel, step)
        done.append(step)
        status('verified', step, episodes=result['episodes'], successes=result['successes'], sr=result['sr'])
    status('intermediate_evaluations_complete', steps[-2])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('check','watch','drain'))
    args = parser.parse_args()
    work = Path.cwd()
    if work.parent != Path(__file__).resolve().parent/'runs':
        raise ValueError('Run from the experiment work directory')
    if args.mode == 'check':
        run(work, args.mode)
    else:
        with (work/'eval_schedule.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if args.mode=='watch' else 0))
            run(work, args.mode)
