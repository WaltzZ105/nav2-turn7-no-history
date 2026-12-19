"""The frozen Turn7 training data. Only instruction and RGB go to the model."""
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from actions import VERSION, BASE_SHA, ROOT, gate, lines, sha

N = 725466
MICRO, WORLD, ACCUM = 80, 4, 1
GLOBAL = MICRO * WORLD * ACCUM
UPDATES = (N + GLOBAL - 1) // GLOBAL
SEED = 20261027
ORDER = 'e676991833f30364e0ea0b5d6812634c6f4834d8714517952640c930b0a57016'
BASE = 'faea086da0b05b3f214b1a08764be455ce1ed41770f8159b4123ca0f75227d90'
OVERLAY = '179c4d9d9333d25e4d46a9fa409204ad3a3c9226b5eda521bd73309a542af33f'
STATS = 'bbd0b6db8e32e1deb37ad62474c6b08e136cc7aec40422ddf9772aceab587a06'


def plan():
    import hashlib
    order = np.random.Generator(np.random.PCG64(SEED)).permutation(N).astype('<i4')
    digest = hashlib.sha256(order.tobytes()).hexdigest()
    if digest != ORDER:
        raise RuntimeError('Sample order differs from the full-history run')
    b = np.full(UPDATES * GLOBAL, -1, dtype=np.int32)
    b[:N] = order
    return b.reshape(UPDATES, GLOBAL), digest


class Dataset:
    def __init__(self, folder, verify_rgb=False):
        if not __debug__:
            raise RuntimeError('Keep checks enabled')
        base = Path(folder).resolve()
        self.root = root = base / 'a800_data'
        gold = base / 'local_gold'
        self.manifest = sha(root / 'READY.json')
        self.overlay_sha256 = sha(gold / 'targets.npz')
        if (self.manifest, self.overlay_sha256, sha(gold/'stats.json')) != (BASE, OVERLAY, STATS):
            raise ValueError('Expected the frozen Turn7 local-spacing release')
        self.meta = meta = json.loads((root/'READY.json').read_bytes())
        stats = json.loads((gold/'stats.json').read_bytes())
        assert meta['base'] == BASE_SHA and meta['version'] == VERSION and meta['hfov'] == 90
        assert sha(ROOT/'actions.json') == meta['actions'] == stats['actions']
        assert stats['base'] == BASE and stats['overlay'] == OVERLAY
        self.label_version = stats['version'] + '_local'
        self.heat_valid = stats['move']['valid']
        for name, digest in meta['index'].items():
            if sha(root/name) != digest:
                raise ValueError('Invalid training index '+name)
        self.pixels = np.load(root/'pixel_index.npy', mmap_mode='r')
        self.groups = lines(root/'groups.gz')
        self.instructions = lines(root/'instructions.jsonl.gz')
        self.frames = np.load(root/'frames7.npy', mmap_mode='r')
        self.index = np.load(root/'rows.npy', mmap_mode='r')
        self.start = np.cumsum([0] + [len(g['raw']) for g in self.groups])
        assert self.pixels.shape == (284938, 4) and self.index.shape == (N, 2)
        assert len(self.groups) == 12134 and len(self.instructions) == 30752
        assert self.start[-1] == len(self.frames) == len(self.pixels)
        with np.load(gold/'targets.npz', allow_pickle=False) as z:
            self.hot, self.valid = z['hot'], z['valid']
            ids = z['source_id']
        assert self.hot.shape == (len(ids), 26) and self.hot.dtype == np.uint8
        assert self.valid.dtype == bool and np.array_equal(ids, self.frames['target'])
        assert np.array_equal(self.hot.sum(1), self.valid)
        assert np.array_equal(self.hot[self.valid].argmax(1), ids[self.valid])
        assert len(meta['local_rgb']) == 102
        for name, digest in meta['local_rgb'].items():
            f = root/'rgb'/name
            if not f.is_file() or (verify_rgb and sha(f) != digest):
                raise ValueError('Missing or invalid image shard '+name)

    def __len__(self):
        return len(self.index)

    def get(self, n, image=True):
        if not 0 <= n < len(self):
            raise IndexError(n)
        e, k = map(int, self.index[n])
        obj = self.instructions[e]
        shard = obj['shard']
        group = self.groups[shard]
        j = int(self.start[shard])+k
        source = self.frames[j]
        cid = int(source['target'])
        stop = k == len(group['ids'])
        assert source['route'] == shard and source['tick'] == group['raw'][k]
        assert cid == (-1 if stop else group['ids'][k])
        # Both flags are for metrics only. No sequence, timestamp or history length
        # is passed to the processor, backbone, decoder or objective.
        prev = k > 0 and group['ids'][k-1] >= 26
        row = dict(instruction=obj['instruction'], episode=obj['episode'],
                   expert=cid, route=-1 if stop else gate(cid), stop=int(stop),
                   heat=self.hot[j].astype(np.float32), heat_mask=bool(self.valid[j]),
                   previous_turn=prev, suppress_turn=prev and k > 1 and group['ids'][k-2] >= 26)
        if image:
            part, offset, size, _ = map(int, self.pixels[j])
            path = self.root/'rgb'/f'{part:03d}.bin'
            with path.open('rb') as f:
                f.seek(offset)
                buf = f.read(size)
            if len(buf) != size:
                raise IOError(path)
            with Image.open(io.BytesIO(buf)) as im:
                if im.size != (640,480) or im.format != 'JPEG':
                    raise ValueError('Unexpected RGB frame')
                row['rgb'] = np.asarray(im.convert('RGB'))
        return row

    def __getitem__(self, n):
        return self.get(n)
