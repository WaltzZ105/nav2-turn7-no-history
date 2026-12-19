"""Validate the HF snapshot and unpack the metadata next to the JPEG shards."""
import argparse
import json
import tarfile
from pathlib import Path
from actions import ROOT, sha

ARCHIVE = '5855a861a77ad44186745f645a9912df3160cf66e75c8f2f21464e53149c131f'


def unpack(data):
    archive = data/'metadata.tar'
    if sha(archive) != ARCHIVE:
        raise ValueError('Wrong or incomplete metadata.tar')
    expected = json.loads((ROOT/'contents.json').read_bytes())
    with tarfile.open(archive, mode='r:') as f:
        members = f.getmembers()
        assert len(members)==len(expected) and {m.name for m in members}==set(expected)
        for m in members:
            dest = data/m.name
            if not m.isfile() or m.name not in expected or not dest.resolve().is_relative_to(data):
                raise ValueError('Unexpected member')
            if dest.exists():
                if sha(dest)!=expected[m.name]:
                    raise FileExistsError(dest)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name+'.unpacking')
            with tmp.open('xb') as out:
                out.write(f.extractfile(m).read())
            if sha(tmp) != expected[m.name]:
                raise ValueError(m.name)
            tmp.replace(dest)
    print('Metadata verified',len(expected),'files')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    unpack(parser.parse_args().data.resolve())
