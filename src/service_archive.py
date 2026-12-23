"""Check and read the multipart LUCJ and FCIDUMP streams of Zenodo 24156730."""
import argparse
import bz2
from contextlib import ExitStack
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / 'data' / 'sqd'
OLD = ['sample','confirmation','holdout','blind','replication','timing','trigger','external',
       'prospective','finalcheck','trial11','trial12','trial13']


def members(stem, count):
    metadata = {item['key']: item for item in json.loads((DATA/'record.json').read_text(encoding='utf8'))['files']}
    paths = [DATA/f'{stem}.tar.bz2.part{i:03}' for i in range(count)]
    def open_part(number):
        path = paths[number]
        with path.open('rb') as stream:
            checksum = file_digest(stream, 'md5').hexdigest()
        if 'md5:'+checksum != metadata[path.name]['checksum']:
            raise ValueError(path.name)
        return stack.enter_context(path.open('rb'))

    class Parts:
        volume = 0
        def read(self, size):
            data = self.source.read(size)
            if not data and self.volume+1 < len(paths):
                self.volume += 1
                self.source = open_part(self.volume)
                data = self.source.read(size)
            return data

    stack = ExitStack()
    parts = Parts()
    try:
        parts.source = open_part(0)
        with bz2.open(parts,'rb') as data, tarfile.open(fileobj=data, mode='r|', bufsize=512) as archive:
            for entry in archive:
                if not entry.isfile():
                    continue
                key = int(re.match(r'\d+', Path(entry.name).name)[0])
                yield key, archive, entry, parts
    finally:
        stack.close()


def extract(pilot):
    directory = DATA/'lucj'
    meta = pd.read_csv(DATA/'molecules_info.csv').set_index('ID')
    previous = pd.concat([pd.read_csv(directory/(name+'.csv')) for name in OLD]).molecule.to_list()
    seen = set()
    rows = []
    for key, archive, entry, parts in members('lucj', 1 if pilot else 25):
        prior = len(seen) < len(previous)
        if prior:
            assert previous[len(seen)] == key
            if not pilot and (directory/f'{key}.npz').exists():
                seen.add(key)
                continue
        assert key not in seen
        source = archive.extractfile(entry).read()
        ne, no = map(int, re.findall(r'\d+', meta.loc[key, 'Active space']))
        with np.load(BytesIO(source), allow_pickle=False) as z:
            raw = z['bitstrings'].view(np.uint32).reshape(-1,2,no)
            assert raw.min() >= 48 and raw.max() <= 49
            bits = raw == 49
            hits = z['count']
        assert len(hits) == len(bits) and hits.min()>0 and hits.sum()==1500000
        keep = (bits.sum(axis=2)*2 == ne).all(axis=1)
        bits = bits.reshape(-1,2*no)[keep]
        hits = hits[keep]
        assert len(hits)==len(np.unique(np.packbits(bits,axis=1),axis=0))
        dest = directory/f'{key}.npz'
        if dest.exists():
            with np.load(dest, allow_pickle=False) as original:
                np.testing.assert_array_equal(original['counts'], hits)
                np.testing.assert_array_equal(original['bits'], bits)
        else:
            with dest.with_suffix('.part').open('wb') as stream:
                np.savez_compressed(stream, bits=bits, counts=hits)
            dest.with_suffix('.part').replace(dest)
        if not prior or pilot:
            rows.append(dict(molecule=key, split='extension', ne=ne, no=no, unique=len(hits),
                             valid=hits.sum(), n=1500000))
        seen.add(key)
        if len(rows) and len(rows)%50==0:
            print('Complete records',len(seen),flush=True)
        if pilot and len(rows) == 3:
            break
    if not pilot:
        assert set(previous) < seen and len(rows)==359 and len(seen)==760
        frame = pd.DataFrame(rows)
        frame.to_csv(directory/'all_new.part',index=False)
        (directory/'all_new.part').replace(directory/'all_new.csv')
    print('Complete new or verified pilot records', len(rows))


def integrals(pilot):
    out = DATA/'fcidump'
    out.mkdir(exist_ok=True)
    count = 0
    for key, archive, entry, parts in members('fcidump', 1 if pilot else 4):
        target = out/f'{key}.fcidump'
        data = archive.extractfile(entry).read()
        assert len(data)==entry.size and b'NORB' in data[:100]
        target.with_suffix('.part').write_bytes(data)
        target.with_suffix('.part').replace(target)
        count += 1
        if pilot or count%100==0:
            print('Hamiltonians',count,flush=True)
        if pilot:
            return
    assert count == 760


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('kind', choices=['integrals','samples'])
    cli.add_argument('stage', choices=['pilot','full'])
    args = cli.parse_args()
    (integrals if args.kind == 'integrals' else extract)(args.stage=='pilot')
