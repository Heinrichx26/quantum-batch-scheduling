"""Google AI Quantum and Collaborators, Figshare 12597590.v2, optimal angles."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
import requests
from time import sleep

FOLDER = Path(__file__).resolve().parents[1]/'data'/'sycamore'
FILES = [('README-optimal-angles.md',23596004,2672,'17390465913d7a3a2b5dbc72c7ef5af4'),
         ('optimal-angles-slim.json',23596007,569011,'145cb441237947475531adfc89eb3118'),
         ('optimal-angles.pickl',23596028,1112958900,'16c75b7c27b8a3a7d659d21dd92f418d')]
SIZE = 16*1024**2


def chunk(job):
    number,bytes_total,offset = job
    end = min(offset+SIZE,bytes_total)-1
    part = FOLDER/f'{number}-{offset}.part'
    if part.is_file() and part.stat().st_size==end-offset+1:
        return part
    urls = [f'https://ndownloader.figshare.com/files/{number}',
            f'https://api.figshare.com/v2/file/download/{number}']
    for attempt in range(5):
        url = urls[attempt%2]
        try:
            headers = {'Range':f'bytes={offset}-{end}'} if bytes_total>SIZE else {}
            with requests.get(url,headers=headers,timeout=(12,45)) as rsp:
                rsp.raise_for_status()
                if headers and rsp.headers.get('Content-Range')!=f'bytes {offset}-{end}/{bytes_total}':
                    raise ValueError(rsp.headers.get('Content-Range'))
                if len(rsp.content)!=end-offset+1:
                    raise ValueError('Unexpected length')
                part.write_bytes(rsp.content)
                return part
        except (requests.RequestException,ValueError):
            if attempt==4:
                raise
            sleep(1+attempt)


def digest(filename):
    with filename.open('rb') as stream:
        return file_digest(stream,'md5').hexdigest()


def retrieve(item,pilot):
    name,number,length,checksum = item
    dest = FOLDER/name
    if dest.is_file() and digest(dest)==checksum:
        return
    if pilot and length>SIZE:
        sample = chunk((number,length,0))
        with sample.open('rb') as stream:
            assert stream.read(2)==bytes([128,4])
        print('sample',sample.stat().st_size,flush=True)
        return
    jobs = [(number,length,j) for j in range(0,length,SIZE)]
    with ThreadPoolExecutor(4) as pool:
        pieces = []
        for i,f in enumerate(pool.map(chunk,jobs),1):
            pieces.append(f)
            if i%10==0:
                print(i,len(jobs),flush=True)
    temp = dest.with_suffix('.partial')
    with temp.open('wb') as out:
        for piece in pieces:
            out.write(piece.read_bytes())
    if digest(temp)!=checksum:
        raise ValueError('Mismatch against Figshare digest')
    temp.replace(dest)
    for piece in pieces:
        piece.unlink()
    print(name,length,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('stage',choices=['pilot','full'])
    args = cli.parse_args()
    FOLDER.mkdir(exist_ok=True)
    for item in FILES:
        retrieve(item,args.stage=='pilot')
