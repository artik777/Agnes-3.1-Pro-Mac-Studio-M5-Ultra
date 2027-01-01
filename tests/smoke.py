"""One-shot, bounded post-pack check. Does not start a server or download weights."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import fidelity


def wait_for_archive(base,pid,timeout):
    start = time.monotonic()
    marker = base/'archive.json'
    while not marker.is_file():
        if pid is None or time.monotonic()-start>=timeout:
            raise TimeoutError('No completed archive; run pack.py --build first')
        try:
            os.kill(pid,0)
        except ProcessLookupError:
            if marker.is_file():
                break
            raise RuntimeError('Packer stopped before archive.json was published') from None
        time.sleep(10)
    manifest = json.loads(marker.read_text())
    expected = json.loads(Path('model.safetensors.index.json').read_text())['weight_map']
    if manifest['revision']!=fidelity.REV or manifest['original_weight_map']!=expected:
        raise ValueError('Wrong archive/index revision')
    if not all((base/name).is_file() for name in set(expected.values())):
        raise FileNotFoundError('Incomplete packed archive')


def run(base,depth):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file('build/tokenizer.json')
    prompts = ['The capital of France is','The opposite of up is','The capital of France is']
    texts = [' '.join(map(str,tok.encode(s,add_special_tokens=False).ids)) for s in prompts]
    mode = ['eval'] if depth==56 else ['hidden',str(depth)]
    start = time.monotonic()
    data = subprocess.check_output(['build/agnes_metal',str(base),*mode],
                                   input=('\n'.join(texts)+'\n').encode(),timeout=600)
    elapsed = time.monotonic()-start
    y = np.frombuffer(data,dtype='<f4').reshape(3,fidelity.VOCAB if depth==56 else 10240)
    if not np.all(np.isfinite(y)) or np.array_equal(y[0],y[1]):
        raise ValueError('Non-finite or identical output for different prompts')
    np.testing.assert_array_equal(y[0],y[2])
    print(f'{depth} layers: finite distinct outputs; A/B/A reset parity OK; including load {elapsed:.2f}s')
    if depth==56:
        for text,logits in zip(prompts[:2],y[:2]):
            idx = int(logits.argmax())
            print('input:',repr(text),'top1:',idx,repr(tok.decode([idx],skip_special_tokens=False)))
        print('Smoke only; no BF16 agreement claim.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    cli.add_argument('--depth',type=int,choices=range(1,57),default=56)
    cli.add_argument('--wait-pid',type=int)
    cli.add_argument('--timeout',type=int,default=5400)
    args = cli.parse_args()
    if args.wait_pid is not None and args.wait_pid<=0:
        cli.error('Expected a positive packer PID')
    if args.depth==56:
        print('Checking for completed archive:',args.base,flush=True)
        wait_for_archive(args.base,args.wait_pid,args.timeout)
    run(args.base,args.depth)
