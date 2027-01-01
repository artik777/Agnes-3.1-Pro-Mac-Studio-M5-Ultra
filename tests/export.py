"""Export candidate logits with one model load, or verify cross-prompt state isolation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import fidelity


def run(base, mode, sequences, width, q8_dense=0):
    body = ''.join(' '.join(map(str,row))+'\n' for row in sequences)
    env = dict(os.environ, AGNES_Q8_DENSE=str(q8_dense))
    data = subprocess.check_output(['build/agnes_metal',str(base),*mode],input=body.encode(),env=env)
    result = np.frombuffer(data,dtype='<f4').reshape(len(sequences),width)
    if not np.isfinite(result).all():
        raise ValueError('Non-finite model output')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('--q8-dense',type=int,nargs='?',const=1,default=0,choices=(0,1,2,3))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check-reset',type=int,metavar='DEPTH')
    group.add_argument('--output',type=Path,metavar='CANDIDATE.npz')
    args = parser.parse_args()
    if args.check_reset is not None:
        a = [248044,42,100,101,42,12345,248044,1,7,111,2500,222]
        b = [37,42,9]
        y = run(args.base,['hidden',str(args.check_reset)],[a,b,a,b],10240,args.q8_dense)
        np.testing.assert_array_equal(y[:2],y[2:])
        if np.array_equal(y[0],y[1]):
            raise AssertionError('Distinct prompts returned identical hidden states')
        print('A/B/A/B: exact hidden vector parity after state resets')
        return
    manifest = json.loads((args.base/'archive.json').read_text())
    if manifest['revision']!=fidelity.REV or manifest['mode']!='affine':
        raise ValueError('Expected completed quantized archive at the pinned revision')
    ids = fidelity.inputs()
    logits = run(args.base,['eval'],[row[row>=0] for row in ids],fidelity.VOCAB,args.q8_dense)
    tag = args.base.resolve().name + (f'-q8m{args.q8_dense}' if args.q8_dense else '')
    with args.output.open('xb') as f:
        np.savez(f,revision=manifest['revision'],variant=tag,
                 input_ids=ids,logits=logits)


if __name__=='__main__':
    main()
