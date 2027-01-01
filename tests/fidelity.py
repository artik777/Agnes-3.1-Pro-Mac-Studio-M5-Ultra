"""Frozen 32-prompt, last-position full-vocabulary Agnes comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REV = '37995d60ea48f31300f43421542dd8cf62be0f58'
VOCAB = 248320
KL_TARGET = 0.00038
INPUT_HASH = '704cc39762ea13dea9b0ebde4df725a0c1a3db5440111c9a09b3149db3f11266'


def inputs():
    from tokenizers import Tokenizer
    path = ROOT/'build/tokenizer.json'
    expected = next(s.split()[0] for s in (ROOT/'SHA256SUMS').read_text().splitlines()
                    if s.endswith('  tokenizer.json'))
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != expected:
            raise ValueError('Wrong tokenizer revision')
    tok = Tokenizer.from_file(str(path))
    cases = json.loads((HERE/'heldout.json').read_text())
    seqs = [tok.encode(text,add_special_tokens=False).ids for _,text in cases]
    if len(seqs)!=32 or len(set(map(tuple,seqs)))!=32 or not all(seqs) or len({d for d,_ in cases})!=10:
        raise ValueError('Expected 32 unique prompts in 10 domains')
    ids = np.full((32,max(map(len,seqs))),-1,dtype=np.int32)
    for i,seq in enumerate(seqs):
        ids[i,:len(seq)] = seq
    if hashlib.sha256(ids.astype('<i4').tobytes()).hexdigest()!=INPUT_HASH:
        raise ValueError('Frozen input IDs changed; check prompts and tokenizer')
    return ids


def load(path, ids, oracle):
    with np.load(path,allow_pickle=False) as data:
        variant = str(data['variant'].item())
        if data['revision'].item()!=REV or not variant or (variant=='BF16')!=oracle:
            raise ValueError('Expected matched source revision and BF16 vs candidate roles')
        actual = data['input_ids']
        if actual.dtype.kind!='i' or not np.array_equal(actual,ids):
            raise ValueError('Input token sequences or prompt order mismatch')
        logits = data['logits']
        if logits.shape!=(len(ids),VOCAB) or logits.dtype not in (np.float32,np.float64):
            raise ValueError('Expected one FP32 or FP64 full-vocabulary logit vector per prompt')
        return variant,logits


def score(reference, candidate):
    if reference.shape!=candidate.shape or reference.ndim!=2 or min(reference.shape)<1:
        raise ValueError('Expected matching non-empty logit matrices')
    def logp(x):
        row = np.asarray(x,dtype=np.float64)
        if not np.isfinite(row).all():
            raise ValueError('Non-finite logit')
        row = row-row.max()
        return row-np.log(np.exp(row).sum())
    rows = []
    for i,(p,q) in enumerate(zip(reference,candidate)):
        lp,lq = logp(p),logp(q)
        kl = float(np.sum(np.exp(lp)*(lp-lq)))
        if not np.isfinite(kl) or kl < -1e-12:
            raise ArithmeticError('Invalid KL')
        rows.append(dict(index=i,kl=max(0.,kl),oracle=int(np.argmax(p)),candidate=int(np.argmax(q))))
    mean = float(np.mean([r['kl'] for r in rows]))
    top1 = sum(r['oracle']==r['candidate'] for r in rows)
    return dict(mean_kl=mean, fidelity_pct=float(100*np.exp(-mean)), top1=top1,
                count=len(rows),max_kl=max(r['kl'] for r in rows),rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',type=Path,help='write padded int32 IDs to .npy without scoring')
    parser.add_argument('paths',nargs='*',type=Path,metavar='LOGITS.npz')
    args = parser.parse_args()
    ids = inputs()
    if args.export and not args.paths:
        np.save(args.export,ids)
        return 0
    if args.export or len(args.paths)!=2 or args.paths[0].samefile(args.paths[1]):
        parser.error('Supply two distinct dumps, BF16 first, or --export PATH alone')
    _,ref = load(args.paths[0],ids,True)
    variant,pred = load(args.paths[1],ids,False)
    report = score(ref,pred)
    passed = report['mean_kl']<=KL_TARGET and report['top1']==32
    report.update(variant=variant, revision=REV, passed=passed,
                  input_sha256=INPUT_HASH)
    print(json.dumps(report,indent=2,allow_nan=False))
    return 0 if passed else 1


if __name__=='__main__':
    sys.exit(main())
