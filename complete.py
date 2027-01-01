"""Thin CLI around native greedy decoding. No inference in Python."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
from tokenizers import Tokenizer


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('prompt')
    cli.add_argument('--weights',type=Path,default=Path('mlx-e8-n8-fp16-37995d60'))
    cli.add_argument('--limit',type=int,default=64)
    cli.add_argument('--ctx',type=int,default=4096)
    cli.add_argument('--chat',action='store_true',help='wrap prompt in Agnes ChatML tags')
    cli.add_argument('--no-think',action='store_true',help='skip thinking block in --chat mode')
    cli.add_argument('--q8-dense',type=int,nargs='?',const=1,default=0,choices=(0,1,2,3),
                     help='0=BF16 dense, 1=Q8 G64 dense, 2=selective Q8, 3=RHT-64 Per-Channel W8A8 (fastest!)')
    cli.add_argument('--drafter',type=Path,default=None,help='optional DFlash-2 safetensors drafter')
    cli.add_argument('--ids-only',action='store_true')
    args = cli.parse_args()
    path = Path('build/tokenizer.json')
    if not path.exists():
        cli.error('Download the pinned tokenizer first; see README.md')
    sha = next(line.split()[0] for line in Path('SHA256SUMS').read_text().splitlines()
               if line.endswith('  tokenizer.json'))
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha:
            cli.error('Unexpected tokenizer revision')
    tokenizer = Tokenizer.from_file(str(path))
    text = args.prompt
    if args.chat:
        suffix = '<think>\n\n</think>\n\n' if args.no_think else '<think>\n'
        text = f'<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n{suffix}'
    ids = tokenizer.encode(text,add_special_tokens=False).ids
    if not ids or args.limit<1 or len(ids)+args.limit-1>args.ctx:
        cli.error('Use a nonempty prompt, positive limit and at most --ctx total steps')
    if args.ids_only:
        print(*ids)
        return
    if not (args.weights/'archive.json').is_file():
        cli.error('Incomplete archive; wait for packing to finish')
    env = dict(os.environ,AGNES_CTX=str(args.ctx),AGNES_Q8_DENSE=str(args.q8_dense))
    if args.drafter:
        env['AGNES_DRAFTER'] = str(args.drafter)
    t0 = time.monotonic()
    first = last = None
    tokens = []
    proc = subprocess.Popen(['build/agnes_metal',str(args.weights),'generate',
                             str(args.limit),*map(str,ids)],
                            stdout=subprocess.PIPE,text=True,env=env)
    prev_len = 0
    for line in proc.stdout:
        tok = int(line.strip())
        now = time.monotonic()
        if first is None:
            first = now
        last = now
        tokens.append(tok)
        decoded = tokenizer.decode(tokens,skip_special_tokens=True)
        sys.stdout.write(decoded[prev_len:])
        sys.stdout.flush()
        prev_len = len(decoded)
    rc = proc.wait()
    if rc:
        sys.exit(rc)
    gen_dt = (last - first) if first is not None and last is not None and len(tokens) > 1 else 0.0
    tps = (len(tokens) - 1) / gen_dt if gen_dt > 0 else 0.0
    print(f'\n\n[prompt={len(ids)} tok, generated={len(tokens)} tok, '
          f'load+prompt={(first or time.monotonic())-t0:.2f}s, decode={tps:.2f} tok/s]',file=sys.stderr)


if __name__=='__main__':
    main()
