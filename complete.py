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
    cli.add_argument('--weights',type=Path,default=Path('mlx-e8-n8-37995d60'))
    cli.add_argument('--limit',type=int,default=64)
    cli.add_argument('--ctx',type=int,default=4096)
    cli.add_argument('--chat',action='store_true',help='wrap prompt in Agnes ChatML tags')
    cli.add_argument('--no-think',action='store_true',help='skip thinking block in --chat mode')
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
    env = dict(os.environ,AGNES_CTX=str(args.ctx))
    t0 = time.monotonic()
    first = None
    tokens = []
    proc = subprocess.Popen(['build/agnes_metal',str(args.weights),'generate',
                             str(args.limit),*map(str,ids)],
                            stdout=subprocess.PIPE,text=True,env=env)
    prev_len = 0
    for line in proc.stdout:
        tok = int(line.strip())
        if first is None:
            first = time.monotonic()
        tokens.append(tok)
        decoded = tokenizer.decode(tokens,skip_special_tokens=True)
        sys.stdout.write(decoded[prev_len:])
        sys.stdout.flush()
        prev_len = len(decoded)
    rc = proc.wait()
    if rc:
        sys.exit(rc)
    t1 = time.monotonic()
    gen_dt = (t1 - first) if first is not None and len(tokens) > 1 else 0.0
    tps = (len(tokens) - 1) / gen_dt if gen_dt > 0 else 0.0
    print(f'\n\n[prompt={len(ids)} tok, generated={len(tokens)} tok, '
          f'load+prompt={(first or t1)-t0:.2f}s, decode={tps:.2f} tok/s]',file=sys.stderr)


if __name__=='__main__':
    main()
