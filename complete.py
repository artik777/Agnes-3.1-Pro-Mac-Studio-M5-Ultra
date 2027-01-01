"""Thin raw-text CLI around native greedy decoding. No inference in Python."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from tokenizers import Tokenizer


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('prompt')
    cli.add_argument('--weights',type=Path,default=Path('mlx-e8-n8-37995d60'))
    cli.add_argument('--limit',type=int,default=32)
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
    ids = tokenizer.encode(args.prompt,add_special_tokens=False).ids
    if not ids or args.limit<1 or len(ids)+args.limit-1>2048:
        cli.error('Use a nonempty prompt, positive limit and at most 2048 input steps')
    if args.ids_only:
        print(*ids)
        return
    if not (args.weights/'archive.json').is_file():
        cli.error('Incomplete archive; wait for packing to finish')
    result = subprocess.check_output(['build/agnes_metal',str(args.weights),'generate',
                                      str(args.limit),*map(str,ids)],text=True)
    print(tokenizer.decode([int(t) for t in result.split()],skip_special_tokens=True))


if __name__=='__main__':
    main()
