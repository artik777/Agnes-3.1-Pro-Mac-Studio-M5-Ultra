"""Compare warm greedy decode in one native worker per build; run from repo root."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess

from tokenizers import Tokenizer

PROMPTS = {
    'code': 'Write a complete Python implementation of an LRU cache with O(1) get and put using a doubly linked list.',
    'json': 'Output a valid JSON array of 6 European capitals with keys city, country, population_millions, and river. Output only JSON.',
    'prose': 'Explain the architectural differences between Gated DeltaNet and standard multi-head self-attention in clear, concise prose.',
    'cpp': 'Implement a C++20 function to merge sorted intervals. Include tests for empty and nested intervals.',
}


def run(worker, ids, limit):
    print('STREAM', limit, *ids, file=worker.stdin, flush=True)
    tokens = []
    for line in worker.stdout:
        fields = line.split()
        if fields[0] == 'TOK':
            tokens.append(int(fields[1]))
        elif fields[0] == 'DONE':
            if len(tokens) != int(fields[3]) or len(tokens) < 2:
                raise RuntimeError(f'Invalid generation: {line}')
            return tokens, float(fields[2])
        else:
            raise RuntimeError(line)
    raise RuntimeError('Worker exited before DONE')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', default='mlx-e8-n8-fp16-37995d60')
    parser.add_argument('--drafter', default='dflash2/model.safetensors')
    parser.add_argument('--plain', action='store_true')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--limit', type=int, default=192)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare', type=Path)
    parser.add_argument('--binary', default='build/agnes_metal')
    args = parser.parse_args()
    if args.rounds < 1 or args.limit < 2 or args.output.exists():
        parser.error('Use positive rounds, limit >= 2 and a new output file')
    ref = json.loads(args.compare.read_text()) if args.compare else None
    tokenizer = Tokenizer.from_file('build/tokenizer.json')
    results = {}
    for name, prompt in PROMPTS.items():
        text = f'<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        results[name] = dict(ids=ids, tps=[])
        if ref and ref[name]['ids'] != ids:
            raise ValueError(f'Prompt changed: {name}')
    env = dict(os.environ, AGNES_Q8_DENSE='1', AGNES_CTX='4096', AGNES_DF_BLK='8',
               AGNES_DRAFTER='' if args.plain else args.drafter)
    env.pop('AGNES_NO_PREFILL', None)
    env.pop('AGNES_PREFILL', None)
    cmd = [args.binary, args.weights, 'worker']
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as worker:
        if worker.stdout.readline().strip() != 'READY':
            raise RuntimeError('Worker failed to load')
        run(worker, results['code']['ids'], 32)
        for _ in range(args.rounds):
            for name, record in results.items():
                tokens, rate = run(worker, record['ids'], args.limit)
                if tokens != record.setdefault('tokens', tokens):
                    raise RuntimeError(f'Non-repeatable token IDs: {name}')
                record['tps'].append(rate)
        print('QUIT', file=worker.stdin, flush=True)
        if worker.wait():
            raise RuntimeError('Worker failed')
    args.output.write_text(json.dumps(results, indent=2))
    mismatches = []
    for name, record in results.items():
        speed = median(record['tps'])
        print(f"{name}: {len(record['tokens'])} tokens, median {speed:.2f} tok/s {record['tps']}")
        if ref:
            same = record['tokens'] == ref[name]['tokens']
            print(f"  vs {median(ref[name]['tps']):.2f} tok/s; identical tokens: {same}")
            if not same:
                mismatches.append(name)
    if mismatches:
        raise SystemExit(f'Token mismatch: {mismatches}')


if __name__ == '__main__':
    main()
