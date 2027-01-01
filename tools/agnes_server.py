"""OpenAI-compatible HTTP/SSE server wrapping native `agnes_metal worker` (with C=1..32 dynamic micro-batching)."""
import argparse
import collections
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import uuid

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
STOP_IDS = {248044, 248046}


def format_chat(messages, enable_thinking=False):
    parts = []
    for m in messages:
        role = m.get('role', 'user')
        content = m.get('content', '')
        if isinstance(content, list):
            content = ''.join(c.get('text', '') for c in content if isinstance(c, dict))
        parts.append(f'<|im_start|>{role}\n{content.strip()}<|im_end|>\n')
    suffix = '<think>\n' if enable_thinking else '<think>\n\n</think>\n\n'
    parts.append('<|im_start|>assistant\n' + suffix)
    return ''.join(parts)


class PendingJob:
    __slots__ = ('ids', 'max_tokens', 'event', 'result', 'error')

    def __init__(self, ids, max_tokens):
        self.ids = ids
        self.max_tokens = int(max_tokens)
        self.event = threading.Event()
        self.result = None
        self.error = None


class Worker:
    def __init__(self, weights, tokenizer_path, ctx, q8_dense, drafter=None,
                 max_batch=1, batch_window_ms=15.0):
        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.max_batch = max(1, min(32, int(max_batch)))
        self.batch_window_s = max(0.0, float(batch_window_ms) / 1000.0)
        self.proc_lock = threading.Lock()
        env = dict(os.environ, AGNES_CTX=str(ctx), AGNES_Q8_DENSE=str(q8_dense))
        if drafter:
            env['AGNES_DRAFTER'] = str(drafter)
        self.proc = subprocess.Popen(
            [str(ROOT / 'build/agnes_metal'), str(weights), 'worker'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
            cwd=str(ROOT), env=env,
        )
        line = self.proc.stdout.readline().strip()
        if line != 'READY':
            raise RuntimeError(f'Worker failed to start: {line!r}')

        self.queue = collections.deque()
        self.cond = threading.Condition()
        self._stop = False
        self.stats_lock = threading.Lock()
        self.stats = {
            'total_requests': 0,
            'total_batches': 0,
            'last_batch_size': 0,
            'last_agg_tps': 0.0,
            'peak_agg_tps': 0.0,
        }
        self.thread = threading.Thread(target=self._dispatch_loop, daemon=True)
        self.thread.start()

    def _dispatch_loop(self):
        while not self._stop:
            with self.cond:
                while not self.queue and not self._stop:
                    self.cond.wait()
                if self._stop:
                    return
                if self.max_batch > 1 and self.batch_window_s > 0.0 and len(self.queue) < self.max_batch:
                    deadline = time.monotonic() + self.batch_window_s
                    while len(self.queue) < self.max_batch:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            break
                        self.cond.wait(timeout=rem)
                batch = []
                while self.queue and len(batch) < self.max_batch:
                    batch.append(self.queue.popleft())

            try:
                if len(batch) == 1:
                    self._run_single_nonstream(batch[0])
                else:
                    self._run_batch(batch)
            except Exception as ex:
                for job in batch:
                    job.error = ex
                    job.event.set()

    def _run_single_nonstream(self, job):
        with self.proc_lock:
            self.proc.stdin.write(f'STREAM {job.max_tokens} ' + ' '.join(map(str, job.ids)) + '\n')
            self.proc.stdin.flush()
            out_ids = []
            stats = {'prompt_tokens': len(job.ids), 'completion_tokens': 0, 'ttft_ms': 0.0, 'tps': 0.0, 'agg_tps': 0.0, 'batch_size': 1}
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError('Worker exited unexpectedly')
                line = line.strip()
                if line.startswith('TOK '):
                    tid = int(line[4:])
                    if tid not in STOP_IDS:
                        out_ids.append(tid)
                elif line.startswith('DONE '):
                    _, ttft, tps, gen = line.split()
                    stats.update(ttft_ms=float(ttft), tps=float(tps), agg_tps=float(tps), completion_tokens=int(gen))
                    break
                elif line.startswith('ERR '):
                    raise ValueError(line[4:])
        text = self.tok.decode(out_ids, skip_special_tokens=True)
        with self.stats_lock:
            self.stats['total_requests'] += 1
            self.stats['total_batches'] += 1
            self.stats['last_batch_size'] = 1
            self.stats['last_agg_tps'] = stats['tps']
            self.stats['peak_agg_tps'] = max(self.stats['peak_agg_tps'], stats['tps'])
        job.result = (text, stats)
        job.event.set()

    def _run_batch(self, batch):
        default_lim = max(j.max_tokens for j in batch)
        payload = ';'.join(f'{j.max_tokens}:' + ','.join(map(str, j.ids)) for j in batch)
        with self.proc_lock:
            self.proc.stdin.write(f'BATCH {default_lim} {payload}\n')
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError('Worker exited unexpectedly')
                line = line.strip()
                if line.startswith('BATCH_RESULT '):
                    parts = line.split(' ', 5)
                    c = int(parts[1])
                    prefill_ms = float(parts[2])
                    agg_tps = float(parts[3])
                    slot_tps = float(parts[4])
                    slot_csvs = parts[5].split(';') if len(parts) > 5 else [''] * c
                    break
                elif line.startswith('ERR '):
                    raise ValueError(line[4:])

        for s, job in enumerate(batch):
            raw_csv = slot_csvs[s] if s < len(slot_csvs) else ''
            raw_ids = [int(x) for x in raw_csv.split(',') if x]
            clean_ids = [tid for tid in raw_ids if tid not in STOP_IDS]
            text = self.tok.decode(clean_ids, skip_special_tokens=True)
            stats = {
                'prompt_tokens': len(job.ids),
                'completion_tokens': len(raw_ids),
                'ttft_ms': prefill_ms,
                'tps': slot_tps,
                'agg_tps': agg_tps,
                'batch_size': len(batch),
            }
            job.result = (text, stats)
            job.event.set()

        with self.stats_lock:
            self.stats['total_requests'] += len(batch)
            self.stats['total_batches'] += 1
            self.stats['last_batch_size'] = len(batch)
            self.stats['last_agg_tps'] = agg_tps
            self.stats['peak_agg_tps'] = max(self.stats['peak_agg_tps'], agg_tps)
        print(f'[agnes_server] BATCH C={len(batch)} prefill={prefill_ms:.1f}ms agg={agg_tps:.1f} tok/s (slot={slot_tps:.1f})', flush=True)

    def complete(self, prompt_text, max_tokens):
        ids = self.tok.encode(prompt_text, add_special_tokens=False).ids
        if not ids:
            raise ValueError('Empty prompt')
        job = PendingJob(ids, max_tokens)
        with self.cond:
            self.queue.append(job)
            self.cond.notify_all()
        job.event.wait()
        if job.error is not None:
            raise job.error
        return job.result

    def generate(self, prompt_text, max_tokens):
        ids = self.tok.encode(prompt_text, add_special_tokens=False).ids
        if not ids:
            raise ValueError('Empty prompt')
        with self.proc_lock:
            self.proc.stdin.write(f'STREAM {max_tokens} ' + ' '.join(map(str, ids)) + '\n')
            self.proc.stdin.flush()
            out_ids = []
            prev_len = 0
            stats = {'prompt_tokens': len(ids), 'completion_tokens': 0, 'ttft_ms': 0.0, 'tps': 0.0}
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError('Worker exited unexpectedly')
                line = line.strip()
                if line.startswith('TOK '):
                    tid = int(line[4:])
                    if tid in STOP_IDS:
                        continue
                    out_ids.append(tid)
                    decoded = self.tok.decode(out_ids, skip_special_tokens=True)
                    delta = decoded[prev_len:]
                    prev_len = len(decoded)
                    if delta:
                        yield ('delta', delta)
                elif line.startswith('DONE '):
                    _, ttft, tps, gen = line.split()
                    stats.update(ttft_ms=float(ttft), tps=float(tps), completion_tokens=int(gen))
                    yield ('done', stats)
                    return
                elif line.startswith('ERR '):
                    raise ValueError(line[4:])

    def close(self):
        self._stop = True
        with self.cond:
            self.cond.notify_all()
        try:
            self.proc.stdin.write('QUIT\n')
            self.proc.stdin.flush()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def make_handler(worker, model_name):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f'[agnes_server] {self.address_string()} {fmt % args}', flush=True)

        def send_json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/health':
                self.send_json(200, {'status': 'ok', 'model': model_name, 'max_batch': worker.max_batch})
            elif self.path == '/v1/stats':
                with worker.stats_lock:
                    self.send_json(200, dict(worker.stats))
            elif self.path == '/v1/models':
                self.send_json(200, {
                    'object': 'list',
                    'data': [{'id': model_name, 'object': 'model', 'owned_by': 'artik777'}],
                })
            else:
                self.send_json(404, {'error': 'not found'})

        def do_POST(self):
            if self.path != '/v1/chat/completions':
                self.send_json(404, {'error': 'not found'})
                return
            length = int(self.headers.get('Content-Length', 0))
            req = json.loads(self.rfile.read(length))
            messages = req.get('messages', [])
            max_tokens = int(req.get('max_tokens', 256))
            stream = bool(req.get('stream', False))
            think = bool(req.get('enable_thinking', False))
            prompt = format_chat(messages, enable_thinking=think)
            cid = 'chatcmpl-' + uuid.uuid4().hex[:12]
            created = int(time.time())
            try:
                if stream:
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.send_header('Cache-Control', 'no-cache')
                    self.end_headers()
                    for kind, payload in worker.generate(prompt, max_tokens):
                        if kind == 'delta':
                            chunk = {
                                'id': cid, 'object': 'chat.completion.chunk', 'created': created,
                                'model': model_name,
                                'choices': [{'index': 0, 'delta': {'content': payload}, 'finish_reason': None}],
                            }
                            self.wfile.write(f'data: {json.dumps(chunk)}\n\n'.encode())
                            self.wfile.flush()
                        else:
                            end = {
                                'id': cid, 'object': 'chat.completion.chunk', 'created': created,
                                'model': model_name,
                                'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}],
                                'usage': {
                                    'prompt_tokens': payload['prompt_tokens'],
                                    'completion_tokens': payload['completion_tokens'],
                                    'total_tokens': payload['prompt_tokens'] + payload['completion_tokens'],
                                },
                                'timings': {'ttft_ms': payload['ttft_ms'], 'decode_tps': payload['tps']},
                            }
                            self.wfile.write(f'data: {json.dumps(end)}\n\ndata: [DONE]\n\n'.encode())
                            self.wfile.flush()
                else:
                    text, stats = worker.complete(prompt, max_tokens)
                    self.send_json(200, {
                        'id': cid, 'object': 'chat.completion', 'created': created,
                        'model': model_name,
                        'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text},
                                     'finish_reason': 'stop'}],
                        'usage': {
                            'prompt_tokens': stats.get('prompt_tokens', 0),
                            'completion_tokens': stats.get('completion_tokens', 0),
                            'total_tokens': stats.get('prompt_tokens', 0) + stats.get('completion_tokens', 0),
                        },
                        'timings': {
                            'ttft_ms': stats.get('ttft_ms', 0.0),
                            'decode_tps': stats.get('tps', 0.0),
                            'agg_decode_tps': stats.get('agg_tps', 0.0),
                            'batch_size': stats.get('batch_size', 1),
                        },
                    })
            except Exception as ex:
                self.send_json(400, {'error': str(ex)})

    return Handler


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--host', default='127.0.0.1')
    cli.add_argument('--port', type=int, default=18891)
    cli.add_argument('--weights', type=Path, default=ROOT / 'mlx-e8-n8-fp16-37995d60')
    cli.add_argument('--tokenizer', type=Path, default=ROOT / 'build/tokenizer.json')
    cli.add_argument('--model-name', default='Agnes-3.1-Pro-DERISKED-E8-N8')
    cli.add_argument('--ctx', type=int, default=4096)
    cli.add_argument('--q8-dense', type=int, default=3, choices=(0, 1, 2, 3))
    cli.add_argument('--drafter', type=Path, default=None, help='optional DFlash-2 safetensors drafter')
    cli.add_argument('--max-batch', type=int, default=1, help='max concurrent non-streaming batch size (1..32)')
    cli.add_argument('--batch-window-ms', type=float, default=15.0, help='batch coalescing window in ms')
    args = cli.parse_args()
    t0 = time.monotonic()
    print(f'[agnes_server] Loading {args.weights} (ctx={args.ctx}, q8_dense={args.q8_dense}, drafter={args.drafter}, max_batch={args.max_batch}, window={args.batch_window_ms:.0f}ms)...', flush=True)
    worker = Worker(args.weights, args.tokenizer, args.ctx, args.q8_dense, args.drafter,
                    max_batch=args.max_batch, batch_window_ms=args.batch_window_ms)
    print(f'[agnes_server] Ready in {time.monotonic() - t0:.2f}s on http://{args.host}:{args.port}', flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(worker, args.model_name))
    def shutdown(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        worker.close()


if __name__ == '__main__':
    main()
