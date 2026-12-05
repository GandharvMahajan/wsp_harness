"""Run the model on another machine (for example a rented GPU) while the agent, its sandbox and the controller stay
local. The worker listens on 127.0.0.1 only; reach it through an SSH tunnel (ssh -L 18000:127.0.0.1:18000 host).

    python -m wsp_harness.remote serve MODEL_DIR [--port 18000] [--device cuda] [--dtype bfloat16]

RemoteEngine has the same methods as engine.LocalEngine. Delta and vector files are uploaded once, gzipped and keyed
by their SHA-256; every call is repeatable, so connection errors are retried with backoff.
"""
import base64
import gzip
import json
import pathlib
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .engine import LocalEngine, sha_file
from .task import Rejected

RETRY_WAITS = (5, 10, 20, 30, 60, 60)


class RemoteEngine:
    def __init__(self, url='http://127.0.0.1:18000', timeout=7200):
        import requests
        self.r, self.url, self.timeout = requests, url.rstrip('/'), timeout
        self.uploaded = set()

    def _retry(self, fn):
        errs = (self.r.exceptions.ConnectionError, self.r.exceptions.Timeout)
        for wait in RETRY_WAITS + (None,):
            try:
                return fn()
            except errs:
                if wait is None:
                    raise
                time.sleep(wait)

    def alive(self):
        try:
            return self.r.get(self.url + '/health', timeout=10).ok
        except Exception:  # noqa: BLE001
            return False

    def health(self):
        return self._retry(lambda: self.r.get(self.url + '/health', timeout=30).json())

    def _upload(self, path):
        if path is None:
            return None
        h = sha_file(path)
        if h not in self.uploaded:
            def go():
                if not self.r.get(f'{self.url}/has/{h}', timeout=30).json().get('has'):
                    x = self.r.put(f'{self.url}/file/{h}', params={'name': pathlib.Path(path).name},
                                   data=gzip.compress(pathlib.Path(path).read_bytes()), timeout=(10, 1800))
                    x.raise_for_status()
            self._retry(go)
            self.uploaded.add(h)
        return h

    def _post(self, ep, body):
        def go():
            x = self.r.post(self.url + ep, json=body, timeout=(10, self.timeout))
            out = x.json()
            if x.status_code == 422:
                raise Rejected(out.get('error'))
            if x.status_code != 200:
                raise RuntimeError(f'worker error: {out.get("error")}')
            return out
        return self._retry(go)

    def _body(self, item, system, req, delta_path, tag, files):
        return {'item': item, 'system': system, 'req': req, 'delta': self._upload(delta_path), 'tag': tag,
                'files': {rel: self._upload(p) for rel, p in files.items()}}

    @staticmethod
    def _files(out):
        return {k: base64.b64decode(v) for k, v in out.get('files', {}).items()}

    def answers(self, items, systems, delta_path, tag, max_new):
        return self._post('/answers', {'items': items, 'systems': systems, 'delta': self._upload(delta_path), 'tag': tag,
                                       'max_new': max_new})['answers']

    def forward(self, item, system, req, delta_path, tag, files):
        out = self._post('/forward', self._body(item, system, req, delta_path, tag, files))
        return out['summary'], self._files(out)

    def generate(self, item, system, req, delta_path, tag, files):
        out = self._post('/generate', self._body(item, system, req, delta_path, tag, files))
        return out['response'], out['summary'], self._files(out)

    def resume(self, item, system, req, delta_path, tag, files):
        out = self._post('/resume', self._body(item, system, req, delta_path, tag, files))
        return out['summary'], self._files(out)


def serve(model_dir, port=18000, store='worker-files', **target_kw):
    engine = LocalEngine(model_dir, **target_kw)
    store = pathlib.Path(store)
    store.mkdir(parents=True, exist_ok=True)
    gpu = threading.Lock()                      # one request touches the model at a time

    def path_of(h):
        if h is None:
            return None
        found = list((store / h).glob('*')) if (store / h).exists() else []
        if not found:
            raise Rejected(f'unknown file {h}')
        return found[0]

    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == '/health':
                return self._send(200, engine.health())
            if self.path.startswith('/has/'):
                return self._send(200, {'has': (store / self.path[5:]).exists()})
            self._send(404, {'error': 'not found'})

        def do_PUT(self):
            from urllib.parse import parse_qs, urlparse
            u = urlparse(self.path)
            h = u.path.rsplit('/', 1)[-1]
            name = pathlib.Path(parse_qs(u.query).get('name', ['file'])[0]).name
            data = gzip.decompress(self.rfile.read(int(self.headers['Content-Length'])))
            d = store / h
            d.mkdir(parents=True, exist_ok=True)
            (d / name).write_bytes(data)
            if sha_file(d / name) != h:
                (d / name).unlink()
                return self._send(400, {'error': 'hash mismatch'})
            self._send(200, {'ok': True})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            ep = self.path
            try:
                with gpu:
                    if ep == '/answers':
                        return self._send(200, {'answers': engine.answers(body['items'], body['systems'],
                                                                          path_of(body['delta']), body['tag'], body['max_new'])})
                    files = {rel: path_of(h) for rel, h in body['files'].items()}
                    args = (body['item'], body['system'], body['req'], path_of(body['delta']), body['tag'], files)
                    enc = lambda fs: {k: base64.b64encode(v).decode() for k, v in fs.items()}
                    if ep == '/forward':
                        s, fs = engine.forward(*args)
                        return self._send(200, {'summary': s, 'files': enc(fs)})
                    if ep == '/generate':
                        r, s, fs = engine.generate(*args)
                        return self._send(200, {'response': r, 'summary': s, 'files': enc(fs)})
                    if ep == '/resume':
                        s, fs = engine.resume(*args)
                        return self._send(200, {'summary': s, 'files': enc(fs)})
                self._send(404, {'error': 'unknown endpoint'})
            except Rejected as exc:
                self._send(422, {'error': str(exc)})
            except Exception as exc:  # noqa: BLE001 - reported to the controller
                self._send(500, {'error': f'{type(exc).__name__}: {exc}'})

    srv = ThreadingHTTPServer(('127.0.0.1', port), H)
    print(json.dumps({'listening': f'127.0.0.1:{port}', **engine.health()}), flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['serve'])
    ap.add_argument('model_dir')
    ap.add_argument('--port', type=int, default=18000)
    ap.add_argument('--device')
    ap.add_argument('--dtype', default='bfloat16')
    ap.add_argument('--store', default='worker-files')
    a = ap.parse_args(sys.argv[1:])
    serve(a.model_dir, a.port, a.store, device=a.device, dtype=a.dtype)
