"""wsp_client: call the weight-space programming tools from your sandbox (standard library only).

Shell:   ./wsp <tool> [key=value ...] [--json '{...}'] [--wait SECONDS]
Python:  from wsp_client import call, wait
         r = call('evaluate', candidate='ab12cd34', sample={'<category>': 16}, wait=1200)

Values in key=value are parsed as JSON when possible (ids='["a","b"]', all=true), otherwise taken as text.
Model work runs as a queued JOB on the controller's GPU. A job keeps running even if this command is stopped;
collect it later with `./wsp result <job> --wait 600` or wait('<job>', 600). Run `./wsp help` for every tool.
"""
import json
import os
import pathlib
import sys
import time
import uuid

HERE = pathlib.Path(__file__).resolve().parent
RPC = HERE / 'tool_rpc'
JOB_TOOLS = ('forward', 'generate', 'resume', 'evaluate', 'validate')
DEFAULT_WAIT = 20


class ToolError(RuntimeError):
    pass


def _request(op, args, timeout=120):
    rid = uuid.uuid4().hex
    req_dir, resp_dir = RPC / 'requests', RPC / 'responses'
    req_dir.mkdir(parents=True, exist_ok=True)
    tmp = req_dir / f'.{rid}.tmp'
    tmp.write_text(json.dumps({'op': op, 'args': args}))
    os.replace(tmp, req_dir / f'{rid}.json')
    resp = resp_dir / f'{rid}.json'
    deadline = time.time() + timeout
    while time.time() < deadline:
        if resp.exists():
            try:
                out = json.loads(resp.read_text())
            except json.JSONDecodeError:
                time.sleep(0.2)
                continue
            try:
                resp.unlink()
            except OSError:
                pass
            return out
        time.sleep(0.2)
    raise ToolError(f'the controller did not answer within {timeout}s (it may be restarting); try again')


def wait(job, seconds=600):
    """Wait up to `seconds` for a job; returns its result dict when done, else its status dict."""
    status_file = HERE / 'jobs' / job / 'status.json'
    result_file = HERE / 'jobs' / job / 'result.json'
    deadline = time.time() + max(0, seconds)
    while True:
        st = {}
        if status_file.exists():
            try:
                st = json.loads(status_file.read_text())
            except json.JSONDecodeError:
                st = {}
        if st.get('status') == 'done' and result_file.exists():
            try:
                return {'job': job, 'status': 'done', 'result': json.loads(result_file.read_text())}
            except json.JSONDecodeError:
                pass
        if st.get('status') in ('failed', 'cancelled'):
            return st
        if time.time() >= deadline:
            return st or {'job': job, 'status': 'unknown (no status file yet)'}
        time.sleep(1.0)


def call(tool, wait=None, **args):
    """Call a tool. For job tools, waits up to `wait` seconds (default 20) and returns the result if it finished,
    otherwise the job id and status. Raises ToolError if the controller refused the call."""
    out = _request(tool, args)
    if not out.get('ok'):
        raise ToolError(out.get('error', 'refused'))
    if tool in JOB_TOOLS and out.get('job'):
        w = DEFAULT_WAIT if wait is None else wait
        if w > 0:
            done = globals()['wait'](out['job'], w)
            if done.get('status') in ('done', 'failed', 'cancelled'):
                return done
            out['note'] = (f'job still {done.get("status")} (progress {done.get("progress")}); collect it with '
                           f'./wsp result {out["job"]} --wait 600')
    return out


def _parse_cli(argv):
    if not argv or argv[0] in ('-h', '--help'):
        return 'help', {}, None
    tool, rest = argv[0], argv[1:]
    args, wait_s = {}, None
    i = 0
    while i < len(rest):
        a = rest[i]
        if a == '--wait':
            wait_s = float(rest[i + 1])
            i += 2
            continue
        if a == '--json':
            args.update(json.loads(rest[i + 1]))
            i += 2
            continue
        if a.startswith('@') and a.endswith('.json'):
            args.update(json.loads((pathlib.Path.cwd() / a[1:]).read_text()))
        elif '=' in a:
            k, v = a.split('=', 1)
            try:
                args[k] = json.loads(v)
            except json.JSONDecodeError:
                args[k] = v
        elif tool in ('result', 'cancel') and 'job' not in args:
            args['job'] = a
        else:
            raise SystemExit(f'cannot parse argument {a!r}; use key=value, --json \'{{...}}\' or @file.json')
        i += 1
    return tool, args, wait_s


def _short(obj, limit=6000):
    text = json.dumps(obj, indent=1, default=str)
    if len(text) > limit:
        text = text[:limit] + f'\n... (truncated; {len(text)} characters in total, read the result file instead)'
    return text


def main(argv):
    tool, args, wait_s = _parse_cli(argv)
    try:
        if tool == 'help':
            print(_request('help', {})['help'])
            return 0
        if tool == 'result':
            job = args.get('job')
            out = _request('result', {'job': job})
            if not out.get('ok'):
                raise ToolError(out.get('error'))
            if out['status'] in ('queued', 'running') and (wait_s or 0) > 0:
                out = wait(job, wait_s)
            elif out['status'] == 'done':
                out = wait(job, 0)
            print(_short(out))
            return 0
        out = call(tool, wait=wait_s, **args)
        print(_short(out))
        return 0
    except ToolError as exc:
        print('REFUSED: ' + str(exc))
        return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
