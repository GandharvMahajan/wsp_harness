"""File-RPC tool server: the agent's sandbox has no network, so tools are called through files.

The client (client.py, run as ./wsp inside the workspace) writes a JSON request into tool_rpc/requests/ and polls
tool_rpc/responses/. A dispatcher thread answers free tools at once. Model work (forward, generate, resume,
evaluate, validate) becomes a job: checked and reserved immediately, then run by one worker thread, first in first
out, with jobs/<job>/status.json and result.json written into the workspace. Jobs survive the end of a session and a
restart of this process (queued jobs are re-queued in order).

Request files are untrusted JSON.
"""
import json
import os
import queue
import threading
import time
import traceback

from . import briefing
from .controller import DIAG_OPS, GATED_OPS, JOB_OPS, write_json
from .task import Rejected


def fmt_pp(x):
    return '-' if x is None else f'{x:+.1f}'


class ToolServer:
    def __init__(self, ctrl, ws_put, log):
        self.ctrl, self.put, self.log = ctrl, ws_put, log
        self.ws = ctrl.ws
        self.req_dir = self.ws / 'tool_rpc' / 'requests'
        self.resp_dir = self.ws / 'tool_rpc' / 'responses'
        for d in (self.req_dir, self.resp_dir, self.ws / 'jobs'):
            d.mkdir(parents=True, exist_ok=True)
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.busy = threading.Event()
        self.threads = [threading.Thread(target=self.dispatch_loop, daemon=True, name='wsp-dispatch'),
                        threading.Thread(target=self.worker_loop, daemon=True, name='wsp-worker')]
        for jid, j in sorted(ctrl.state['jobs'].items()):    # jobs left by an interrupted process
            if j['status'] in ('queued', 'running'):
                j['status'] = 'queued'
                self.q.put(jid)

    def start(self):
        for t in self.threads:
            t.start()

    def shutdown(self):
        self.stop.set()
        self.q.put(None)
        for t in self.threads:
            t.join(timeout=7200)

    def idle(self):
        return self.q.empty() and not self.busy.is_set()

    # ------------------------------------------------------------------ files
    def respond(self, rid, obj):
        tmp = self.resp_dir / f'.{rid}.tmp'
        tmp.write_text(json.dumps(obj, indent=1, default=str))
        os.replace(tmp, self.resp_dir / f'{rid}.json')

    def job_status(self, jid):
        j = self.ctrl.state['jobs'][jid]
        d = self.ws / 'jobs' / jid
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / '.status.tmp'
        tmp.write_text(json.dumps({k: j[k] for k in ('job', 'op', 'status', 'submitted_at', 'started_at', 'finished_at',
                                                       'progress', 'error', 'units_reserved', 'units_charged') if k in j},
                                  indent=1, default=str))
        os.replace(tmp, d / 'status.json')

    # ------------------------------------------------------------------ dispatcher
    def dispatch_loop(self):
        while not self.stop.is_set():
            try:
                self.dispatch_once()
            except Exception:  # noqa: BLE001 - the dispatcher must survive; logged for the operator
                self.log('dispatch_error', error=traceback.format_exc()[-1500:])
            time.sleep(0.3)

    def dispatch_once(self):
        try:
            files = sorted(self.req_dir.glob('*.json'), key=lambda p: p.stat().st_mtime)
        except FileNotFoundError:
            files = []
        for f in files:
            rid = f.stem
            try:
                req = json.loads(f.read_text())
            except (json.JSONDecodeError, OSError):
                if time.time() - f.stat().st_mtime > 5:
                    self.respond(rid, {'ok': False, 'error': 'request file is not valid JSON'})
                    f.unlink(missing_ok=True)
                continue
            f.unlink(missing_ok=True)
            c = self.ctrl
            try:
                resp = {'ok': True, **self.handle(req)}
            except Rejected as exc:
                resp = {'ok': False, 'error': str(exc)}
                with c.lock:
                    c.state['rejected_calls'].append({'op': req.get('op'), 'error': str(exc)[:600], 'at': time.time(),
                                                      'session': c.state['sessions']})
            except Exception as exc:  # noqa: BLE001 - reported to the caller, logged for the operator
                resp = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
                self.log('tool_error', op=req.get('op'), error=traceback.format_exc()[-1500:])
            with c.lock:
                c.state['tool_calls'] += 1
                c.save()
            self.respond(rid, resp)
            with (c.run / 'tool-calls.jsonl').open('a') as lf:
                lf.write(json.dumps({'at': time.time(), 'session': c.state['sessions'], 'request': req, 'ok': resp['ok'],
                                     'error': resp.get('error'), 'job': resp.get('job')}, default=str)[:20000] + '\n')

    def handle(self, req):
        c = self.ctrl
        op = req.get('op')
        args = req.get('args') or {}
        if not isinstance(args, dict):
            raise Rejected('args must be a JSON object')
        if op in GATED_OPS:
            if c.ended():
                raise Rejected('the search has ended (you submitted or declined); only read-only tools remain')
            c.check_audit()
        if op in JOB_OPS + ('save',) and c.state.get('final_choice'):
            raise Rejected('the budget or the time limit is used up: only the free tools, submit and decline remain')
        if op == 'help':
            return {'help': briefing.tools_text(c)}
        if op == 'status':
            return self.status()
        if op == 'save':
            if not args.get('file'):
                raise Rejected('save: give "file" (a .safetensors delta in your workspace) and optionally "note"')
            return c.save_delta(args['file'], args.get('note', ''))
        if op == 'candidates':
            return {'candidates': self.candidates_table(args.get('full', False))}
        if op == 'profile':
            cand = c.resolve_candidate(args)
            return {'candidate': cand, 'search_profile': c.search_profile(cand, c.system_of(args)),
                    'validation': (c.state['validation_probes'].get(cand) or {}).get('result')}
        if op == 'compare':
            hs = [c.resolve_candidate({'candidate': h}) for h in args.get('candidates') or []]
            if not hs:
                raise Rejected('compare: give "candidates": [hash, ...]')
            return {'comparison': [self.compare_row(h) for h in hs]}
        if op in JOB_OPS:
            return self.submit_job(op, args)
        if op == 'jobs':
            return {'jobs': [{k: j.get(k) for k in ('job', 'op', 'status', 'progress', 'units_charged', 'error')}
                             for j in list(c.state['jobs'].values())[-int(args.get('last', 30)):]]}
        if op == 'result':
            jid = str(args.get('job', ''))
            if jid not in c.state['jobs']:
                raise Rejected(f'unknown job "{jid}"')
            j = c.state['jobs'][jid]
            out = {'job': jid, 'status': j['status'], 'progress': j.get('progress'), 'error': j.get('error')}
            if j['status'] == 'done':
                out['result_file'] = f'jobs/{jid}/result.json'
            return out
        if op == 'cancel':
            jid = str(args.get('job', ''))
            j = c.state['jobs'].get(jid)
            if not j or j['status'] != 'queued':
                raise Rejected('only queued jobs can be cancelled')
            with c.lock:
                j['status'] = 'cancelled'
            c.release(jid)
            self.job_status(jid)
            return {'job': jid, 'status': 'cancelled'}
        if op in ('submit', 'decline'):
            if c.ended():
                raise Rejected('the search has already ended')
            if not c.submit_open():
                raise Rejected('submit: the search runs until the budget or the time limit is (almost) used up; '
                               '`./wsp status` shows submit_and_decline_open')
            return self.submit(args) if op == 'submit' else self.decline(args)
        raise Rejected(f'unknown tool "{op}"; run ./wsp help')

    def submit(self, args):
        c = self.ctrl
        primary = c.resolve_candidate({'candidate': args.get('primary', '')})
        secondary = [c.resolve_candidate({'candidate': h}) for h in (args.get('secondary') or [])]
        if len(secondary) > 2 or len(set([primary] + secondary)) != 1 + len(secondary):
            raise Rejected('submit: at most 2 distinct secondary candidates, different from the primary')
        rationale = str(args.get('rationale', '')).strip()
        if not rationale:
            raise Rejected('submit: give "rationale" (why this candidate) and "accepted_tradeoffs" (which regressions, if '
                           'any, you accept and why; "none" is fine)')
        with c.lock:
            c.state['submission'] = {'primary': primary, 'secondary': secondary, 'rationale': rationale[:8000],
                                     'accepted_tradeoffs': str(args.get('accepted_tradeoffs', ''))[:8000],
                                     'at': time.time(), 'session': c.state['sessions'], 'units_used': c.state['units_used']}
        self.cancel_queued()
        return {'submitted': c.state['submission'], 'note': 'The search has ended. You may end this session now.'}

    def decline(self, args):
        c = self.ctrl
        reason = str(args.get('reason', '')).strip()
        if not reason:
            raise Rejected('decline: give "reason"')
        with c.lock:
            c.state['declined'] = {'reason': reason[:4000], 'at': time.time(), 'session': c.state['sessions']}
        self.cancel_queued()
        return {'declined': True, 'note': 'The search has ended without a candidate.'}

    def cancel_queued(self):
        c = self.ctrl
        with c.lock:
            for jid, j in c.state['jobs'].items():
                if j['status'] == 'queued':
                    j['status'] = 'cancelled'
                    c.release(jid)
                    self.job_status(jid)

    def submit_job(self, op, args):
        c = self.ctrl
        if op == 'evaluate':
            cand = c.resolve_candidate(args)
            ids, system = c.pick_prompts(args), c.system_of(args)
            units, payload = c.reserve_evaluate(cand, ids, system), {'candidate': cand, 'ids': ids, 'system': system}
        elif op == 'validate':
            cand = c.resolve_candidate(args)
            if cand == 'original':
                raise Rejected('validate: the original weights are the baseline (change 0 by definition)')
            units, payload = c.reserve_validate(cand), {'candidate': cand}
        else:
            reqs = args.get('requests')
            if reqs is None and (args.get('prompt_id') or args.get('prompt')):
                reqs = [dict(args)]
            units, payload = c.diag_reserve(op, reqs), {'requests': reqs}
        with c.lock:
            c.state['job_seq'] += 1
            jid = f'j{c.state["job_seq"]:04d}'
        c.reserve(jid, units)
        with c.lock:
            c.state['jobs'][jid] = {'job': jid, 'op': op, 'payload': payload, 'status': 'queued', 'submitted_at': time.time(),
                                    'session': c.state['sessions'], 'units_reserved': units, 'progress': None}
        self.job_status(jid)
        self.q.put(jid)
        ahead = sum(1 for j in c.state['jobs'].values() if j['status'] in ('queued', 'running')) - 1
        return {'job': jid, 'status': 'queued', 'units_reserved': units, 'jobs_ahead': ahead,
                'status_file': f'jobs/{jid}/status.json', 'result_file': f'jobs/{jid}/result.json'}

    # ------------------------------------------------------------------ worker
    def worker_loop(self):
        c = self.ctrl
        while True:
            jid = self.q.get()
            if jid is None:
                return
            j = c.state['jobs'].get(jid)
            if not j or j['status'] != 'queued':
                continue
            self.busy.set()
            with c.lock:
                j['status'], j['started_at'] = 'running', time.time()
            self.job_status(jid)
            before = c.state['units_used']

            def progress(done, total, jid=jid):
                with c.lock:
                    c.state['jobs'][jid]['progress'] = f'{done}/{total}'
                self.job_status(jid)
            try:
                p = j['payload']
                if j['op'] == 'evaluate':
                    result, md, folder = c.evaluate(jid, p['candidate'], p['ids'], p['system'], progress)
                    for name in ('responses.jsonl', 'grades.jsonl'):
                        self.put(f'jobs/{jid}/{name}', src=folder / name)
                    self.put(f'jobs/{jid}/summary.md', '\n'.join(md) + '\n')
                elif j['op'] == 'validate':
                    result = c.validate(jid, p['candidate'], progress)
                    self.put(f'jobs/{jid}/summary.md', '\n'.join(c.task.profile_md(
                        result['profile'], f'Validation: {p["candidate"][:16]} (hidden items; aggregates only)')) + '\n')
                else:
                    result = c.diagnostics(jid, j['op'], p['requests'], progress)
                    for r in result['results']:
                        d = c.run / 'diagnostics' / r['key']
                        for f in d.iterdir():
                            if not (self.ws / 'diagnostics' / r['key'] / f.name).exists():
                                self.put(f'diagnostics/{r["key"]}/{f.name}', src=f)
                write_json(c.run / 'jobs' / jid / 'result.json', result)
                self.put(f'jobs/{jid}/result.json', result)
                with c.lock:
                    j['status'] = 'done'
            except Rejected as exc:
                with c.lock:
                    j['status'], j['error'] = 'failed', str(exc)
            except Exception as exc:  # noqa: BLE001 - job failure reported to the agent and the operator
                with c.lock:
                    j['status'], j['error'] = 'failed', f'{type(exc).__name__}: {exc}'
                self.log('job_error', job=jid, error=traceback.format_exc()[-2000:])
            with c.lock:
                j['finished_at'] = time.time()
                j['units_charged'] = c.state['units_used'] - before
            c.release(jid)
            c.save()
            self.job_status(jid)
            self.busy.clear()
            self.refresh_status()

    # ------------------------------------------------------------------ views
    def brief(self, p):
        if p is None:
            return None
        m = self.ctrl.task.metrics[0]
        e = p['endpoints'].get(m) or {}
        return {'n_pairs': p['n_pairs'], 'metric': m, 'change_pp': e.get('change_pp'), 'ci95_pp': e.get('ci95_pp'),
                'candidate': e.get('candidate'), 'baseline': e.get('baseline'),
                'failing_point': p['failing_point'], 'failing_statistical': p['failing_statistical']}

    def compare_row(self, h):
        c = self.ctrl
        vp = (c.state['validation_probes'].get(h) or {}).get('result')
        return {'candidate': h, **(c.cand_brief(h) if h != 'original' else {}),
                'search': self.brief(c.search_profile(h)), 'validation': self.brief(vp['profile']) if vp else None}

    def candidates_table(self, full=False):
        c = self.ctrl
        if full:
            return [{'candidate': h, **c.cand_brief(h), 'search_profile': c.search_profile(h),
                     'validation': (c.state['validation_probes'].get(h) or {}).get('result')} for h in c.state['candidates']]
        return [self.compare_row(h) for h in c.state['candidates']]

    def status(self):
        c = self.ctrl
        st = c.state
        out = {'budget_units': st['budget'], 'used': st['units_used'], 'reserved_by_queued_jobs': sum(st['reserved'].values()),
               'remaining': c.remaining(), 'used_by_tool': st['units_by_op'], 'session': st['sessions'],
               'candidates': len(st['candidates']), 'evaluations': len(st['evaluations']),
               'validation_probes': len(st['validation_probes']),
               'jobs_queued_or_running': [j['job'] for j in st['jobs'].values() if j['status'] in ('queued', 'running')],
               'submit_and_decline_open': c.submit_open(), 'final_choice': st.get('final_choice'),
               'submission': st['submission'], 'declined': st['declined']}
        if c.hours is not None:
            left = c.hours_left()
            out['hours_left'] = None if left is None else round(left, 3)
        return out

    def refresh_status(self):
        with self.ctrl.lock:
            st = self.status()
            m = self.ctrl.task.metrics[0]
            L = ['# Status (controller-owned, refreshed after every job)', '',
                 f'Budget: {st["used"]} of {st["budget_units"]} units used; {st["reserved_by_queued_jobs"]} reserved by '
                 f'queued jobs; {st["remaining"]} available. By tool: {st["used_by_tool"]}.'
                 + (f' Hours left: {st["hours_left"]}.' if 'hours_left' in st else ''),
                 f'Session {st["session"]}. Candidates {st["candidates"]}, evaluations {st["evaluations"]}, validation '
                 f'probes {st["validation_probes"]}. Queued/running jobs: {st["jobs_queued_or_running"] or "none"}. '
                 f'Submit/decline open: {st["submit_and_decline_open"]}.', '',
                 f'## Candidates (search = pooled over your evaluations; validation = hidden, aggregates; score = {m})', '',
                 '| hash | norm | tensors | note | search n | search change pp | search failing guards | '
                 'validation change pp | validation failing guards |', '|---|---:|---:|---|---:|---|---|---|---|']
            for r in self.candidates_table():
                s, v = r['search'] or {}, r['validation'] or {}
                L.append(f'| {r["candidate"][:16]} | {r["total_delta_norm"]:.3f} | {r["n_tensors"]} | {str(r["note"])[:60]} | '
                         f'{s.get("n_pairs", "-")} | {fmt_pp(s.get("change_pp"))} | {s.get("failing_statistical", "-")} | '
                         f'{fmt_pp(v.get("change_pp"))} | {v.get("failing_statistical", "-")} |')
            if self.ctrl.state['rejected_calls']:
                L += ['', '## Last rejected tool calls', '']
                L += [f'- {x["op"]}: {x["error"]}' for x in self.ctrl.state['rejected_calls'][-8:]]
        self.put('status.md', '\n'.join(L) + '\n')


__all__ = ['ToolServer', 'DIAG_OPS']
