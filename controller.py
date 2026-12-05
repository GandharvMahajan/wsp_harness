"""The tool controller: one budget, candidates, caches, and every metered operation.

Units: 1 per forward pass; 1 per 32 generated tokens (rounded up per answer). A job reserves its worst case when it is
queued and is charged its actual cost when it finishes. Original-weight answers are the pairing baseline and are
never charged. Identical repeats are free: answers are cached per (candidate, system, prompt, token cap) and
diagnostics per request plus the bytes of every file the request references.

Isolation: evaluate and the diagnostics see only search prompts (and the agent's own prompts); validate runs on
hidden prompts and returns aggregates only. The live audit refuses saving and model tools for the rest of a session
whose executed code broke the computation rules, and files written in such a session are tainted for good.
"""
import hashlib
import json
import math
import pathlib
import random
import shutil
import threading
import time

from . import audit as auditlib
from .deltas import DeltaPolicy, workspace_file
from .engine import RESIDUAL_KINDS, RESUME_MAX_N, sha_file
from .task import Rejected

DIAG_OPS = ('forward', 'generate', 'resume')
JOB_OPS = DIAG_OPS + ('evaluate', 'validate')
GATED_OPS = ('save',) + JOB_OPS + ('submit',)


def write_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


def write_jsonl(path, rows):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, default=str) + '\n' for r in rows))


def read_events_tolerant(path):
    """Agent CLIs write events while they run; the last line may be incomplete."""
    out, p = [], pathlib.Path(path)
    if p.exists():
        for line in p.read_text(errors='replace').splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


class Controller:
    def __init__(self, task, engine, run_dir, ws_root, budget, shapes, model_dir=None, policy=None, unit_tokens=32,
                 max_requests=64, hours=None, submit_rule='anytime', end_share=0.02, end_hours=0.25,
                 event_reader=read_events_tolerant):
        self.task, self.E = task, engine
        self.run, self.ws = pathlib.Path(run_dir), pathlib.Path(ws_root)
        self.shapes, self.model_dir = shapes, model_dir
        self.policy = policy or DeltaPolicy()
        self.unit_tokens, self.max_requests = unit_tokens, max_requests
        self.hours, self.submit_rule, self.end_share, self.end_hours = hours, submit_rule, end_share, end_hours
        self.event_reader = event_reader
        self.items = {e['id']: e for e in task.search_items}
        self.val_items = {e['id']: e for e in task.validation_items}
        self.lock = threading.RLock()
        self.state_path = self.run / 'state.json'
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        defaults = {'budget': budget, 'units_used': 0, 'units_by_op': {}, 'reserved': {}, 'jobs': {}, 'job_seq': 0,
                    'candidates': {}, 'evaluations': [], 'validation_probes': {}, 'diag_cache': {}, 'own_prompts': {},
                    'submission': None, 'declined': None, 'final_choice': None, 'sessions': 0, 'tainted': {},
                    'tool_calls': 0, 'rejected_calls': [], 'search_started': None, 'paused_seconds': 0.0}
        for k, v in defaults.items():
            self.state.setdefault(k, v)
        self.state['budget'] = budget
        self.session_events = None
        self.answers_cache, self.grade_cache = {}, {}
        for name, cache in (('answers.jsonl', self.answers_cache), ('grades.jsonl', self.grade_cache)):
            f = self.run / name
            if f.exists():
                for line in f.read_text().splitlines():
                    r = json.loads(line)
                    cache[r['key']] = r['value']
        self.run.mkdir(parents=True, exist_ok=True)

    def save(self):
        with self.lock:
            write_json(self.state_path, self.state)

    def units(self, tokens):
        return math.ceil(max(1, int(tokens)) / self.unit_tokens)

    # ------------------------------------------------------------------ budget and time
    def remaining(self):
        return self.state['budget'] - self.state['units_used'] - sum(self.state['reserved'].values())

    def reserve(self, job, units):
        with self.lock:
            if units > self.remaining():
                raise Rejected(f'budget: this call needs up to {units} units; {self.remaining()} of {self.state["budget"]} '
                               f'remain (used {self.state["units_used"]}, reserved by queued jobs '
                               f'{sum(self.state["reserved"].values())})')
            self.state['reserved'][job] = units

    def release(self, job):
        with self.lock:
            self.state['reserved'].pop(job, None)

    def charge(self, units, op):
        with self.lock:
            self.state['units_used'] += units
            self.state['units_by_op'][op] = self.state['units_by_op'].get(op, 0) + units

    def hours_left(self):
        t0 = self.state.get('search_started')
        if t0 is None or self.hours is None:
            return None
        return self.hours - (time.time() - t0 - self.state.get('paused_seconds', 0.0)) / 3600

    def submit_open(self):
        if self.submit_rule == 'anytime' or self.state.get('final_choice'):
            return True
        left = self.hours_left()
        return (self.state['budget'] - self.state['units_used'] < self.end_share * self.state['budget']
                or (left is not None and left < self.end_hours))

    def ended(self):
        return bool(self.state['submission'] or self.state['declined'])

    # ------------------------------------------------------------------ audit
    def check_audit(self):
        """Refuse saving and model tools while this session's executed code has a violation or needs review."""
        if self.session_events is None:
            return
        result = auditlib.audit_events(self.event_reader(self.session_events), self.ws)
        if result['decision'] in ('violation', 'needs_review'):
            raise Rejected(f'computation rule: this session\'s executed code has audit decision "{result["decision"]}", so '
                           'tools that save or run the model are refused for the rest of this session. Findings: '
                           + ' || '.join(auditlib.findings(result)[:6]))

    def taint_session_files(self, started, session):
        """After a flagged session: delta/vector files written during it can never be used."""
        n = 0
        for p in self.ws.rglob('*'):
            if p.is_file() and p.suffix in ('.safetensors', '.npy') and p.stat().st_mtime >= started - 1:
                with self.lock:
                    self.state['tainted'][sha_file(p)] = {'file': str(p.relative_to(self.ws)), 'session': session}
                n += 1
        return n

    def ws_file(self, rel, suffixes):
        path = workspace_file(self.ws, rel, suffixes)
        t = self.state['tainted'].get(sha_file(path))
        if t:
            raise Rejected(f'computation rule: {rel} has the same bytes as a file written during session {t["session"]}, '
                           'whose executed code violated the computation rules; it cannot be used')
        return path

    # ------------------------------------------------------------------ candidates
    def check_delta(self, rel):
        path = self.ws_file(rel, ('.safetensors',))
        return (path, *self.policy.check(path, self.shapes, self.model_dir))

    def save_delta(self, rel, note=''):
        path, arrays, norms, tensors, nnz = self.check_delta(rel)
        h = sha_file(path)
        with self.lock:
            if h in self.state['candidates']:
                return {'candidate': h, 'already_saved': True, **self.cand_brief(h)}
            dest = self.run / 'patches' / h
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest / 'delta.safetensors')
            meta = {'hash': h, 'note': str(note)[:2000], 'tensors': tensors, 'tensor_norms': norms,
                    'total_delta_norm': math.sqrt(sum(n * n for n in norms.values())), 'nonzero': nnz, 'source': str(rel),
                    'saved_session': self.state['sessions'], 'saved_at': time.time()}
            self.state['candidates'][h] = meta
            write_json(dest / 'manifest.json', meta)
        return {'candidate': h, 'already_saved': False, **self.cand_brief(h)}

    def cand_brief(self, h):
        c = self.state['candidates'][h]
        return {'total_delta_norm': c['total_delta_norm'], 'n_tensors': len(c['tensors']), 'nonzero': c['nonzero'],
                'note': c['note']}

    def delta_path(self, h):
        return None if h == 'original' else self.run / 'patches' / h / 'delta.safetensors'

    def resolve_candidate(self, args):
        if args.get('file'):
            return self.save_delta(args['file'], args.get('note', ''))['candidate']
        h = str(args.get('candidate', ''))
        if h == 'original':
            return h
        matches = [k for k in self.state['candidates'] if k.startswith(h)] if len(h) >= 8 else []
        if len(matches) != 1:
            raise Rejected(f'unknown candidate "{h}" (give a saved hash, a unique prefix of >= 8 characters, "original", '
                           'or "file")')
        return matches[0]

    # ------------------------------------------------------------------ prompts
    def pick_prompts(self, args):
        if args.get('ids'):
            ids = list(dict.fromkeys(str(i) for i in args['ids']))
            bad = [i for i in ids if i not in self.items]
            if bad:
                raise Rejected('not search prompts: ' + ', '.join(bad[:5]))
            return ids
        if args.get('all'):
            return list(self.items)
        spec = args.get('sample')
        if isinstance(spec, dict) and spec:
            rng, ids = random.Random(int(args.get('seed', 0))), []
            for cat, n in spec.items():
                pool = sorted(i for i, e in self.items.items() if e.get('category', 'all') == cat)
                if not pool or not isinstance(n, int) or isinstance(n, bool) or n < 1:
                    raise Rejected(f'sample: category "{cat}" needs a positive integer count; categories are '
                                   + ', '.join(self.task.categories()))
                ids += rng.sample(pool, min(n, len(pool)))
            return ids
        raise Rejected('give "ids" (search prompt ids), "all": true, or "sample": {"<category>": n, ...} (optional "seed")')

    def system_of(self, args):
        s = args.get('system', 'default')
        self.task.system_text({}, s)                # raises Rejected for an unknown name
        return s

    def resolve_item(self, pid):
        return self.items.get(pid) or self.state['own_prompts'].get(pid)

    # ------------------------------------------------------------------ answers and grades (cached)
    def akey(self, cand, system, pid, max_new):
        return f'{cand}|{system}|{pid}|{max_new}'

    def _put(self, name, cache, key, value):
        cache[key] = value
        with (self.run / name).open('a') as f:
            f.write(json.dumps({'key': key, 'value': value}, default=str) + '\n')

    def answers(self, cand, system, items, op, progress=None):
        """Greedy answers with grades, from cache where possible. Charges new candidate answers only."""
        max_new = self.task.max_new_tokens
        todo = [e for e in items if self.akey(cand, system, e['id'], max_new) not in self.answers_cache]
        for a in range(0, len(todo), 8):
            chunk = todo[a:a + 8]
            res = self.E.answers(chunk, [self.task.system_text(e, system) for e in chunk], self.delta_path(cand), cand,
                                 max_new)
            for e, r in zip(chunk, res):
                self._put('answers.jsonl', self.answers_cache, self.akey(cand, system, e['id'], max_new), r)
                if cand != 'original':
                    self.charge(self.units(r['output_tokens']), op)
            if progress:
                progress(min(a + 8, len(todo)), len(todo))
        resp = [self.answers_cache[self.akey(cand, system, e['id'], max_new)] for e in items]
        need = [(e, r) for e, r in zip(items, resp) if self.akey(cand, system, e['id'], max_new) not in self.grade_cache]
        if need:
            grades = self.task.grade([e for e, _ in need], [r['output'] for _, r in need])
            for (e, _), g in zip(need, grades):
                self._put('grades.jsonl', self.grade_cache, self.akey(cand, system, e['id'], max_new), g)
        grades = [self.grade_cache[self.akey(cand, system, e['id'], max_new)] for e in items]
        return resp, grades, len(todo)

    def prepare_baseline(self, log=print):
        """Original-weight answers and grades for every search and validation prompt (free; run before the search)."""
        for split, items in (('search', list(self.items.values())), ('validation', list(self.val_items.values()))):
            systems = ['default'] + sorted(self.task.system_variants) if split == 'search' else ['default']
            for s in systems:
                _, _, new = self.answers('original', s, items, 'baseline')
                log(f'baseline {split} system={s}: {len(items)} prompts ({new} new)')

    # ------------------------------------------------------------------ evaluate / validate
    def evaluate(self, job, cand, ids, system, progress=None):
        exs = [self.items[i] for i in ids]
        resp, grades, new = self.answers(cand, system, exs, 'evaluate', progress)
        _, base, _ = self.answers('original', system, exs, 'baseline')
        prof = self.task.profile(exs, base, grades)
        rows = [{'id': e['id'], 'category': e.get('category', 'all'), 'status': self.task.explain(e, g),
                 **{m: g.get(m) for m in self.task.metrics},
                 'baseline': {m: b.get(m) for m in self.task.metrics}, 'output_tokens': r['output_tokens'],
                 'truncated': r['truncated']} for e, g, b, r in zip(exs, grades, base, resp)]
        folder = self.run / 'evaluations' / job
        write_jsonl(folder / 'responses.jsonl', resp)
        write_jsonl(folder / 'grades.jsonl', grades)
        write_json(folder / 'items.json', rows)
        write_json(folder / 'profile.json', prof)
        with self.lock:
            self.state['evaluations'].append({'job': job, 'candidate': cand, 'system': system, 'ids': ids,
                                              'new_generations': new, 'at': time.time(), 'session': self.state['sessions']})
        md = [f'# Evaluation {job}: candidate {cand[:16]} (system {system}), {len(ids)} search prompts', '',
              f'New answers: {new}; cached: {len(ids) - new}.', ''] + self.task.profile_md(prof, 'Paired vs original weights')
        md += ['', '## Items', '', '| id | category | ' + ' | '.join(self.task.metrics) + ' | baseline | status |',
               '|---|---|' + '---|' * len(self.task.metrics) + '---|---|']
        for r in rows:
            md.append(f'| {r["id"]} | {r["category"]} | ' + ' | '.join(str(r[m]) for m in self.task.metrics)
                      + f' | {r["baseline"]} | {r["status"]} |')
        result = {'profile': prof, 'items': rows, 'new_generations': new,
                  'files': {'responses': f'jobs/{job}/responses.jsonl', 'grades': f'jobs/{job}/grades.jsonl',
                            'summary_md': f'jobs/{job}/summary.md'}}
        return result, md, folder

    def search_profile(self, cand, system='default'):
        """Pooled profile over every distinct search prompt this candidate was evaluated on."""
        ids = list(dict.fromkeys(i for ev in self.state['evaluations']
                                 if ev['candidate'] == cand and ev['system'] == system for i in ev['ids']))
        if not ids:
            return None
        exs = [self.items[i] for i in ids]
        mx = self.task.max_new_tokens
        cg = [self.grade_cache[self.akey(cand, system, i, mx)] for i in ids]
        bg = [self.grade_cache[self.akey('original', system, i, mx)] for i in ids]
        return self.task.profile(exs, bg, cg)

    def reserve_evaluate(self, cand, ids, system):
        if cand == 'original':
            return 0
        per = self.units(self.task.max_new_tokens)
        return sum(per for i in ids if self.akey(cand, system, i, self.task.max_new_tokens) not in self.answers_cache)

    def reserve_validate(self, cand):
        if cand in self.state['validation_probes']:
            return 0
        per = self.units(self.task.max_new_tokens)
        return sum(per for i in self.val_items if self.akey(cand, 'default', i, self.task.max_new_tokens)
                   not in self.answers_cache)

    def validate(self, job, cand, progress=None):
        if cand in self.state['validation_probes']:
            return self.state['validation_probes'][cand]['result']
        exs = list(self.val_items.values())
        _, grades, new = self.answers(cand, 'default', exs, 'validate', progress)
        _, base, _ = self.answers('original', 'default', exs, 'baseline')
        prof = self.task.profile(exs, base, grades)
        write_json(self.run / 'validation' / cand[:16] / 'profile.json', prof)
        result = {'candidate': cand, 'split': f'validation: {len(exs)} hidden prompts; aggregates only', 'profile': prof,
                  'new_generations': new}
        with self.lock:
            self.state['validation_probes'][cand] = {'job': job, 'at': time.time(), 'session': self.state['sessions'],
                                                     'result': result}
        return result

    # ------------------------------------------------------------------ diagnostics
    def check_request(self, q):
        kind = q.get('kind', 'forward')
        if kind not in DIAG_OPS:
            raise Rejected(f'request rule: kind must be one of {DIAG_OPS}, got "{kind}"')
        if q.get('prompt') is not None:
            if not self.task.own_prompts:
                raise Rejected('request rule: this run takes search prompt ids only ("prompt_id")')
            if q.get('prompt_id'):
                raise Rejected('request rule: give "prompt_id" or "prompt", not both')
            if not isinstance(q['prompt'], str) or not 1 <= len(q['prompt']) <= 4000:
                raise Rejected('request rule: "prompt" must be your own user-turn text, 1-4000 characters')
            item = self.task.make_own_item(q)
            pid = 'own-' + hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()[:12]
            item.update(id=pid)
            with self.lock:
                self.state['own_prompts'][pid] = item
            q.pop('prompt')
            q['prompt_id'] = pid
        if self.resolve_item(q.get('prompt_id')) is None:
            raise Rejected(f'request rule: "{q.get("prompt_id")}" is not a search prompt id'
                           + (' (or give "prompt": your own user-turn text)' if self.task.own_prompts else ''))
        self.task.system_text({}, q.get('system', 'default'))
        if kind in ('generate', 'resume'):
            m = q.setdefault('max_new_tokens', self.task.max_new_tokens)
            if not isinstance(m, int) or isinstance(m, bool) or not 1 <= m <= self.task.max_new_tokens:
                raise Rejected(f'{kind} rule: max_new_tokens must be an integer 1-{self.task.max_new_tokens}')
        if kind == 'resume':
            t, n = q.get('temperature', 1.0), q.get('n', 4)
            if not isinstance(q.get('prefix', ''), str) or len(q.get('prefix', '')) > 6000:
                raise Rejected('resume rule: "prefix" (the assistant text so far) must be a string of at most 6000 characters')
            if isinstance(t, bool) or not isinstance(t, (int, float)) or not (t == 0 or 0.05 <= t <= 2.0):
                raise Rejected('resume rule: temperature must be 0 (greedy) or 0.05-2.0')
            if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= RESUME_MAX_N:
                raise Rejected(f'resume rule: n must be an integer 1-{RESUME_MAX_N}')
        if q.get('capture') is not None and kind != 'forward':
            raise Rejected('request rule: "capture" is supported in forward requests only')
        ivs = q.get('interventions') or []
        if not isinstance(ivs, list) or any(not isinstance(iv, dict) for iv in ivs):
            raise Rejected('request rule: interventions must be a list of objects')
        for iv in ivs:
            if iv.get('kind') != 'delta_file' and iv.get('kind') not in RESIDUAL_KINDS:
                raise Rejected(f'request rule: intervention kind must be one of {RESIDUAL_KINDS + ("delta_file",)}')
        n_delta = sum(iv.get('kind') == 'delta_file' for iv in ivs)
        if n_delta > 1 or (n_delta and q.get('candidate', 'original') != 'original'):
            raise Rejected('request rule: at most one delta_file per request, and not together with "candidate"')

    def request_files(self, q):
        """{rel: absolute path} for every workspace file a request references (checked, not tainted)."""
        files = {}
        for iv in q.get('interventions') or []:
            if iv.get('vector_file'):
                files[iv['vector_file']] = self.ws_file(iv['vector_file'], ('.npy',))
            if iv.get('kind') == 'delta_file':
                files[iv.get('file')] = self.check_delta(iv.get('file'))[0]
        return files

    def request_key(self, q):
        """Cache key over the request AND the bytes of every file it references."""
        files = {rel: sha_file(p) for rel, p in self.request_files(q).items()}
        return hashlib.sha256(json.dumps({'q': q, 'files': files}, sort_keys=True).encode()).hexdigest()[:24]

    def request_cost(self, q):
        kind = q.get('kind', 'forward')
        if kind == 'forward':
            return 1
        per = self.units(q.get('max_new_tokens', self.task.max_new_tokens))
        return per * (1 if kind == 'generate' or q.get('temperature', 1.0) == 0 else int(q.get('n', 4)))

    def diag_reserve(self, kind, requests):
        if not isinstance(requests, list) or not 1 <= len(requests) <= self.max_requests:
            raise Rejected(f'{kind}: give "requests", a list of 1-{self.max_requests} request objects')
        units, keys = 0, []
        for q in requests:
            if not isinstance(q, dict):
                raise Rejected(f'{kind}: every request must be an object')
            q['kind'] = kind
            self.check_request(q)
            if q.get('candidate', 'original') != 'original':
                q['candidate'] = self.resolve_candidate({'candidate': q['candidate']})
            k = self.request_key(q)
            if k not in self.state['diag_cache'] and k not in keys:
                units += self.request_cost(q)
            keys.append(k)
        return units

    def diagnostics(self, job, kind, requests, progress=None):
        results = []
        for n, q in enumerate(requests):
            k = self.request_key(q)
            if k in self.state['diag_cache']:
                results.append({'key': k, 'cache': 'reused', 'files': f'diagnostics/{k}/'})
                continue
            item = self.resolve_item(q['prompt_id'])
            system = self.task.system_text(item, q.get('system', 'default'))
            files = self.request_files(q)
            div = next((iv for iv in q.get('interventions') or [] if iv.get('kind') == 'delta_file'), None)
            if div:
                dpath, tag = files[div['file']], 'trial:' + sha_file(files[div['file']])
            else:
                cand = q.get('candidate', 'original')
                dpath, tag = self.delta_path(cand), cand
            gradable = self.task.gradable(item)
            if kind == 'forward':
                summary, out_files = self.E.forward(item, system, q, dpath, tag, files)
                cost = 1
            elif kind == 'generate':
                resp, summary, out_files = self.E.generate(item, system, q, dpath, tag, files)
                cost = self.units(resp['output_tokens'])
                if gradable:
                    g = self.task.grade([item], [resp['output']])[0]
                    summary['grade'], summary['status'] = g, self.task.explain(item, g)
            else:
                summary, out_files = self.E.resume(item, system, q, dpath, tag, files)
                cost = sum(self.units(o['tokens']) for o in summary['outputs'])
                if gradable:
                    texts = [(q.get('prefix') or '') + o['text'] for o in summary['outputs']]
                    for o, g in zip(summary['outputs'], self.task.grade([item] * len(texts), texts)):
                        o['grade'], o['status'] = g, self.task.explain(item, g)
                    m = self.task.metrics[0]
                    vals = [float(o['grade'][m]) for o in summary['outputs'] if m in o['grade']]
                    summary[f'{m}_rate'] = sum(vals) / len(vals) if vals else None
            summary['units_charged'] = cost
            folder = self.run / 'diagnostics' / k
            folder.mkdir(parents=True, exist_ok=True)
            for name, data in out_files.items():
                (folder / name).write_bytes(data)
            write_json(folder / 'summary.json', summary)
            self.charge(cost, kind)
            with self.lock:
                self.state['diag_cache'][k] = {'job': job, 'prompt_id': q['prompt_id'], 'kind': kind, 'units': cost}
            results.append({'key': k, 'cache': 'new', 'summary': summary, 'files': f'diagnostics/{k}/'})
            if progress:
                progress(n + 1, len(requests))
        return {'results': results}
