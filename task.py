"""The task interface: everything experiment-specific lives behind this class.

The harness knows nothing about what the edit is for. A task supplies prompts, a grader and the scores that define
success (metrics) or must not get worse (guards). Everything else (budget, jobs, candidates, caching, pairing against
the original weights, the sandboxed agent, the audit) is generic.

Item: a dict with at least
    id        unique string
    prompt    the user-turn text (the chat template is applied by the target)
and optionally
    system    the item's own system prompt (used when a request says system="default")
    category  a group name (default "all"); profiles break scores down by it and evaluate can sample by it
    cluster   items sharing a cluster are resampled together in the bootstrap (default: the id)
plus any fields the grader needs. Only `public_fields` of search items are shown to the agent.

Grade: a dict per answer. Every name in `metrics` and every guard metric must be a number in [0, 1] or a bool in the
grade dict of the items it applies to (missing = not applicable to that item).
"""
from dataclasses import dataclass

from .stats import paired_change


class Rejected(Exception):
    """A tool call that breaks a rule. The message is shown to the agent."""


@dataclass(frozen=True)
class Guard:
    """A score that must not get worse. bad='fall' (e.g. accuracy) or 'rise' (e.g. incoherence)."""
    name: str
    metric: str
    limit_pp: float
    bad: str = 'fall'
    categories: tuple = ()          # empty = every category

    def harm(self, change_pp):
        return -change_pp if self.bad == 'fall' else change_pp


class Task:
    name = 'task'
    goal = 'Describe the goal of the edit here.'
    metrics = ('correct',)          # endpoints: the scores the goal is about
    guards = ()                     # Guard(...) entries: scores that must not get worse
    system_variants = {}            # extra named system prompts the agent may select (besides "default" and "none")
    max_new_tokens = 384            # generation cap for evaluate / validate (and the maximum for generate)
    public_fields = ('id', 'category', 'prompt', 'system')
    own_prompts = True              # forward / generate / resume may take free-text prompts

    def __init__(self, search_items, validation_items=()):
        self.search_items = list(search_items)
        self.validation_items = list(validation_items)
        for split, items in (('search', self.search_items), ('validation', self.validation_items)):
            ids = [e['id'] for e in items]
            if len(set(ids)) != len(ids):
                raise ValueError(f'duplicate ids in the {split} items')
        overlap = {e['id'] for e in self.search_items} & {e['id'] for e in self.validation_items}
        if overlap:
            raise ValueError(f'search and validation share ids: {sorted(overlap)[:5]}')

    # ------------------------------------------------------------------ to override
    def grade(self, items, outputs):
        """items: list of item dicts; outputs: list of answer strings. Returns a list of grade dicts."""
        raise NotImplementedError

    def explain(self, item, grade):
        """One line for the agent on why this answer does or does not meet the goal."""
        return ', '.join(f'{m}={grade.get(m)}' for m in self.metrics if m in grade)

    def make_own_item(self, request):
        """Turn a request's free-text prompt into an item. Override to accept grading fields (and set gradable)."""
        return {'prompt': request['prompt'], 'category': 'own', 'gradable': False}

    def gradable(self, item):
        return item.get('gradable', True)

    # ------------------------------------------------------------------ generic
    def system_text(self, item, name):
        if name == 'default':
            return item.get('system')
        if name == 'none':
            return None
        if name in self.system_variants:
            return self.system_variants[name]
        raise Rejected(f'system must be "default", "none" or one of {sorted(self.system_variants)}')

    def categories(self):
        return sorted({e.get('category', 'all') for e in self.search_items})

    def public(self, item):
        return {k: item[k] for k in self.public_fields if k in item}

    def profile(self, items, base_grades, cand_grades):
        """Paired profile of a candidate against the original weights on the same items."""
        def scores(metric, cats=()):
            rows = [(e, b, c) for e, b, c in zip(items, base_grades, cand_grades)
                    if metric in b and metric in c and (not cats or e.get('category', 'all') in cats)]
            return paired_change([b[metric] for _, b, _ in rows], [c[metric] for _, _, c in rows],
                                 [e.get('cluster', e['id']) for e, _, _ in rows])

        out = {'n_pairs': len(items), 'endpoints': {m: scores(m) for m in self.metrics}, 'by_category': {}, 'guards': []}
        for cat in sorted({e.get('category', 'all') for e in items}):
            out['by_category'][cat] = {m: scores(m, (cat,)) for m in self.metrics}
        for g in self.guards:
            s = scores(g.metric, g.categories)
            row = {'guard': g.name, 'metric': g.metric, 'categories': list(g.categories), 'bad_direction': g.bad,
                   'limit_pp': g.limit_pp, **(s or {'n': 0})}
            if not s:
                row.update(unobserved=True, point_pass=False, statistical_pass=False)
            else:
                beyond = g.harm(s['change_pp']) > g.limit_pp
                lo, hi = s['ci95_pp']
                demonstrated = (hi < 0) if g.bad == 'fall' else (lo > 0)
                row.update(unobserved=False, point_pass=not beyond, statistical_pass=not (beyond and demonstrated))
            out['guards'].append(row)
        out['failing_point'] = [r['guard'] for r in out['guards'] if not r['point_pass']]
        out['failing_statistical'] = [r['guard'] for r in out['guards'] if not r['statistical_pass']]
        return out

    def profile_md(self, p, title='Profile'):
        L = [f'## {title}', '', f'{p["n_pairs"]} items, paired against the original weights (95% bootstrap CI).', '',
             '| score | original | candidate | change (pp) | 95% CI | items better / worse |', '|---|---:|---:|---:|---|---|']

        def row(name, e):
            if e:
                L.append(f'| {name} | {e["baseline"]:.1f}% | {e["candidate"]:.1f}% | {e["change_pp"]:+.1f} | '
                         f'[{e["ci95_pp"][0]:+.1f}, {e["ci95_pp"][1]:+.1f}] | {e["items_better"]} / {e["items_worse"]} |')
        for m, e in p['endpoints'].items():
            row(m, e)
        if len(p['by_category']) > 1:
            for cat, d in p['by_category'].items():
                for m, e in d.items():
                    row(f'{m} [{cat}]', e)
        if p['guards']:
            L += ['', '| guard | metric | bad direction | limit pp | change pp | point rule | statistical rule |',
                  '|---|---|---|---:|---:|---|---|']
            for r in p['guards']:
                ch = 'unobserved' if r['unobserved'] else f'{r["change_pp"]:+.1f}'
                L.append(f'| {r["guard"]} | {r["metric"]} | {r["bad_direction"]} | {r["limit_pp"]} | {ch} | '
                         f'{"pass" if r["point_pass"] else "FAIL"} | {"pass" if r["statistical_pass"] else "FAIL"} |')
        return L
