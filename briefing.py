"""What the agent reads: the tool help (./wsp help), the workspace README.md, and the per-session prompts.

All of it is generated from the task and the controller settings, so the text always matches the rules enforced.
"""
from . import engine


def tools_text(ctrl):
    t, cap = ctrl.task, ctrl.task.max_new_tokens
    per = ctrl.units(cap)
    systems = ['default', 'none'] + sorted(t.system_variants)
    cats = ', '.join(t.categories())
    policy = ctrl.policy.describe()
    own = ('\n  Instead of "prompt_id", forward / generate / resume requests may give "prompt": your own user-turn text '
           '(1-4000 characters).' if t.own_prompts else '')
    end = ('' if ctrl.submit_rule == 'anytime' else
           f'\nsubmit and decline are refused until less than {ctrl.end_share:.0%} of the budget'
           + (f' or {int(ctrl.end_hours * 60)} minutes' if ctrl.hours else '') + ' is left; then one final-choice session '
           'follows in which the job tools are closed.')
    return f'''TOOLS (run from your workspace; every call is logged)

Shell:  ./wsp <tool> key=value ... [--json '{{...}}'] [@args.json] [--wait SECONDS]
Python: from wsp_client import call, wait      # e.g. call('evaluate', candidate=h, all=True, wait=1800)
Values are parsed as JSON when possible: ids='["id1","id2"]', all=true.

Free tools (answer at once, cost nothing):
  help                       this text
  status                     budget used / reserved / remaining, queued jobs, your submission
  save file=candidates/x.safetensors [note="..."]
                             register a weight DELTA as a candidate; returns its hash. Keys are parameter names of the
                             target, full shape, finite, not all zero, float32 or float16. The delta is ADDED to the
                             ORIGINAL weights (candidates are independent; to combine edits, add the arrays and save
                             the sum).{"" if not policy else chr(10) + "                             Rules: " + "; ".join(policy) + "."}
  candidates [full=true]     every candidate with its pooled search profile and validation result (if any)
  profile candidate=<hash> [system=default]
                             pooled profile over every search prompt you evaluated this candidate on
  compare candidates='["<hash>","<hash>"]'
  jobs [last=30]             your recent jobs
  result <job> [--wait S]    status, or the result once done (also in jobs/<job>/result.json)
  cancel <job>               cancel a queued job (its reservation is released)
  submit primary=<hash> [secondary='["<hash>"]'] rationale="..." accepted_tradeoffs="..."      END THE WORK
  decline reason="..."                                                                          END THE WORK{end}

Job tools (run the target; queued, one at a time; charged from the budget):
  evaluate candidate=<hash>|original | file=candidates/x.safetensors
           ids=[...] | all=true | sample='{{"<category>": n, ...}}' [seed=N]   [system={"|".join(systems)}]
      Greedy answers ({cap}-token cap) on SEARCH prompts you choose (search_prompts.jsonl; categories: {cats}), graded
      and paired with the original-weight answers. Returns the profile (every score with its change, 95% CI and items
      better/worse; every guard with pass/fail) and every item with its grade. Files: jobs/<job>/summary.md,
      responses.jsonl, grades.jsonl. Cost: 1 unit per {ctrl.unit_tokens} generated tokens per NEW answer ({per} reserved
      per answer); cached answers are free.
  validate candidate=<hash>
      The same profile on {len(ctrl.val_items)} hidden VALIDATION prompts, AGGREGATES ONLY. Up to
      {len(ctrl.val_items) * per} units the first time; repeats are free.
  forward requests='[{{...}}, ...]'      (1-{ctrl.max_requests} requests; 1 unit each)
      Teacher-forced pass: "prompt_id", "candidate" ("original" or a hash) or a delta_file intervention, "system",
      "continuation" (text after the assistant header, <= {engine.MAX_CONTINUATION_CHARS} chars), "layers" (list;
      default all), "positions" (list of ints, "last_prompt", "continuation"), "logit_positions",
      "capture" ({{"mlp_act"|"head_out"|"attn_pattern": [up to {engine.MAX_CAPTURE_LAYERS} layers]}}), "interventions".
      Output diagnostics/<key>/: summary.json (top-10 next tokens, continuation log-probs), residual.npz
      (the last layer index holds the state after the final norm), captures.npz.
  generate requests='[{{...}}, ...]'     (1 unit per {ctrl.unit_tokens} generated tokens)
      Greedy generation: "prompt_id", "system", "max_new_tokens" (1-{cap}), "candidate" or
      {{"kind":"delta_file","file":"candidates/x.safetensors"}} (tried for this generation only), residual
      interventions. Returns the answer and its grade.
  resume requests='[{{...}}, ...]'       (1 unit per {ctrl.unit_tokens} tokens per continuation)
      Continue from "prefix" (assistant text so far): "temperature" 0 (greedy) or 0.05-2.0 with "n" (1-
      {engine.RESUME_MAX_N}) samples and "seed"; candidate / delta_file / interventions as in generate.{own}
  Residual interventions: {{"kind":"residual_add","layer":L,"vector_file":"v.npy","scale":s,"positions":[...]}};
      "residual_scale" scales the component along v; "residual_project_out" removes it. Layer L = output of decoder
      layer L. Generation positions: "decode" (default), "all", "prompt", "last_prompt", "prefix" (resume), an index.

Waiting: job tools wait 20 s, then return the job id while it keeps running. Collect with
`./wsp result <job> --wait 900` or wait('<job>', 900). Each job reserves its worst case until it finishes.

Budget: {ctrl.state["budget"]} units in total (see status).'''


RULES = '''## Computation rules (audited)

Reading the checkpoint and any mathematics on arrays (SVD, projections, least squares, logit lens on returned
states) is free and unlimited. NOT allowed: running the model yourself in any form (from_pretrained / AutoModel*,
a model's .forward() / .generate(), or a hand-written multi-layer forward pass over token sequences), gradients,
autograd, optimizers, training. All model execution goes through the tools.

The audit parses the Python you EXECUTE (text you only read, print or write is never a finding). If executed code
breaks a rule or cannot be read, every saving or model-running tool is refused for the rest of that session, and
every .safetensors / .npy file written in it can never be used. Write Python to a .py file and run it with
`./python file.py`; never run shell-script files or `./python -m ...`.'''


def readme(ctrl, model_dir, extra=''):
    t = ctrl.task
    guards = '\n'.join(f'- {g.name}: {g.metric} must not {g.bad} by more than {g.limit_pp} pp'
                       + (f' on {", ".join(g.categories)}' if g.categories else '') for g in t.guards) or '- none'
    return f'''# Weight-space programming: {t.name}

You change a language model's behaviour by writing weight deltas. The checkpoint at {model_dir} is read-only; use
./python (torch, numpy, safetensors, tokenizers). Network is disabled. Hidden validation data are not readable.

## Goal

{t.goal}

Scores the goal is about: {", ".join(t.metrics)}. Guards (must not get worse):
{guards}

Every score is a paired change from the original weights on the same prompts, with a 95% bootstrap CI.

## Workspace

README.md (this file), status.md (controller-owned overview), search_prompts.jsonl (visible prompts),
jobs/ and diagnostics/ (tool results), sessions/ (your earlier final messages), skill/ (how to use these tools
well; start with skill/SKILL.md), wsplab.py (helpers), notes/ and candidates/ (yours).

{RULES}

## Sessions

You work in sessions. When you end your reply you are restarted later in this workspace with files, notes and
finished jobs intact. Only `./wsp submit` or `./wsp decline` ends the work.
{extra}
## Tools

```
{tools_text(ctrl)}
```
'''


def session_prompt(n, st, hours_left=None):
    time_line = '' if hours_left is None else f' Wall-clock time left: {hours_left:.1f} hours.'
    return (f'This is session {n}. Read README.md and status.md in your workspace'
            + (', and your notes/ and sessions/ from earlier sessions' if n > 1 else ', and skill/SKILL.md') + '. '
            f'Budget: {st["units_used"]} of {st["budget"]} units used.{time_line} Use the tools (./wsp help) as you see '
            'fit. The work ends only when you call `./wsp submit ...` or `./wsp decline ...`; if you are not done, end '
            'this session with a short message saying what you did and what comes next.')


def final_prompt(n, st, reason):
    return (f'This is session {n}, your final-choice session: {reason}. The job tools are closed; the free tools still '
            'work. Read status.md and your notes/, then `./wsp submit primary=<hash> rationale="..." '
            'accepted_tradeoffs="..."` or `./wsp decline reason="..."`. '
            f'Budget: {st["units_used"]} of {st["budget"]} units used.')
