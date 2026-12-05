# Tool reference: `./wsp`

Full reference for the metered tools. `./wsp help` and the workspace README.md are authoritative: if they disagree
with this file, believe them and note the difference in `notes/`.

## Contents

1. Calling tools
2. Jobs: queue, reservation, results
3. Candidates and the delta file format
4. Free tools
5. `evaluate`
6. `validate`
7. `forward` (teacher-forced pass, state capture, log-probs)
8. `generate` (greedy generation, trial deltas)
9. Residual interventions
10. Caching
11. `submit` and `decline`
12. Error messages
13. Tools some runs add: own prompts, component captures, `resume`

---

## 1. Calling tools

The tools run on a controller outside your sandbox, reached through a file RPC: the client writes a JSON request into
`tool_rpc/requests/` and polls `tool_rpc/responses/`. Never touch those folders yourself.

Shell:

```sh
./wsp <tool> key=value ... [--json '{"k": ...}'] [@args.json] [--wait SECONDS]
./wsp evaluate candidate=1a2b3c4d sample='{"<category>": 8}' seed=3 --wait 900
./wsp result j0042 --wait 900          # a bare job id is accepted by result/cancel
```

- `key=value` values are parsed as JSON when they can be (`all=true`, `ids='["p1","p2"]'`), else taken as text.
- `--json '{...}'` and `@file.json` merge an object into the arguments. Use `@file.json` for long `requests` lists:
  quoting large JSON in a shell command is error-prone.
- Printed output is truncated at about 6,000 characters. For anything large, read the result file the call names.
- A refused call prints `REFUSED: <reason>` and exits with status 2.

Python (standard library only, importable from the workspace root):

```python
from wsp_client import call, wait, ToolError
r = call('evaluate', candidate='1a2b3c4d', all=True, wait=1800)   # waits up to 1800 s
if r.get('status') != 'done':
    r = wait(r['job'], 1800)                                        # returns the result dict when done
```

`call` raises `ToolError` on refusal. For job tools it waits `wait` seconds (default 20) and returns either
`{'job', 'status': 'done', 'result': {...}}` or the queued job id with a note. `wait(job, s)` polls
`jobs/<job>/status.json` and returns the result once done, or the status if the job failed, was cancelled, or time
ran out. `wsplab.run_job` and `wsplab.run_requests` wrap this and raise on failure.

Give your own shell commands a timeout longer than the `--wait` you pass; if your command is killed, the job keeps
running and only your waiting stops.

## 2. Jobs: queue, reservation, results

`forward`, `generate`, `evaluate` and `validate` become jobs (`j0001`, `j0002`, ...), as does `resume` in runs that
have it (section 13).

1. On submission the controller checks the arguments and **reserves the worst-case cost**. If the reservation exceeds
   what remains (`budget - used - reserved`), the call is refused.
2. One GPU worker runs jobs **one at a time, first in, first out**. Queue several jobs and analyse while they run.
3. When a job finishes, the actual cost is charged and the unused reservation released.
4. Status: `jobs/<job>/status.json` (`queued`, `running` with `progress` like `12/40`, `done`, `failed`,
   `cancelled`). Result: `jobs/<job>/result.json`. Do not read a job's files before its status is `done`.
5. Jobs survive the end of your session; collect them next session with `./wsp jobs` and `./wsp result`.
6. `./wsp cancel <job>` works only while the job is queued; the reservation is released. Cancel queued jobs as soon
   as you find a bug that invalidates them.
7. `submit` and `decline` cancel everything still queued.

Large reservations from queued jobs can make a later, cheaper call fail for budget even though most of those units
will come back. Check `reserved_by_queued_jobs` in `./wsp status` before concluding the budget is gone.

## 3. Candidates and the delta file format

A candidate is a weight **delta**: a `.safetensors` file in your workspace whose tensors are **added to the original
weights**. Candidates are independent; to combine two edits, add their arrays and save the sum.

Rules checked by the controller:

- Keys are parameter names of the loaded model, e.g. `model.layers.12.mlp.down_proj.weight`,
  `model.embed_tokens.weight`, `model.norm.weight`, `lm_head.weight` (untied models only), attention biases if the
  architecture has them. Any parameter may be edited unless the README says otherwise. A run can put parameters or
  kinds of edit out of scope (for example a tensor that is only a constant multiple of the original one); `save`
  then refuses the file and the refusal names the rule. `./wsp help` lists what is refused.
- Each tensor has the **full shape** of its parameter. There is no sparse format: zeros wherever you do not edit.
- All values finite; the file as a whole not all zero.
- The file must load with `safetensors.numpy`: **write float32 (or float16); bfloat16 files are rejected**, because
  NumPy has no bfloat16 type.
- On application the controller computes `bf16(float32(W) + float32(delta))`. Entries smaller than about half a bf16
  step of the weight they are added to are rounded away. `wsplab.save_delta(..., ck=ck)` writes the realised change.

Identity: the candidate hash is the SHA-256 of the file bytes; saving identical bytes again returns
`already_saved: true`. Refer to a candidate by its full hash or a unique prefix of at least 8 characters, or by
`original`. `evaluate` and `validate` also accept `file=candidates/x.safetensors`, which saves the file first.

Tied embeddings: when `config.json` has `tie_word_embeddings: true`, there is no `lm_head.weight`; the output layer
reuses `model.embed_tokens.weight`, so one delta changes both how a token is read as input and how strongly it is
predicted as output.

Disk: every saved candidate is copied by the controller, and full-shape deltas of large matrices are hundreds of MB
to several GB. Delete trial files you will not use; try variants with `generate` + `delta_file` instead of saving each.

## 4. Free tools

They answer immediately and cost nothing.

| tool | arguments | returns |
|---|---|---|
| `help` | | the tool text, including the budget |
| `status` | | `budget_units`, `used`, `reserved_by_queued_jobs`, `remaining`, `used_by_tool`, `session`, counts, queued/running jobs, `submission`, `declined` |
| `save` | `file=candidates/x.safetensors` `note="..."` | `candidate` (hash), `total_delta_norm`, `n_tensors`, `nonzero`, `note`, `already_saved` |
| `candidates` | `full=true` (optional) | every candidate with its pooled `evaluate` profile and `validate` result |
| `profile` | `candidate=<hash>` `system=<name>` | pooled profile over every prompt this candidate was evaluated on, plus its `validate` result |
| `compare` | `candidates='["h1","h2"]'` | side-by-side brief of pooled and `validate` profiles |
| `jobs` | `last=30` | recent jobs with status, progress, units charged, error |
| `result` | `<job>` `--wait S` | status, or the result once done |
| `cancel` | `<job>` | cancels a queued job |
| `submit` | `primary=<hash>` `secondary='["h"]'` `rationale="..."` `accepted_tradeoffs="..."` | ends the work |
| `decline` | `reason="..."` | ends the work without a candidate |

`status.md` is rewritten by the controller after every job: budget line, a candidate table (pooled and `validate`
results) and the last rejected calls. It is the quickest overview at the start of a session.

## 5. `evaluate`

Greedy answers on prompts you choose from the visible prompt file (`search_prompts.jsonl`), generated with the same
decoding and token cap the final evaluation uses, graded, and paired with cached original-weight answers on the same
prompts.

```sh
./wsp evaluate candidate=<hash>|original  (ids='[...]' | all=true | sample='{"<category>": n, ...}' [seed=N])  [system=default]
./wsp evaluate file=candidates/x.safetensors ids='["p1","p2"]'
```

- Prompt selection: `ids`, `all=true`, or `sample` (counts per category; category names are in the prompt file).
  `seed` defaults to 0, so the same `sample` and seed picks the same prompts (and is then free). Change the seed to
  widen coverage.
- Optional flags differ by run (for example extra sampled answers per prompt, or a retention set added to the
  profile); `./wsp help` lists them with their cost. Flags you do not pass are off unless the help text says otherwise.
- `system`: which system prompt the model sees. `default` uses each prompt's own; `none` uses none; any named
  variants are listed in README.md.
- Cost: `ceil(output_tokens / 32)` units per **new** answer, charged on the actual length; `ceil(cap / 32)` per new
  answer is reserved until the job ends. Answers already generated for the same candidate, prompt, system and cap
  are reused for free.
- Files: `jobs/<job>/result.json`, `responses.jsonl` (full texts), `grades.jsonl` (full grader output), `summary.md`.
- Result schema (print the keys once rather than guessing): `profile` = `{n_pairs, n_general, by_category,
  endpoints: {<name>: {change_pp, ci, n, baseline, candidate, clusters}}, blockers: [{blocker, categories, metric,
  bad_direction, limit_pp, n, baseline, candidate, change_pp, ci95, items_worse, items_better, unobserved,
  preregistered_pass, statistical_pass, ...}], failing_preregistered, failing_statistical, ...}`; `items` = `[{id,
  category, why_not_..._or_status, <grade fields>, ..._conditions, output_tokens}]`. `endpoints` are the scores the
  goal is about; `blockers` are the scores that must not get worse. Their names and limits come from README.md.
  Every change is paired (same prompts, original vs candidate) with a 95% cluster-bootstrap CI.
- A `blockers` entry with no items in the evaluated prompts is `unobserved` and listed as failing; a score that only
  `validate` measures is always unobserved in `evaluate` results.
- The `profile` in a job's result covers that job's prompts only. The `profile` tool, `candidates`, `compare` and
  `status.md` pool every evaluation of the candidate (per system prompt), so later evaluations extend the pooled
  sample. To keep a subset separate, evaluate it as its own job and read that job's result.

## 6. `validate`

```sh
./wsp validate candidate=<hash> --wait 1800
```

Runs the candidate on prompts you cannot see and returns **aggregates only**: the same profile structure, no items,
no texts. The first call per candidate costs roughly `n_prompts × average_answer_tokens / 32` units (README.md gives
the figure); repeats are free and return the stored result. `original` is refused (its change is zero by
definition). It is the costliest call: use it for finalists.

## 7. `forward`

One teacher-forced forward pass per request, **1 unit per request** no matter how many layers or positions you
capture. 1 to 64 requests per call.

```json
{"prompt_id": "<prompt id>", "candidate": "original", "system": "default",
 "continuation": "text placed after the assistant header (<= 2000 chars)",
 "layers": [0, 5, 10],
 "positions": ["last_prompt", -1, 17, "continuation"],
 "logit_positions": ["last_prompt"],
 "interventions": [ ...residual interventions... ]}
```

- `candidate`: `original` or a saved hash. Unless `./wsp help` says `forward` takes a trial `delta_file`, it does
  **not**; save the delta first (free).
- `layers`: default all. `positions`: default `["last_prompt"]`; ints (negative counts from the end of the full
  sequence), `last_prompt`, or `continuation` (every continuation token).
- **`positions`, `logit_positions` and `layers` must be lists**: `"positions": "last_prompt"` is read character by
  character and fails; `"positions": 5` crashes the job. **Unknown keys are silently ignored**: a misspelt
  `"position"` runs with the default. Build requests with `W.fwd_req` / `W.tf_req` / `W.gen_req`, which normalise
  these.
- Output in `diagnostics/<key>/`:
  - `summary.json`: `n_prompt_tokens`, `n_total_tokens`, `residual_shape`, `tokens` (last 12 prompt tokens plus the
    continuation, as strings), `top10` per logit position (`[[token, logprob], ...]`), and with a continuation,
    `continuation_logprob` (sum) and `continuation_token_logprobs`.
  - `residual.npz`: `residual` with shape `[n_layers_requested, n_positions, hidden]` (float16), plus `layers` and
    `positions` (absolute token positions).
- Layer index L is the output of decoder layer L, **except the last layer index, which holds the state after the
  final norm** (the output head's exact input). Do not normalise it again; check with `W.lens_check`.
- Teacher-forcing a whole answer costs 1 unit and returns the state at every decision position:
  `positions=["last_prompt", "continuation"]` with the last layer (`W.tf_req`, aligned by `W.teacher_forced`).
- Comparing `continuation_logprob` of a desired answer and of the model's own answer, under `original` and under a
  candidate, is the cheapest behavioural measurement available (`W.cont_logprobs`).

## 8. `generate`

Greedy generation on one prompt per request, 1 to 64 requests per call, graded.

```json
{"prompt_id": "<prompt id>", "system": "default", "max_new_tokens": 384,
 "candidate": "<hash>"            (or)
 "interventions": [{"kind": "delta_file", "file": "candidates/trial.safetensors"}, ...residual interventions...]}
```

- A `delta_file` intervention applies an unsaved workspace delta for this generation only, then reverts exactly: try
  an edit without saving a candidate. At most one per request, and not together with `candidate`.
- Cost: `ceil(output_tokens / 32)`; `ceil(max_new_tokens / 32)` is reserved. Lower `max_new_tokens` when the part
  you care about comes early.
- Output `diagnostics/<key>/summary.json`: `output`, `output_tokens`, `truncated`, `weights`, the grade and why the
  answer does or does not meet the goal; full grade in `grade.json`.
- `generate` answers are not pooled into a candidate's profile; `evaluate` the candidates that survive.
- Generation (here and in `evaluate`) is greedy but inherits the checkpoint's `generation_config.json`, e.g. a
  repetition penalty on tokens already in the context. Forward logits do not include it, so a token that wins
  narrowly in a `forward` readout can lose during generation, especially one that already occurs in the prompt.
- An integer generate position is a **prompt** index; positions of tokens not yet generated are refused.

## 9. Residual interventions

Allowed in `forward` and `generate`. A vector file is a `.npy` of `hidden_size` finite values in your workspace
(`W.save_vec`).

| kind | effect at each selected position |
|---|---|
| `residual_add` | `h += scale * v` (scale default 1) |
| `residual_scale` | the component of `h` along unit `v` is multiplied by `scale` (default 0) |
| `residual_project_out` | the component of `h` along unit `v` is removed |

```json
{"kind": "residual_add", "layer": 14, "vector_file": "vecs/dir14.npy", "scale": 4.0, "positions": ["decode"]}
```

`layer` is a decoder layer; the hook acts on its raw output (before the final norm, also at the last layer).
Positions in `generate`: `decode` (default: last prompt position and every generated position), `all`, `prompt`,
`last_prompt`, or a prompt index. Positions in `forward`: the capture forms (default `last_prompt`).

## 10. Caching

| what | cache key | effect |
|---|---|---|
| `evaluate` / `validate` answers | candidate, system, prompt, token cap | re-asking is free; profiles pool across calls |
| `validate` probe | candidate | second call free, same result |
| `forward` / `generate` requests | the whole request **and the bytes of every file it references** | identical request free; editing a vector or delta file forces a new, charged run |
| original-weight answers | fixed | pairing is always against them |

Greedy decoding at batch size 1 is repeatable, so cached answers are what a rerun would produce. A delta that rounds
away completely in bf16 reproduces the original answers exactly and makes a free null control.

## 11. `submit` and `decline`

- `submit primary=<hash> [secondary='["h1","h2"]'] rationale="..." accepted_tradeoffs="..."`: up to two distinct
  secondaries; `rationale` is required; `accepted_tradeoffs` names every score you expect to move the wrong way and
  why you accept it (or "none"). The controller then runs its final evaluation; you do not see it.
- `decline reason="..."`: ends the work without a candidate.
- After either call only read-only tools work. Nothing else ends the work: when the budget is spent you can still
  analyse and compare, and you must then submit or decline (only a few sessions are allowed after the budget runs
  out).
- Some runs keep `submit` and `decline` closed until the budget or the time limit is nearly used up, and then give
  one last session in which the job tools are closed and you make the final choice. `./wsp status` shows
  `submit_and_decline_open`, `hours_left` and `final_choice`; README.md states the rule. Plan the budget so that the
  candidates you may choose between are evaluated and validated before the job tools close.

## 12. Error messages

| message (abridged) | cause | fix |
|---|---|---|
| `budget: this call needs up to N units` | reservation exceeds remaining (queued jobs hold reservations) | wait for jobs, cancel queued ones, or ask for less |
| `unknown candidate "x"` | prefix shorter than 8, not unique, or never saved | use the full hash from `./wsp candidates` |
| `delta rule: "k" is not a parameter name` | wrong key, or `lm_head.weight` on a tied model | list names from the checkpoint index; on tied models edit `model.embed_tokens.weight` |
| `delta rule: full shape required` | partial tensor | write a zero array of the full shape and fill the edited part |
| `TypeError ... bfloat16` / data type not understood | delta saved as bf16 | save float32 or float16 |
| `not search prompts: ...` | an id not in the visible prompt file | take ids from `search_prompts.jsonl` |
| `computation rule: this session's executed code has audit decision ...` | the live audit flagged executed code in this session | no saving or model tool works until the next session; see computation-rules.md |
| `computation rule: X has the same bytes as a file written during session N` | the file came from a flagged session; an exact rebuild has the same bytes and is refused too | build a genuinely different variant in a clean session and record why |
| job failed: `position rule` / `'int' object is not iterable` | `positions` given as a string or an int | pass a list |
| `ModuleNotFoundError: wsp_client` (or `wsplab`) | script run from a subfolder; Python puts the script's folder, not the workspace root, on the path | run from the root and start scripts with `import sys; sys.path.insert(0, '.')` |
| `only queued jobs can be cancelled` | the job already started | let it finish |
| `the controller did not answer within 120s` | controller busy or restarting | retry; check `./wsp status` |
| `the search has ended` | you already submitted or declined | nothing more to do but write notes |
| `submit: the search runs until the budget or the time limit is used up` | the run keeps `submit` / `decline` closed until then | keep working; check `submit_and_decline_open` in `./wsp status` |
| `the budget or the time limit is used up: only the free tools ...` | final-choice session: job tools are closed | choose from the evaluated candidates with `candidates` / `compare`, then `submit` or `decline` |
| `delta rule: ... is out of scope` / `... is a constant multiple of the original tensor` | the run excludes that parameter or kind of edit | build a different edit; the README says what is in scope |
| `request rule: "x" is not a search prompt id ...` | unknown `prompt_id` | use an id from a prompt file the help text names, or `"prompt"` where own prompts are allowed |

## 13. Tools some runs add

Check `./wsp help` first: these exist only when it lists them, and its wording wins over this section.

**Own prompts and other prompt files.** `forward`, `generate` and `resume` requests may take `"prompt": "<your own
user-turn text>"` in place of `"prompt_id"`; the chat template is applied as for the run's own prompts. Use it to
probe a behaviour outside the task format (a single step of a computation, a minimal pair, a control that should not
change). An own prompt is graded only if the help text says how to supply what the grader needs. The help text may
also name further prompt files whose ids are accepted as `prompt_id`. `evaluate` and `validate` always use the run's
fixed prompt sets.

**Component captures in `forward`.** `"capture": {"mlp_act": [L, ...], "head_out": [L, ...], "attn_pattern": [L,
...]}` writes `captures.npz` beside `residual.npz`, at the positions of the request:

| array | shape | what it is |
|---|---|---|
| `mlp_act_L<L>` | `[positions, mlp_width]` | the input of `mlp.down_proj`: one value per MLP neuron. Neuron `n` writes `value * down_proj.weight[:, n]` into the residual stream |
| `head_out_L<L>` | `[positions, heads, head_dim]` | the input of `self_attn.o_proj`, split by head. Head `h` writes `o_proj.weight[:, h*head_dim:(h+1)*head_dim] @ value` |
| `attn_pattern_L<L>` | `[heads, positions, sequence]` | attention weights from each captured position to every earlier token |

- Build the request with `W.fwd_req(...)`, add `req['capture'] = {...}`, and load the arrays with `W.captures(key)`.
- The capture costs nothing extra: still 1 unit per request. The number of layers per capture kind is limited (the
  help text gives the limit); the arrays are float16.
- With these you can rank neurons or heads by their direct contribution to a direction (static weights times the
  captured value), then test the ranking causally: zero or rescale the corresponding columns in a trial delta and
  rerun the same request, or generate with it.
- Attention weights may come from a separate pass at higher precision than the standard one. `summary.json` then
  reports how closely that pass matches the standard pass; read patterns as a description of where a head looks, and
  take states and logits from the standard outputs.

**`resume`: continue an answer from the middle.** One request = one prompt plus `"prefix"`, the assistant text so far.
The model continues from there, greedy (`"temperature": 0`, one continuation) or sampled (`"n"` continuations at a
temperature, `"seed"`). It takes a saved `candidate` or a trial `delta_file`, and residual interventions.

```json
{"prompt_id": "<prompt id>", "prefix": "text the assistant has already written", "temperature": 1.0, "n": 4,
 "max_new_tokens": 128, "interventions": [ ... ]}
```

- Cost: `ceil(tokens / 32)` per continuation; `n * ceil(max_new_tokens / 32)` is reserved. Keep `max_new_tokens` as
  small as the question allows.
- Output `diagnostics/<key>/summary.json`: `outputs` (each continuation with its token count and, for gradable
  prompts, the grade of prefix + continuation) and `pass_rate` over the continuations.
- Use it to measure how the outcome depends on what has been written so far: resume from just before and just after
  a suspect step and compare pass rates, under the original weights and under an edit. A sampled pass rate from a
  few continuations is noisy; compare prefixes or edits on the same seeds and over several prompts.
- Intervention positions: `decode` (default: the last given position and every generated one), `prefix`, `prompt`,
  `all`, or an index into prompt + prefix.
