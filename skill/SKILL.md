---
name: weight-space-programming
description: >-
  How to program a language model's weights directly with the metered weight-space programming tools: read the
  checkpoint for free, capture activations and log-probs with ./wsp forward, trial edits with ./wsp generate, measure
  them with ./wsp evaluate and validate, and register and submit delta .safetensors files, under a unit budget and a
  computation audit. Use this skill whenever your workspace has ./wsp or wsp_client.py, a read-only checkpoint and a
  README describing a weight-editing goal; whenever you build delta files, output-row or embedding-row edits, rank-one
  or least-squares weight edits; and whenever you need to decide which tool call buys the most information per unit.
---

# Programming weights with the ./wsp tools

You change a model's behaviour by writing weight deltas. You can read every weight and do any mathematics for free;
every execution of the model goes through metered tools. This skill is about using those tools well: what each one
does and costs, how to avoid the mistakes that waste budget or whole sessions, and techniques for building edits.

Your workspace README.md defines the goal, the budget and everything specific to your run. README.md, `./wsp help`
and `status.md` override this skill wherever they differ.

## How the harness works

```
 you, in a sandbox (no network)                         controller (outside your sandbox)
 ─────────────────────────────                          ─────────────────────────────────
 shell + ./python, persistent workspace                 runs the model on the GPU, grades answers,
 read-only checkpoint, tokenizer          ./wsp ──────▶ keeps the budget
 static analysis: free, unlimited         (file RPC)    free tools:   save status candidates profile compare
                                                                      jobs result cancel help
 delta files (.safetensors) ─────── save ───────────▶   metered jobs: forward  1 unit per pass
 vectors (.npy) for interventions                                     generate 1 unit per 32 tokens
                                                                      evaluate 1 unit per 32 tokens per new answer
 jobs/<id>/, diagnostics/<key>/ ◀─── results ─────────                validate large first time, aggregates only
                                                        end:          submit | decline
```

1. **A candidate is a delta added to the original weights** (`bf16(W + dW)`). Candidates do not stack; to combine
   edits, add the arrays and save the sum.
2. **Reading weights is free; running the model is metered.** You may not run the model yourself in any form.
3. **Model work runs as jobs** on one GPU worker, first in, first out. Jobs keep running while you analyse, and
   between sessions.
4. **Results come back as files** in `jobs/` and `diagnostics/`; printed tool output is truncated.
5. **You work in sessions.** When you end your reply you are restarted later in the same workspace, with files,
   notes and finished jobs intact. Only `submit` or `decline` ends the work.

## Every session

1. Read `README.md` (fully the first time), `status.md`, your `notes/plan.md` and your latest `sessions/*.md`.
2. `./wsp status` and `./wsp jobs`; collect jobs that finished while you were away with `./wsp result <job>`.
3. Decide the one or two questions this session should answer and the units you will spend; write it in
   `notes/plan.md` before running anything.
4. Before ending, queue any long jobs and end with a short message: what you did, what you learned (with numbers),
   what comes next.

## The audit: rules that can cost a whole session

Read `references/computation-rules.md` once. In short: never construct, load or run the model; never use gradients,
optimizers or training libraries; one norm plus one projection applied to a captured array is analysis, chaining
layers yourself is execution. The audit parses the Python you execute. A violation, or code it cannot read, refuses
every saving or model-running tool for the rest of the session and taints every `.safetensors`/`.npy` file written in
it, permanently.

Habits that prevent accidental findings:
- **Write Python to a `.py` file and run it** with `./python file.py`; keep the file, unchanged.
- Never run a shell-script file or `./python -m ...`.
- Syntax-check long scripts first: `./python -c "import ast; ast.parse(open('f.py').read())"`.
- Keep `token=`-style arguments out of inline heredocs: the session logger redacts them and the logged code no
  longer parses.
- Load the tokenizer with `tokenizers.Tokenizer.from_file`, never `from_pretrained`.
- Never name your own functions `forward`, `generate`, `step` or `train`; never pass `requires_grad=`.

## What each tool costs and buys

| tool | cost | what you get |
|---|---|---|
| static analysis, offline math on returned arrays | free | weights, tokenizer, SVDs, fits, logit lens, offline predictions |
| `save`, `status`, `candidates`, `profile`, `compare`, `jobs`, `result`, `cancel` | free | bookkeeping |
| `forward` | 1 unit per request, any layers and positions | states at chosen layers and positions, top-10 next tokens, log-prob of a whole continuation |
| `generate` | 1 unit per 32 generated tokens | one graded answer, optionally with an unsaved trial delta or residual interventions |
| `evaluate` | 1 unit per 32 tokens per **new** answer | graded answers and a paired profile against the original weights on the prompts you choose |
| `validate` | large the first time, free after | aggregate profile on prompts you cannot see |
| any identical repeat | free | cached |

What follows from the prices:
- **Teacher-forcing is the workhorse.** One `forward` with a `continuation` returns the state at every decision
  position of a whole answer, plus its log-prob, for 1 unit. Generating that answer costs about 1 unit per 32 tokens.
  Capture and fit; generate to check.
- **Ask one forward pass for everything** you might need from it: all layers, every position. Cost is per pass.
- **Generate short** when the part you care about comes early (`max_new_tokens` caps cost and reservation).
- **Reuse a fixed prompt set** for every candidate: original-weight answers and repeated answers are cached, and
  item-by-item comparison with the parent candidate shows exactly what an edit changed.
- **Validate few.** It is the costliest call; spend it on finalists, never on scale sweeps.
- **Queued jobs hold their worst-case reservation.** A budget refusal may mean reserved, not spent.

Full API, request formats, result schemas, files and error messages: `references/tools.md`.

## A cost-ordered workflow

Code helpers are in `scripts/wsplab.py` (imported as `W`). Most ideas should die in the cheap steps.

**0. Orient (free).** `ck = W.Checkpoint()`: read `ck.config`, `ck.inventory()`, `ck.tied` and `ck.head_name`, which
biases exist, and the checkpoint's `generation_config.json` (decoding defaults the controller inherits, such as a
repetition penalty). Read everything the README lists in the workspace. Write down, in tokens, what the desired
output looks like and where it first differs from the model's current output.

**1. Calibrate your readout (a few units).** Teacher-force a few of the model's own answers (`W.tf_req`) and run
`W.lens_check`. Your logit-lens readout of the last-layer capture must reproduce the tool's top-10 log-probs. The
last-layer capture is already final-normed; normalising it again is the classic first bug.

**2. Capture (1 unit per answer).** Teacher-force the continuations you want the model to produce and the model's
own answers where its behaviour must stay as it is. Build desired continuations from the model's own wording,
changing only the part that matters. Align with `W.teacher_forced`.

**3. Build and predict (free).** Construct the edit (`references/edit-recipes.md`; start with margin-fitted output
rows). Before spending anything, apply it to captured states you did not fit on and count which decisions flip. Save
with `W.save_delta(..., ck=ck)`, which writes the bf16-realised delta and warns if rounding erased it.

**4. Trial (cheap).** Log-prob scoring of the saved candidate (`W.cont_logprobs`), then `generate` with the delta
file on a few prompts of every kind the README names. **Read the texts**, not only the grades.

**5. Measure (moderate to expensive).** `evaluate` the fixed prompt set; widen to more prompts for survivors (the
`profile` tool pools them); `validate` only the finalists.

**6. Submit.** `./wsp submit` with a rationale built from the numbers in the tool outputs: what changed, what moved
that should not have, what the edit is. `decline` if nothing works, with an account of what you tried.

Residual interventions (`residual_add` and friends) add a vector at every selected position regardless of context.
Use them to learn where information lives and whether a direction is causal, a few units at a time; they are a
localisation tool, not an edit.

## Engineering principles for edits

- **An edit acts wherever its key is present.** A weight change `dW` contributes `dW k` wherever its input `k`
  occurs. Constant or globally present keys (a vector added everywhere, a blanket logit boost, the row of a token that
  occurs in every input) act everywhere. Key the edit on states or tokens present only where the change should fire,
  and fit it against a preserve set of states where nothing should change.
- **Prefer matrices whose keys you can observe**, and fit them exactly instead of hand-scaling vectors.
- **Change the decision, not the surroundings.** Edit the few positions where the outcome is decided and leave the
  rest of the answer to the model.
- **Small and specific.** Few rows, few tensors, small norm. Small is necessary, not sufficient.
- **Fit on every surface form available**: every template, phrasing and ordering among the prompts you can see. A fit
  on one wording is a surface trigger.
- **Mind sub-words and tied embeddings.** Boosting a short shared token corrupts other words; on a tied model an
  output row is also an input embedding.
- **Mind the bf16 floor.** Delta entries below about half a bf16 step of their weight vanish.
- **Grades summarise; texts decide.** Read responses for corrupted words, invented tokens, broken facts and odd
  artifacts that a grader can miss.
- **Localise afresh for every model.** The best edit site differs between models, even within one family.

## Debugging checklist

| symptom | likely cause |
|---|---|
| fitted edit does nothing, or far too much | readout normalised twice; check `W.lens_check` |
| logits say it should work, generation disagrees | repetition penalty in generation; trajectory drift after the first changed token (recapture under the candidate) |
| job failed with a position error, or results at the wrong positions | `positions` given as a string or int instead of a list; misspelt key silently ignored |
| `save` raises a bfloat16 TypeError | delta written as bf16; write float32 or float16 |
| `"lm_head.weight" is not a parameter name` | tied model; the head is `model.embed_tokens.weight` |
| norm much smaller than intended after saving | bf16 rounding erased the delta; concentrate or scale it |
| `ModuleNotFoundError: wsp_client` / `wsplab` | script run from a subfolder; start it with `import sys; sys.path.insert(0, '.')` and run from the root |
| `KeyError` reading results | guessed schema; print the keys once and note them |
| every model tool refused this session | the audit flagged executed code; analyse, write notes, end the session |
| a rebuilt file is refused as tainted | identical bytes to a file from a flagged session; build a genuinely different variant |

## Notes and reproducibility

Keep `notes/plan.md` (current hypotheses and next steps), `notes/ledger.md` (one row per candidate: hash, tensors,
rows, norm, recipe and parameters, the script that built it, results), `notes/budget.md` (units by purpose) and
`notes/findings.md` (what is established, and how: static association, observed activation, demonstrated effect).
Keep every script that produced a candidate, unchanged. Future sessions depend on these notes.

## Bundled resources

- `scripts/wsplab.py`: copy it to the workspace root (`cp <skill>/scripts/wsplab.py .`), then `import wsplab as W`.
  Checkpoint access and logit lens (`Checkpoint`, `Head`, `lens_check`), request building and job handling
  (`tf_req`, `teacher_forced`, `fwd_req`, `gen_req`, `iv`, `run_requests`, `run_job`, `residual`, `cont_logprobs`),
  edit builders (`margin_targets`, `head_rows_edit`, `embed_rows_edit`, `ridge_edit`, `rank1`, `mlp_ablation_delta`,
  `mlp_input`, `mlp_hidden`, `vbias_constant`, `keep_basis`, `project_out_inputs`), and bf16-safe saving (`realize`,
  `save_delta`, `combine`). Audit-clean; it does only static analysis and tool calls.
- `references/tools.md`: every tool, argument, output file, cost, cache rule, result schema and error message.
- `references/computation-rules.md`: what is allowed, exactly what the audit flags, safe habits.
- `references/edit-recipes.md`: observable keys, readout calibration, margin-fitted output rows, embedding rows,
  fitted matrix edits, MLP circuits, value-bias constants, null-space projection, scaling and attribution.
