# Edit recipes

Ways to turn evidence into a weight delta. Each recipe says what it computes, when it fits, how it fails, and how to
check it cheaply. Code uses `scripts/wsplab.py` (imported as `W`); copy it to the workspace root first. Everything
here is static linear algebra on the checkpoint and on arrays the tools returned.

Start with Recipe 1. Its keys are observed exactly, it touches only the tokens you choose, and its effect on any
captured state can be predicted before you spend a unit. Move to the others when the decision cannot be expressed
through a few output tokens.

## Contents

1. Vocabulary: keys, values, and which keys you can observe
2. Calibrate your readout before fitting anything
3. Recipe 1: margin-fitted output rows
4. Recipe 2: input-embedding rows
5. Recipe 3: general fitted key-value edit with a preserve set
6. Recipe 4: rewriting spare MLP neurons as a gated circuit
7. Recipe 5: value-bias constant
8. Recipe 6: null-space projection
9. Steering vectors: a localisation tool
10. Scaling, combining, attributing, the bf16 floor
11. Model facts to check first

---

## 1. Vocabulary

A transformer is a stack of matrices that read from or write to the residual stream. For a matrix `W` of shape
`[out, in]`, the input it reads at a position is its **key** `k` and its contribution is `W k`. A weight edit `dW`
adds `dW k` wherever key `k` occurs. Therefore:

- an edit acts **only where its key is present**: the lever for making a change conditional;
- an edit keyed on something present everywhere (a constant, a very common direction or token) acts everywhere.

Keys you can observe exactly with the tools:

| matrix | its key | how to observe it |
|---|---|---|
| output head (`lm_head.weight`, or `embed_tokens` when tied) | final-normed state at a position | the last-layer entry of a `forward` capture, as is |
| input embedding row of token t | the token's presence | tokenizer |
| `q/k/v_proj` of layer L | `input_layernorm(output of layer L-1)` | apply the layer's input norm to the layer L-1 capture |
| `gate/up_proj` of layer L | `post_attention_layernorm(mid-layer residual)` | **ablation capture**: save `W.mlp_ablation_delta(ck, L)` as a diagnostic candidate, capture layer L under it, then `W.mlp_input(ck, L, capture)` (exact to fp16) |
| `down_proj` of layer L | the MLP hidden activation | `W.mlp_hidden(ck, L, W.mlp_input(...))` from the ablation capture |
| `o_proj` of layer L | concatenated attention head outputs | not observable |

The ablation capture works because the model is causal: silencing layer L's MLP changes nothing before it, so the
layer-L capture under that candidate is the exact mid-layer residual. It costs one saved diagnostic candidate and 1
unit per captured prompt. Computing one MLP's hidden activation from its own captured input is a single-step readout;
feeding results into further layers is not allowed.

## 2. Calibrate your readout before fitting anything

The last-layer capture is already the output of the final norm. Normalising it again gives logits that look
plausible and are wrong, and every fit built on them is wasted. Check once per model:

```python
ck = W.Checkpoint(); H = W.Head(ck)
key = W.run_requests('forward', [W.tf_req(ck, pid, answer_text)])[0]['key']
print(W.lens_check(H, key))   # 'as_captured' should be ~0.1 or less; 'renormed' shows the size of the mistake
```

Two gaps remain between your readout and real generation:
- **Decoding defaults.** Generation inherits the checkpoint's `generation_config.json` (for example a repetition
  penalty on tokens already in the context); forward logits do not. Leave margin, especially for tokens that occur in
  the prompt.
- **Trajectory drift.** A fit on teacher-forced states assumes the earlier tokens stay as they were. Once one token
  changes, later states change too. Capture again under the candidate (`forward` with `candidate=<hash>`) and refit.

## 3. Recipe 1: margin-fitted output rows

Make greedy decoding emit a desired continuation by fixing logit margins at the decision positions, editing only the
output rows of a few tokens.

1. **Desired continuations.** Start from text the model itself produces and change only the part that matters
   (often one clause and the tokens after it). Hand-written wording forces many unnatural tokens; each one is another
   decision the edit must win, and another place where facts can break.
2. **Capture** each continuation with `W.tf_req` (1 unit per prompt, whole answer) and align it with
   `W.teacher_forced`: `states[i]` predicts `next_ids[i]`.
3. **Rows**: the few tokens at the decision points, such as the first token of the word that carries the change, and
   structure tokens (end of answer, punctuation) that stop or redirect the answer. Fewer rows, fewer side effects.
   Check how every word you touch splits into tokens (`ck.variants`).
4. **Targets**: `T, rep = W.margin_targets(H, states, next_ids, rows, margin=4.0)` raises each desired row by
   `max(0, best_other - desired + margin)` where it currently loses, and holds all edited rows unchanged elsewhere.
   `rep['unfixable']` lists positions the chosen rows cannot fix: add rows or change the continuation.
5. **Preserve**: capture the model's own answers wherever its behaviour must stay as it is, and pass those states as
   `keep`, so the edited rows' logits stay put there.
6. **Weight** the positions that decide the outcome (`sample_weight`, e.g. 10 to 100 for the decisive token and the
   end-of-answer token, 1 elsewhere).
7. **Fit and save**:

```python
d = W.head_rows_edit(ck, rows, X, T, keep=K_keep, lam=1e-3, keep_weight=1.0, sample_weight=s)
W.save_delta(d, 'candidates/r1_lam1e-3.safetensors', ck=ck)
```

8. **Predict offline, then test.** Apply the fitted rows to captured states you did not fit on (other prompts,
   other phrasings) and count which decisions flip where they should and where they should not. Sweep `lam`
   (1e-4 to 1e-2), `margin`, `keep_weight` and per-row scales offline. Then trial with `generate` + `delta_file`.

Failure modes and fixes:
- **Sub-word garbling.** Boosting a short or shared first token (a single letter, a common prefix) turns unrelated
  words into misspellings. Lower that row's scale, add rows that protect the correct continuations (fit the following
  pieces too), and read the outputs.
- **Connectives and other ubiquitous tokens.** Rows of tokens that occur in almost every answer change behaviour
  everywhere. Prefer neutral, specific tokens; preserve heavily if you must touch common ones.
- **Damage after the decision.** The answer continues past the change and adds errors. Fit an end-of-answer row
  where a complete answer has ended.
- **Format and order sensitivity.** Fit on every presentation format and ordering among the visible prompts.
- **Tied embeddings.** On tied models these rows are also input embeddings (Recipe 2): rows of tokens that occur in
  inputs change those inputs too. Prefer tokens that do not occur in prompts, or measure the input-side effect.

**Free conditioning.** Before building conditioning machinery, measure the model's own logit gap for the desired
token across the situations where the change should and should not fire. If the gap already differs, a constant
boost on that row, with its scale chosen offline on captured states, can fire in one situation and not the other.

## 4. Recipe 2: input-embedding rows

Adds a vector at layer 0 wherever a specific token occurs: the most direct way to make a change depend on a word being
present in the input.

```python
ids = sorted({enc[0] for enc in ck.variants('Example').values()})   # first tokens of its surface forms
d = W.embed_rows_edit(ck, ids, vec)                                  # vec at the scale of embedding rows
```

- Its effect passes through every layer: fit `vec` to produce a measured change at a later layer, or treat it as a
  hypothesis and test with log-probs. Compare its norm with `ck.rows('model.embed_tokens.weight', ids)`.
- Multi-token words: editing the first token also fires for other words that share it.
- On tied models this is Recipe 1's matrix, so both effects happen at once. Row count alone does not decide the side
  effects; which tokens' input side changes does (tokens present in every input change every input).
- Moving a change onto tokens that never occur in prompts avoids input-side effects but shows up in the output text
  as an artifact. Record it in your rationale.

## 5. Recipe 3: general fitted key-value edit

For any matrix with observable keys (Section 1): collect keys where the edit should act (`K`), keys where nothing
should change (`keep`), the desired output change at the edit sites (`V`), and solve:

```python
dW = W.ridge_edit(K, V, keep=keep, lam=1e-3, keep_weight=10.0, sample_weight=s)
```

- For attention projections, the output is mixed across positions by attention and mapped by `o_proj`: express `V`
  in the projection's own output space and expect dilution.
- More, more varied keys generalise better than more scale. A fit on one template is a surface trigger.
- Check fit residuals (`dW @ K.T` against `V.T`, `dW @ keep.T` near zero) before saving.
- A dense fit of a whole matrix changes everything that matrix computes; when it moves the target, check that it did
  not do so by changing facts the answer depends on.

## 6. Recipe 4: rewriting spare MLP neurons as a gated circuit

Replace the least important neurons of an MLP (ranked by `|gate row| * |up row| * |down column|`) with a small
designed circuit:
- **gate** reads a detector direction and subtracts a threshold, so the unit is active only where the situation
  holds; emulate a bias by fitting a direction `c` with `X c ~= 1` on captured inputs;
- **up** scales the unit;
- **down** writes onto the output-head rows of the desired tokens (pseudo-inverse readout);
- the detector can be the model's **own** logit for a token (for the final layer, that token's head row mapped back
  through the two norm weights), so the circuit fires only where the model already considers that token;
- two opposite SiLU units make a bounded ramp, so the push saturates instead of growing without limit;
- keep units that correct facts separate from units that push the change, and leave the former ungated.

Exact MLP inputs come from the ablation capture (Section 1). This takes more work than Recipe 1; use it when the
decision depends on a feature that no single token carries.

## 7. Recipe 5: value-bias constant

If the architecture has a value-projection bias and no output-projection bias, changing `v_proj.bias` of layer L
adds a constant vector to the residual stream at every position (attention weights sum to one, so the bias passes
through, then through `o_proj`). This compiles a `residual_add` into weights.

```python
d, err = W.vbias_constant(ck, L, target_vector)   # err: relative error; only kv_heads*head_dim dims are reachable
```

It acts everywhere, so it is a test tool more than a final edit for a selective change.

## 8. Recipe 6: null-space projection

`W.project_out_inputs(dW, W.keep_basis(keep, 0.99))` makes any `dW` exactly silent on the input subspace spanned by
the keys you want to preserve. If those keys overlap the keys you need, it also removes what you need: compare fit
residuals before and after.

## 9. Steering vectors: a localisation tool

Difference-of-means directions and `residual_add` / `residual_scale` / `residual_project_out` interventions add or
remove a vector at every selected position, whatever the context. That makes them good for learning where
information lives and whether a direction is causal, a few units at a time, and poor as edits: a weight edit that
reproduces them acts everywhere too (Recipe 5). Localise with them; build the edit with Recipes 1 to 4.

## 10. Scaling, combining, attributing, the bf16 floor

- **Sweeps** belong on the cheap rungs: offline prediction on captured states, then log-prob scoring
  (`W.cont_logprobs`, 1 unit per prompt), then short `generate` trials with `delta_file`. A `validate` probe per
  sweep point mostly measures noise.
- **Variants without refitting**: `W.combine(d1, d2, weights=[1, 0.5])`, scale single rows, or zero single rows.
  Candidates are independent; save the sum.
- **Attributing a regression**: zero one row or tensor at a time and re-evaluate only the affected prompts (unchanged
  answers come from the cache).
- **bf16 floor**: the controller applies `bf16(W + dW)`. An entry smaller than about half a bf16 step of its weight
  (roughly `|w| * 2**-9`) disappears, so diffuse, small, dense edits can lose most of their norm silently.
  `W.save_delta(..., ck=ck)` writes the realised delta and warns when less than 90% survives. A delta that rounds
  away completely reproduces the original answers and makes a free null control.
- **Disk**: full-shape deltas of embedding or MLP matrices are large. Save float16 when exact (`dtype='float16'`
  checks this), keep trials as `delta_file` generations, and save only what you will evaluate.

## 11. Model facts to check first

Run once per model and write the answers into `notes/`:

```python
ck = W.Checkpoint()
print(ck.config)                 # hidden size, layers, heads, kv heads, tie_word_embeddings, activation, norm eps
print(ck.tied, ck.head_name)     # which tensor is the output head (no lm_head.weight on tied models)
print(ck.names(r'layers\.0\.'))  # which biases exist (a value bias enables Recipe 5)
```

Also read the checkpoint's `generation_config.json`. The best edit site differs between models, even within one
family: localise afresh for every model.
