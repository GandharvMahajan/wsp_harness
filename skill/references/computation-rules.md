# Computation rules and the audit

Weight-space programming asks whether a programmer can change behaviour by *reasoning about weights*, with every run
of the model metered. The rules exist so that the result means that. Follow them in spirit for every line of code
you run, including modules you import: the audit is a check, not the definition of the rule.

## The rules

Allowed:

- Static analysis of the checkpoint: reading tensors, norms, SVD, projections, eigen-decompositions, tokenizer use.
- Offline analysis of anything the tools return or the workspace provides: captures, log-probs, top-k tokens,
  answer texts.
- Building deltas with any linear algebra, including least-squares or ridge fits of a weight change to captured
  activations, projections onto null spaces, rank-k updates.
- Single-step static readouts on captured arrays: applying one RMSNorm and a projection matrix to a captured residual
  (for example the output head, to read a logit lens; or a layer's input norm and `q/k/v_proj`, to get the keys that
  matrix sees), or one MLP's hidden activation from that MLP's exactly captured input (edit-recipes.md, ablation
  capture). The result is a key for a fit, never an input to another layer.

Not allowed:

- Running the target yourself in any form: constructing the model (`from_pretrained`, `AutoModel*`, model classes),
  calling a model's `.forward()` / `.generate()`, other runtimes (llama.cpp, mlx_lm, vllm, ollama), or a hand-written
  multi-layer forward computation over a token sequence (stacking attention and MLP blocks yourself).
- Gradients of any kind (autograd, `torch.func` transforms, `.backward()`, `requires_grad`), optimizers, training,
  fine-tuning, LoRA/PEFT libraries.

The line between "a static readout" and "a hand-written forward pass" is: one norm plus one linear map on an array
the tools gave you is analysis; chaining attention (softmax over query-key products) with MLPs, or running layers in
sequence, is executing the model. If you need the model's behaviour after an edit, ask the tools.

## Consequences of a finding

The audit runs live during the session (before every tool that saves or runs the model) and again when the session
ends. If the executed code of the current session contains a **violation** or something that **needs review**:

1. every tool that saves or runs the model (`save`, `evaluate`, `validate`, `forward`, `generate`, `submit`) is
   refused for the rest of the session;
2. at the end of the session every `.safetensors` and `.npy` file written during it is recorded as tainted, and any
   file with the same bytes is refused forever.

So one careless line can cost a whole session of work. The checks below are the ones that have caused trouble.

## How the audit sees your code

It parses, with Python's AST, the Python that your shell commands **execute**: `./python file.py`, heredocs
(`./python - <<'PY' ... PY`), `./python -c '...'`, `./python < file.py`, also inside `bash -c '...'` and `$(...)`.
Text you only print, `cat`, grep or write to notes is never a violation, and keywords in comments or strings are not
violations.

| triggers a **violation** | examples |
|---|---|
| prohibited imports | `torch.optim`, `torch.autograd`, `torch.func`, `functorch`, `transformers.models.*`, `transformers.trainer`, `peft`, `accelerate`, `mlx_lm`; `from transformers import AutoModel...` |
| calls named | `AutoModelForCausalLM`, `AutoModel`, `<Arch>ForCausalLM`, `<Arch>Model`, `pipeline`, `Trainer`, `SGD`, `Adam`, `AdamW`, `enable_grad`, `set_grad_enabled` |
| any attribute call named | `.from_pretrained(` (this includes `AutoTokenizer.from_pretrained`), `.forward(`, `.generate(`, `.backward(`, `.zero_grad(`, `.train(` (except `.train(False)`), `.requires_grad_(` (except `False`), `.retain_grad(`, `.step(` on anything whose name contains `optim`/`sched` |
| gradient switches | `x.requires_grad = True`, any call with `requires_grad=` not literally `False` |
| other model runtimes in the shell | `llama-cli`, `llama.cpp`, `ollama`, `vllm`, `mlx_lm` |

| triggers **needs review** (same consequences) | why |
|---|---|
| executed Python that does not parse (a syntax error in a heredoc or script) | the auditor cannot tell what ran |
| a script it cannot read: `bash my.sh`, `sh run.sh`, `./python -m module`, `cat x.py \| ./python`, a script path without `.py`, a `.py` file deleted or moved before the audit | same |
| nesting deeper than four shells | same |
| calls named `scaled_dot_product_attention`, `apply_rotary_pos_emb`, `rotate_half`, `eager_attention_forward` | looks like re-implementing attention |
| a single script that calls `softmax` and mentions `q_proj`, `k_proj` and `mlp`/`down_proj` | looks like a hand-written forward pass |

## Traps that catch careful programmers

- **Syntax checks with `-m`.** `./python -m py_compile x.py` is unreadable to the audit and counts as needs-review.
- **Redaction of inline code.** The session logger redacts anything that looks like a secret (`token=...`, and
  plausibly `key=`, `password=`, `secret=`) to the end of the line. Inline heredoc code containing such text is
  logged in a form that no longer parses, so it is flagged although it ran fine. Code in a `.py` file is read from
  disk and is not affected.
- **A typo in a heredoc.** A syntax error in executed inline code costs the session.
- **Identical rebuilds.** Taint is recorded by file bytes. Rebuilding a flagged session's delta in a clean session
  produces the same bytes and is refused again.

## Safe working habits

- **Write Python to a `.py` file, then run it** with `./python path/to/script.py`, and keep the file afterwards,
  unchanged. This is the one form the audit always reads correctly. Use heredocs only for short snippets with no
  secret-like `name=` arguments. Never run a shell script file; write the commands inline instead.
- Syntax-check a long script before running it, without executing it:
  `./python -c "import ast; ast.parse(open('scripts/x.py').read())"` (the checker is valid Python, so a syntax
  error in `x.py` is reported to you instead of tainting the session). Do not use `./python -m py_compile`: `-m`
  makes the command unreadable to the audit. A heredoc with a syntax error costs the session, so write anything
  non-trivial to a file, check it, then run it.
- Load the tokenizer with `tokenizers.Tokenizer.from_file('<model_dir>/tokenizer.json')`, never with
  `AutoTokenizer.from_pretrained`.
- Read tensors with `safetensors.safe_open(path, framework='pt')` (bf16 needs torch) and convert with
  `.float().numpy()`.
- Do not name your own functions or methods `forward`, `generate`, `step`, `train`, `backward` or `pipeline`, and do
  not call them as attributes (`helper.forward(...)` is a violation even if `helper` is yours).
- Avoid `softmax` in scripts that also touch attention and MLP weights; compute log-probs by hand
  (`x - logsumexp(x)`) or split the work into separate scripts.
- Never pass `requires_grad=` at all; tensors you create do not need it.
- Keep every executed script in the workspace (for example in `scripts/` or `notes/code/`) and do not overwrite a
  script you already ran with different content: the audit inspects the final version, and you need the script
  anyway to reproduce a candidate.
- If the live audit refuses a tool, stop using model tools for this session: finish analysis, write notes and end the
  session. In the next session, produce what you need from clean code; an exact rebuild of a tainted file has the
  same bytes and is refused, so build a genuinely different variant (another fit setting) and record why.
- Jobs queued before a finding still run; only new saving and model-running calls are refused.

## Memory

The sandbox caps process memory (README.md states the limit). Reading one large matrix as float32 is fine; holding
several copies of the embedding matrix, or forming `d_ff x d_ff` Gram matrices in float64 for big models, may raise
`MemoryError`. Work tensor by tensor, use float32, and prefer the dual (sample-space) form of least-squares fits when
you have fewer samples than input dimensions.
