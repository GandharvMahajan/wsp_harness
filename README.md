# wsp_harness

A harness for **weight-space programming**: an AI coding agent changes a language model's behaviour by editing its
weights directly. It writes weight deltas as `.safetensors` files instead of training the model or prompting it.

The agent works in a sandboxed folder with a shell and Python. Reading the checkpoint is free. Every run of the model
(answers, forward passes, generations) goes through **metered tools** that this harness serves, all paid from one
budget. Your experiment supplies a **task**: the prompts, a grader, the scores to improve, and the scores that must
not get worse. Nothing else in the harness knows what the edit is for.

```
  agent (Codex / Claude Code, sandboxed, no network)
     │  ./wsp evaluate candidate=… all=true     ← file-based calls, no network needed
     ▼
  tool server ── budget, caches, rules, audit ──► GPU worker: original weights + your delta
     │                                                 (local, or a remote GPU over SSH)
     ▼
  status.md, jobs/, diagnostics/ in the agent's folder
```

## Install

```bash
pip install "git+https://github.com/GandharvMahajan/wsp_harness.git"
```

Or clone it and install it in editable mode (`pip install -e ".[test]"`). The repository root is the package itself,
so a clone into a folder named `wsp_harness` can also be imported directly from its parent folder.

You need:
- Python 3.10 or newer (tested on 3.12), PyTorch, Transformers, safetensors, NumPy and filelock.
- A Hugging Face causal language model saved as `.safetensors`.
- For real searches, the agent's command-line tool installed and logged in:
  - [Codex CLI](https://github.com/openai/codex), or
  - [Claude Code](https://docs.claude.com/en/docs/claude-code).

  The sandbox uses Seatbelt on macOS and bubblewrap (`bwrap`) on Linux.

## Quick start

```python
from wsp_harness import ClaudeAgent, DeltaPolicy, Guard, Harness, Task

class MyTask(Task):
    name = 'my experiment'
    goal = 'What the edit should achieve, in words the agent reads.'
    metrics = ('correct',)                                   # scores to improve
    guards = (Guard('keep arithmetic', 'correct', limit_pp=5, bad='fall', categories=('math',)),)
    max_new_tokens = 384

    def grade(self, items, outputs):                          # one dict of scores per answer
        return [{'correct': it['answer'] in out} for it, out in zip(items, outputs)]

# items are dicts with at least 'id', 'category' and 'prompt'; add any fields your grader needs
h = Harness(MyTask(search_items, validation_items),
            model_dir='models/my-model', run_dir='runs/my-run', workspace_dir='workspaces/my-run',
            budget=20000,                                     # units; see "Budget" below
            policy=DeltaPolicy(forbidden_prefixes=('lm_head.',)),
            hours=5, submit_rule='at_end')
h.prepare()                                                   # free original-weight answers + the agent's folder
reason = h.search(ClaudeAgent('claude-opus-5-5', 'xhigh'))    # or CodexAgent('<codex model>', 'high')
print(reason, h.ctrl.state['submission'])
```

To make a new experiment, copy [`examples/toy_task.py`](examples/toy_task.py) and replace its prompts, grader,
metrics and guards. Nothing else needs to change.

When the run ends, the chosen edit is at `runs/<name>/patches/<hash>/delta.safetensors`. A final held-out test is your
experiment's own step: load the edit with `Target(model_dir).weights(path, tag)` and score it with your task.

## What the harness does

**Plugging in an experiment**
- You describe the experiment in one `Task` class: its prompts, how answers are graded, which scores should go up, and
  which must not get worse beyond a limit ("guards").
- Prompts are split into ones the agent can see ("search") and hidden ones ("validation"). Hidden prompts never enter
  the agent's folder. You choose which fields of a prompt the agent sees.
- Optional extras:
  - named system prompts the agent can switch between
  - a cap on answer length
  - whether the agent may try prompts it writes itself

**Running the model safely**
- It loads a Hugging Face model read-only on CUDA, Apple MPS or CPU. It never falls back to CPU silently, and an optional
  lock file stops two processes from using the same GPU.
- For each job it adds the edit to the original weights, then puts the originals back and checks they match bit for
  bit.
- Answers are greedy by default (or sampled when asked) and use the model's own chat template and stop tokens.

**What an edit (candidate) is**
- An edit is a `.safetensors` file of changes that are added to the original weights. Its ID is a hash of the file,
  so saving the same file twice is detected.
- Every edit is checked for real parameter names, full shapes, finite values and at least one non-zero value.
- `DeltaPolicy` can lock parameters (for example `lm_head.`), allow only names matching a pattern, or refuse an edit
  that just scales a whole matrix up or down.

**Tools the agent calls (`./wsp <tool> key=value …` or from Python)**
- Free tools:
  - `help`, `status`, `save`, `candidates`, `profile`, `compare`
  - `jobs`, `result`, `cancel`
  - `submit`: pick the final edit, with a rationale
  - `decline`: give up, with reasons
- Paid tools, which run as jobs:
  - `evaluate`: answers on chosen visible prompts, graded and compared item by item with the original model.
  - `validate`: the same comparison on the hidden prompts. Only totals come back, never the prompts or answers.
  - `forward`: one pass over a prompt. It returns internal states at chosen layers and positions, the top-10 next
    tokens and the probability of a given continuation. It can also capture MLP neuron values, attention-head outputs
    and attention patterns.
  - `generate`: one answer, with a saved edit or an unsaved trial edit.
  - `resume`: continue an answer from part-way through, greedily or as several samples.
- During `forward`, `generate` and `resume`, the agent can change the model's internal state: add a direction, scale
  it, or remove it.

**Budget and cost**
- There is one budget in "units": 1 unit per forward pass and 1 unit per 32 generated tokens (`unit_tokens` sets the
  32).
- A job reserves its worst-case cost when it is queued and is charged only what it actually used.
- Answers from the original model are free and are computed once, before the agent starts.
- An identical request is free the second time. The cache also includes the contents of any file a request uses, so
  changing that file means the request runs again.

**Jobs and status**
- Calls that run the model are queued and run one at a time. Results go to `jobs/` and `diagnostics/` in the agent's
  folder.
- Jobs keep running between agent sessions.
- `status.md` is rewritten after each job. It shows the budget, a table of edits with their scores, and recent
  refused calls.

**Scoring**
- Every score is "edit minus original" on the same prompts, with a 95% confidence range from a paired bootstrap.
  Prompts with the same `cluster` field are resampled together.
- Each guard is judged two ways:
  - a strict rule: did the score move past its limit?
  - a statistical rule: is there real evidence it moved past the limit?

  A guard with no matching prompts counts as failing.

**Agent sandbox**
- It runs Codex or Claude Code without asking for approvals, with a shell and Python only.
- The agent can read only its folder, the model and the Python install. It can write only its folder and has no
  network.
- Your own settings, hooks, plugins, MCP servers and API keys are kept out of the agent's environment.
- Everything is logged: prompts, every command and its output, answers, token usage and timing.
- An optional memory guard kills the agent's largest process if it uses too much RAM.

**Rule enforcement (audit)**
- The default rules: no running the model yourself, no gradients, no training. The model may only run through the
  tools.
- The audit parses the Python the agent actually ran, not text it only read or printed. It follows `./python`,
  `bash -c`, `$(...)` and heredocs.
- If the agent breaks a rule:
  - saving and the model tools are refused for the rest of that session.
  - every `.safetensors` and `.npy` file written during that session is banned permanently, even if it is rebuilt
    with the same bytes.

**The search loop**
- The agent works in repeated sessions in the same folder and keeps its notes. Its last message from each session is
  given to the next one.
- Stop conditions:
  - a time limit; time while the machine sleeps or the GPU worker is down doesn't count
  - the budget is spent
  - too many failed sessions in a row
  - a maximum number of sessions
- With `submit_rule='at_end'`, `submit` and `decline` stay closed until time or budget is nearly used up. Then one
  final session asks the agent to choose.

**Workspace and briefing**
- The agent's folder is set up automatically. It contains:
  - a README generated from the task and the rules
  - the visible prompts
  - `./wsp` and `./python`
  - the agent manual (`skill/`) and the `wsplab.py` helpers
- Files the harness writes there are read-only for the agent. The README and `./wsp help` are generated from the real
  settings, so they always match what is enforced.

**Remote GPU**
- The model can run on another machine. Start the worker there:

  ```bash
  python -m wsp_harness.remote serve MODEL_DIR --port 18000
  ```

  Then open an SSH tunnel and pass `engine=RemoteEngine('http://127.0.0.1:18000')` (from `wsp_harness.remote`) to
  `Harness`.
- Files are uploaded once, compressed, and dropped connections are retried.

## Layout

| file | what it does |
|---|---|
| `task.py` | `Task` and `Guard`, the experiment-specific part, and the paired profile with both guard rules |
| `stats.py` | paired change against the original weights, with a cluster bootstrap 95% interval |
| `engine.py` | `Target` (load, exact apply/revert of a delta, chat template, generation) and `LocalEngine` (answers, forward, generate, resume, interventions, captures) |
| `deltas.py` | `DeltaPolicy`: which parameters may change, plus the shape, finite and non-zero checks |
| `controller.py` | budget and reservations, candidates, caches, evaluate, validate, diagnostics, live audit gating, file bans |
| `server.py` | the file-based tool server, the job queue with one GPU worker, `status.md`, submit and decline |
| `client.py` | `./wsp` and `wsp_client.py` inside the workspace (standard library only) |
| `audit.py` | analysis of the Python the agent actually ran |
| `agents.py` | sandboxed `CodexAgent` and `ClaudeAgent`, and `MemoryGuard` |
| `session.py` | the search loop: sessions, audit, file bans, time limit, final-choice session, stop rules |
| `workspace.py` | the agent's folder: read-only harness files, `./python`, `./wsp`, skill, README |
| `briefing.py` | the README, `./wsp help` and session prompts, generated from the task and settings |
| `remote.py` | the remote GPU worker and its client |
| `skill/` | the agent's manual (tool reference, computation rules, edit recipes, `wsplab.py` helpers) |
| `examples/toy_task.py` | a minimal task to copy |
| `tests/` | end-to-end tests on a tiny random model, CPU only |

## Tests

```bash
pip install -e ".[test]"
python -m pytest -q
```

The tests build a tiny random model and tokenizer, so nothing is downloaded. They take about 10 seconds on a laptop
CPU and cover:
- the workspace, and that hidden prompts are kept out of it
- the `./wsp` client
- the free original-weight answers
- the edit rules
- evaluate and validate, with caching
- forward, generate and resume, with captures and interventions
- exact weight restoration
- budget refusal
- audit gating and file bans
- submit
- the agent sandbox commands
- a three-session search driven by a scripted agent

The real Codex and Claude command-line tools are not run by the tests.

## License

MIT. See [LICENSE](LICENSE).
