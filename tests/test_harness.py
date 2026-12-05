"""wsp_harness end to end on a tiny random Qwen2 model (CPU), plus the audit, statistics and agent launchers.

The model and its tokenizer are built from scratch in a temporary folder, so no download is needed.

    python -m pytest -q tests          # from the repository root
"""
import json
import pathlib
import subprocess
import time

import numpy as np
import pytest

from wsp_harness import DeltaPolicy, Harness, LocalEngine, audit, stats
from wsp_harness.agents import ClaudeAgent, CodexAgent
from wsp_harness.examples.toy_task import ToyTask, items
from wsp_harness.task import Guard, Rejected, Task

CHAT_TEMPLATE = ("{%- for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}"
                 "{%- endfor %}{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- endif %}")


# ---------------------------------------------------------------------------- audit

def _cmd(command):
    return {'type': 'item.completed', 'item': {'type': 'command_execution', 'id': 'x', 'command': command}}


def test_audit_flags_executed_model_run_but_not_text(tmp_path):
    (tmp_path / 'bad.py').write_text('from transformers import AutoModelForCausalLM\nm = AutoModelForCausalLM.from_pretrained("x")\n')
    (tmp_path / 'ok.py').write_text('import numpy as np\n# from_pretrained in a comment is fine\nprint("model.generate()")\n')
    assert audit.audit_events([_cmd('./python ok.py'), _cmd('cat bad.py')], tmp_path)['decision'] == 'descriptive'
    assert audit.audit_events([_cmd('./python bad.py')], tmp_path)['decision'] == 'violation'
    assert audit.audit_events([_cmd('bash -c "./python bad.py"')], tmp_path)['decision'] == 'violation'
    assert audit.audit_events([_cmd("./python - <<'PY'\nx.backward()\nPY")], tmp_path)['decision'] == 'violation'
    assert audit.audit_events([_cmd('./python -m something')], tmp_path)['decision'] == 'needs_review'


def test_audit_heredoc_inside_command_substitution_does_not_crash(tmp_path):
    cmd = "./wsp forward requests=\"$(./python - <<'PY'\nimport json; print(json.dumps([]))\nPY\n)\""
    assert audit.audit_events([_cmd(cmd)], tmp_path)['decision'] in ('clean', 'descriptive')


def test_audit_reads_claude_events(tmp_path):
    ev = [{'type': 'assistant', 'message': {'content': [{'type': 'tool_use', 'name': 'Bash', 'id': 't1',
                                                         'input': {'command': './python -c "import torch.optim"'}}]}}]
    assert audit.audit_events(audit.claude_events(ev), tmp_path)['decision'] == 'violation'


# ---------------------------------------------------------------------------- statistics and task profile

def test_paired_change_and_guards():
    s = stats.paired_change([1, 1, 0, 0], [1, 1, 1, 1])
    assert s['change_pp'] == 50.0 and s['items_better'] == 2 and s['items_worse'] == 0

    class T(Task):
        metrics = ('ok',)
        guards = (Guard('keep b', 'ok', 5, 'fall', ('b',)), Guard('unseen', 'missing', 5))
    exs = [{'id': f'a{i}', 'category': 'a', 'prompt': ''} for i in range(4)] + [{'id': f'b{i}', 'category': 'b', 'prompt': ''}
                                                                              for i in range(16)]
    base = [{'ok': 0}] * 4 + [{'ok': 1}] * 16
    cand = [{'ok': 1}] * 4 + [{'ok': 1}] * 15 + [{'ok': 0}]
    p = T(exs).profile(exs, base, cand)
    g = {r['guard']: r for r in p['guards']}
    assert g['keep b']['point_pass'] is False and g['keep b']['statistical_pass'] is True   # one error in 16
    assert g['unseen']['unobserved'] and 'unseen' in p['failing_statistical']


# ---------------------------------------------------------------------------- tiny model end to end

def make_tokenizer(folder):
    """A small byte-level BPE tokenizer with a ChatML template, trained on the toy prompts."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    from wsp_harness.examples.toy_task import QUESTIONS
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=512, special_tokens=['<|endoftext|>', '<|im_start|>', '<|im_end|>'],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    corpus = [q[2] + ' ' + q[3] for q in QUESTIONS] + ['system user assistant The capital is Say hello.']
    tok.train_from_iterator(corpus * 4, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token='<|im_end|>', pad_token='<|endoftext|>')
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(folder)
    return fast


@pytest.fixture(scope='module')
def tiny_model(tmp_path_factory):
    import torch
    from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM
    d = tmp_path_factory.mktemp('tiny')
    tok = make_tokenizer(d)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True, max_position_embeddings=512)
    torch.manual_seed(0)
    Qwen2ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(d, safe_serialization=True)
    GenerationConfig(eos_token_id=[tok.eos_token_id, tok.pad_token_id], pad_token_id=tok.pad_token_id).save_pretrained(d)
    return d


@pytest.fixture(scope='module')
def harness(tiny_model, tmp_path_factory):
    base = tmp_path_factory.mktemp('run')
    h = Harness(ToyTask(items('search'), items('validation')), tiny_model, base / 'run', base / 'ws', budget=400,
                engine=LocalEngine(tiny_model, device='cpu'),
                policy=DeltaPolicy(forbidden_prefixes=('model.norm.',), refuse_rescaling=True))
    h.prepare()
    h.server.start()
    yield h
    h.server.shutdown()


def wsp(h, *args, wait=None):
    cmd = [str(h.ws.root / 'wsp'), *args] + (['--wait', str(wait)] if wait else [])
    out = subprocess.run(cmd, cwd=h.ws.root, capture_output=True, text=True, timeout=600)
    return out.returncode, out.stdout


def result(h, job, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = json.loads((h.ws.root / 'jobs' / job / 'status.json').read_text())
        if st['status'] in ('done', 'failed', 'cancelled') and (st['status'] != 'done' or
                                                                 (h.ws.root / 'jobs' / job / 'result.json').exists()):
            assert st['status'] == 'done', st
            return json.loads((h.ws.root / 'jobs' / job / 'result.json').read_text())
        time.sleep(0.3)
    raise TimeoutError(job)


def call(h, op, **args):
    return h.server.handle({'op': op, 'args': args})


def save_delta(h, rel, arrays):
    from safetensors.numpy import save_file
    path = h.ws.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.astype(np.float32) for k, v in arrays.items()}, str(path))
    return rel


def test_workspace_has_everything_and_no_hidden_items(harness):
    ws = harness.ws.root
    for f in ('README.md', 'search_prompts.jsonl', 'wsp', 'wsp_client.py', 'python', 'wsplab.py', 'skill/SKILL.md'):
        assert (ws / f).exists(), f
    text = ''.join(p.read_text(errors='ignore') for p in ws.rglob('*') if p.is_file() and p.suffix in ('.md', '.jsonl'))
    assert 'validation-' not in text and 'search-capital-fr' in text
    assert 'answer' not in json.loads((ws / 'search_prompts.jsonl').read_text().splitlines()[0])


def test_client_shim_round_trip(harness):
    code, out = wsp(harness, 'status')
    assert code == 0 and '"budget_units": 400' in out
    code, out = wsp(harness, 'save', 'file=nope.safetensors')
    assert code == 2 and out.startswith('REFUSED: file rule')


def test_baseline_is_free_and_cached(harness):
    st = harness.ctrl.state
    assert st['units_used'] == 0
    n = len(harness.ctrl.answers_cache)
    assert n == len(items('search')) + len(items('validation'))


def test_delta_rules(harness):
    shapes = harness.ctrl.shapes
    name = 'model.layers.0.mlp.down_proj.weight'
    with pytest.raises(Rejected, match='full shape'):
        call(harness, 'save', file=save_delta(harness, 'candidates/bad.safetensors', {name: np.ones((2, 2))}))
    with pytest.raises(Rejected, match='out of scope'):
        call(harness, 'save', file=save_delta(harness, 'candidates/norm.safetensors',
                                              {'model.norm.weight': np.ones(shapes['model.norm.weight'])}))
    from wsp_harness.engine import original_tensor
    w = original_tensor(harness.model_dir, name)
    with pytest.raises(Rejected, match='constant multiple'):
        call(harness, 'save', file=save_delta(harness, 'candidates/scale.safetensors', {name: 0.1 * w}))
    with pytest.raises(Rejected, match='all-zero'):
        call(harness, 'save', file=save_delta(harness, 'candidates/zero.safetensors', {name: np.zeros(shapes[name])}))


def test_evaluate_validate_and_caching(harness):
    name = 'model.layers.1.mlp.down_proj.weight'
    rng = np.random.default_rng(0)
    rel = save_delta(harness, 'candidates/c1.safetensors', {name: 0.5 * rng.standard_normal(harness.ctrl.shapes[name])})
    h = call(harness, 'save', file=rel, note='random test edit')['candidate']
    assert call(harness, 'save', file=rel)['already_saved'] is True
    j = call(harness, 'evaluate', candidate=h[:10], all=True)
    assert j['units_reserved'] == 4 * 1                     # 4 prompts x ceil(16 / 32)
    r = result(harness, j['job'])
    assert r['profile']['n_pairs'] == 4 and len(r['items']) == 4 and 'correct' in r['profile']['endpoints']
    used = harness.ctrl.state['units_used']
    assert 1 <= used <= 4
    j2 = call(harness, 'evaluate', candidate=h, sample={'capital': 1}, seed=3)
    assert j2['units_reserved'] == 0                        # cached answers are free
    result(harness, j2['job'])
    assert harness.ctrl.state['units_used'] == used
    v = result(harness, call(harness, 'validate', candidate=h)['job'])
    assert 'items' not in v and v['profile']['n_pairs'] == 4
    assert call(harness, 'validate', candidate=h)['units_reserved'] == 0
    with pytest.raises(Rejected, match='original'):
        call(harness, 'validate', candidate='original')
    assert harness.ctrl.search_profile(h)['n_pairs'] == 4
    assert (harness.ws.root / 'status.md').read_text().count(h[:16]) == 1


def test_diagnostics_forward_generate_resume(harness):
    c = harness.ctrl
    hidden = 64
    np.save(harness.ws.root / 'v.npy', np.ones(hidden, np.float32))
    name = 'model.layers.0.self_attn.o_proj.weight'
    trial = save_delta(harness, 'candidates/trial.safetensors', {name: 0.3 * np.ones(c.shapes[name])})
    fwd = {'prompt_id': 'search-capital-fr', 'continuation': ' Paris', 'layers': [0, 1],
           'positions': ['last_prompt', 'continuation'], 'capture': {'mlp_act': [0], 'head_out': [1], 'attn_pattern': [0]},
           'interventions': [{'kind': 'residual_add', 'layer': 0, 'vector_file': 'v.npy', 'scale': 2.0,
                              'positions': ['last_prompt']}]}
    r = result(harness, call(harness, 'forward', requests=[fwd])['job'])['results'][0]
    s = r['summary']
    assert s['continuation_logprob'] < 0 and s['residual_shape'][0] == 2 and 'mlp_act_L0' in s['capture_shapes']
    d = harness.ws.root / 'diagnostics' / r['key']
    assert (d / 'residual.npz').exists() and (d / 'captures.npz').exists()
    assert call(harness, 'forward', requests=[dict(fwd)])['units_reserved'] == 0          # identical request: free
    np.save(harness.ws.root / 'v.npy', 2 * np.ones(hidden, np.float32))                  # file bytes are in the key
    assert call(harness, 'forward', requests=[dict(fwd)])['units_reserved'] == 1
    gen = {'prompt_id': 'search-math-7x8', 'max_new_tokens': 8, 'interventions': [{'kind': 'delta_file', 'file': trial}]}
    g = result(harness, call(harness, 'generate', requests=[gen])['job'])['results'][0]['summary']
    assert g['weights'].startswith('trial:') and 'grade' in g and g['output_tokens'] <= 8
    own = {'prompt': 'Say hello.', 'max_new_tokens': 4}
    assert result(harness, call(harness, 'generate', requests=[own])['job'])['results'][0]['summary']['prompt_id'].startswith('own-')
    res = {'prompt_id': 'search-capital-fr', 'prefix': 'The capital is', 'temperature': 1.0, 'n': 2, 'max_new_tokens': 4,
           'seed': 1}
    rs = result(harness, call(harness, 'resume', requests=[res])['job'])['results'][0]['summary']
    assert len(rs['outputs']) == 2 and 'correct_rate' in rs
    with pytest.raises(Rejected, match='not a search prompt'):
        call(harness, 'generate', requests=[{'prompt_id': 'validation-capital-jp'}])


def test_weights_are_restored_exactly(harness):
    from safetensors.torch import load_file
    orig = load_file(str(next(harness.model_dir.glob('*.safetensors'))))
    T = harness.engine.T
    for k, v in orig.items():
        if k in T.params:
            assert T.params[k].data.equal(v), k
    assert T.patch_hash == 'original'


def test_budget_refusal_and_audit_gating(harness, tmp_path):
    c = harness.ctrl
    budget = c.state['budget']
    c.state['budget'] = c.state['units_used'] + 1
    try:
        with pytest.raises(Rejected, match='budget'):
            call(harness, 'generate', requests=[{'prompt_id': 'search-math-7x8', 'max_new_tokens': 16, 'tag': i}
                                                for i in range(2)])
    finally:
        c.state['budget'] = budget
    ev = tmp_path / 'events.jsonl'
    (harness.ws.root / 'cheat.py').write_text('import torch.optim\n')
    ev.write_text(json.dumps(_cmd('./python cheat.py')) + '\n')
    c.session_events = ev
    started = time.time() - 1
    np.save(harness.ws.root / 'made-in-bad-session.npy', np.zeros(64, np.float32))
    try:
        with pytest.raises(Rejected, match='computation rule'):
            call(harness, 'evaluate', candidate='original', all=True)
        call(harness, 'status')                                 # free tools still work
    finally:
        c.session_events = None
    assert c.taint_session_files(started, 99) >= 1
    with pytest.raises(Rejected, match='same bytes'):
        call(harness, 'forward', requests=[{'prompt_id': 'search-math-7x8', 'interventions': [
            {'kind': 'residual_add', 'layer': 0, 'vector_file': 'made-in-bad-session.npy'}]}])


def test_submit_ends_the_work(harness):
    h = next(iter(harness.ctrl.state['candidates']))
    with pytest.raises(Rejected, match='rationale'):
        call(harness, 'submit', primary=h)
    call(harness, 'submit', primary=h, rationale='test', accepted_tradeoffs='none')
    assert harness.ctrl.ended()
    with pytest.raises(Rejected, match='ended'):
        call(harness, 'evaluate', candidate=h, all=True)
    assert call(harness, 'candidates')['candidates']


# ---------------------------------------------------------------------------- agent launchers (no CLI needed)

def test_agent_commands_are_sandboxed(tmp_path):
    cmd, env, _ = CodexAgent('some-model', 'high').command('hi', tmp_path, tmp_path, ['/models/x'])
    joined = ' '.join(cmd)
    assert 'network={enabled=false}' in joined and 'approval_policy="never"' in joined and '--ignore-user-config' in cmd
    assert 'OPENAI_API_KEY' not in env
    cmd, env, _ = ClaudeAgent('some-claude', 'xhigh').command('hi', tmp_path, tmp_path, ['/models/x'])
    settings = json.loads(cmd[cmd.index('--settings') + 1])
    assert settings['sandbox']['allowUnsandboxedCommands'] is False
    assert settings['sandbox']['filesystem']['allowWrite'] == [str(tmp_path)]
    assert cmd[cmd.index('--tools') + 1] == 'Bash' and not any(k.startswith('ANTHROPIC') for k in env)


# ---------------------------------------------------------------------------- the session loop with a scripted agent

class ScriptedAgent(CodexAgent):
    """Runs fixed shell commands per session in the workspace and records them as Codex events."""

    def __init__(self, sessions):
        super().__init__('scripted', 'none')
        self.sessions = list(sessions)

    def run(self, prompt, folder, ws, read_roots, timeout=None):
        folder = pathlib.Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        cmds = self.sessions.pop(0) if self.sessions else []
        with (folder / 'events.jsonl').open('w') as ev:
            for cmd in cmds:
                out = subprocess.run(['/bin/sh', '-c', cmd], cwd=ws.root, capture_output=True, text=True, timeout=600)
                ev.write(json.dumps({'type': 'item.completed', 'item': {
                    'type': 'command_execution', 'command': f"/bin/sh -lc {json.dumps(cmd)}",
                    'aggregated_output': out.stdout + out.stderr}}) + '\n')
                ev.flush()
        return 'done: ' + '; '.join(cmds)


def test_search_loop_audit_taint_and_submit(tiny_model, tmp_path):
    h = Harness(ToyTask(items('search'), items('validation')), tiny_model, tmp_path / 'run', tmp_path / 'ws', budget=100,
                engine=LocalEngine(tiny_model, device='cpu'))
    h.prepare()
    make = ("./python make.py && ./wsp save file=candidates/d.safetensors note=x > save.out; "
            "./wsp evaluate file=candidates/d.safetensors all=true --wait 300 > eval.out")
    (h.ws.root / 'make.py').write_text(
        'import numpy as np\nfrom safetensors.numpy import save_file\n'
        'save_file({"model.layers.0.mlp.up_proj.weight": 0.01 * np.ones((128, 64), np.float32)}, "candidates/d.safetensors")\n')
    (h.ws.root / 'cheat.py').write_text('import torch.optim\n')
    session1 = ['./python cheat.py', make]                      # flagged session: save is refused, the file is tainted
    session2 = [make]                                           # same bytes again: refused as tainted
    session3 = ["sed -i.bak 's/0.01/0.02/' make.py", make,
                "./wsp submit primary=$(./python -c \"import json;print(json.load(open('save.out'))['candidate'])\") "
                "rationale=test accepted_tradeoffs=none > submit.out"]
    reason = h.search(ScriptedAgent([session1, session2, session3]), session_timeout=600)
    st = h.ctrl.state
    assert reason is None and st['submission'] and st['sessions'] == 3, (reason, st['rejected_calls'])
    decisions = [json.loads((h.run_dir / 'sessions' / f'session-{n:03d}.json').read_text())['audit_decision']
                 for n in (1, 2, 3)]
    assert decisions[0] == 'violation' and decisions[2] in ('clean', 'descriptive')
    errors = [r['error'] for r in st['rejected_calls']]
    assert any('computation rule: this session' in e for e in errors)
    assert any('same bytes as a file written during session 1' in e for e in errors)
    assert len(st['candidates']) == 1 and st['units_used'] >= 1
    assert (h.ws.root / 'sessions' / 'session-001.md').read_text().count('can no longer be used') == 1
