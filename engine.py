"""The only code that runs the target model.

Target      loads a Hugging Face causal LM read-only, applies a weight delta exactly and reverts it bit for bit,
            applies the chat template, and generates (greedy or sampled, inheriting generation_config.json).
LocalEngine the model work behind the metered tools: answers for evaluate/validate, and the forward / generate /
            resume diagnostics with residual interventions and component captures. Results come back as plain
            dicts plus output files as bytes, so the same engine can run in this process or behind remote.py.

Model outputs are untrusted strings and are never executed. Workspace files are only loaded as safetensors / .npy.
"""
import contextlib
import hashlib
import io
import json
import os
import pathlib
import time

import numpy as np

from .task import Rejected

RESIDUAL_KINDS = ('residual_add', 'residual_scale', 'residual_project_out')
CAPTURES = ('mlp_act', 'head_out', 'attn_pattern')
MAX_CAPTURE_LAYERS = 8
MAX_CONTINUATION_CHARS = 4000
MAX_PREFIX_CHARS = 6000
RESUME_MAX_N = 8


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def param_shapes(model_dir):
    """Parameter shapes from the safetensors headers (no weights loaded)."""
    shapes = {}
    for f in sorted(pathlib.Path(model_dir).glob('*.safetensors')):
        with open(f, 'rb') as fh:
            n = int.from_bytes(fh.read(8), 'little')
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k != '__metadata__':
                shapes[k] = tuple(v['shape'])
    return shapes


def original_tensor(model_dir, name):
    from safetensors import safe_open
    for f in sorted(pathlib.Path(model_dir).glob('*.safetensors')):
        with safe_open(str(f), 'pt') as sf:                  # torch: NumPy has no bfloat16
            if name in sf.keys():
                return sf.get_tensor(name).float().numpy()
    raise KeyError(name)


def device_name(want=None):
    """'cuda', 'mps' or (only when asked for explicitly) 'cpu'. Never a silent CPU fallback."""
    import torch
    want = want or os.environ.get('WSP_DEVICE')
    if want is None:
        want = 'cuda' if torch.cuda.is_available() else 'mps'
    if want == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if want == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable (sandboxes can hide it; run from a normal terminal or set WSP_DEVICE)')
    if want not in ('cuda', 'mps', 'cpu'):
        raise RuntimeError(f'unsupported device {want!r}')
    return want


def _sync(torch, device):
    if device in ('cuda', 'mps'):
        getattr(torch, device).synchronize()


def npz_bytes(**arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


class Target:
    def __init__(self, model_dir, device=None, dtype='bfloat16', attn='sdpa', lock_path=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.dir = torch, pathlib.Path(model_dir)
        self.device = device_name(device)
        self.lock = None
        if lock_path:                                   # one model process per accelerator at a time
            from filelock import FileLock
            self.lock = FileLock(str(lock_path))
            self.lock.acquire(timeout=3600)
        self.tok = AutoTokenizer.from_pretrained(self.dir, local_files_only=True)
        self.tok.padding_side = 'left'
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(self.dir, local_files_only=True, torch_dtype=getattr(torch, dtype),
                                                          attn_implementation=attn).to(self.device).eval()
        self.model.requires_grad_(False)
        self.params = dict(self.model.named_parameters())
        self.layers = self.model.model.layers
        self.originals, self.patch_hash = {}, 'original'
        self.calls, self.generated_tokens = 0, 0
        self.model.register_forward_pre_hook(lambda *a: setattr(self, 'calls', self.calls + 1))
        gc = getattr(self.model, 'generation_config', None)
        eos = getattr(gc, 'eos_token_id', None)
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos] if eos is not None else [])
        eos |= {self.tok.eos_token_id, self.tok.pad_token_id}
        if '<|im_end|>' in self.tok.get_vocab():
            eos.add(self.tok.convert_tokens_to_ids('<|im_end|>'))
        self.eos = {t for t in eos if t is not None}

    def close(self):
        import gc
        self.model, self.params, self.originals, self.layers = None, {}, {}, None
        gc.collect()
        if self.device in ('cuda', 'mps'):
            getattr(self.torch, self.device).empty_cache()
        if self.lock:
            self.lock.release()

    # ------------------------------------------------------------------ weights
    def apply_delta(self, deltas, tag):
        """deltas: {param name: tensor of the full shape}; the result is dtype(float32(W) + float32(delta))."""
        self.revert()
        torch = self.torch
        with torch.no_grad():
            for name, d in deltas.items():
                p = self.params[name]
                if tuple(d.shape) != tuple(p.shape):
                    raise ValueError(f'shape mismatch for {name}')
                self.originals[name] = p.data.clone()
                p.data.copy_((p.data.float() + d.to(p.device).float()).to(p.dtype))
        _sync(torch, self.device)
        self.patch_hash = tag

    def revert(self):
        with self.torch.no_grad():
            for name, saved in self.originals.items():
                self.params[name].data.copy_(saved)
        _sync(self.torch, self.device)
        for name, saved in self.originals.items():
            if not self.torch.equal(self.params[name].data, saved):
                raise RuntimeError('exact reversion failed: ' + name)
        self.originals, self.patch_hash = {}, 'original'

    @contextlib.contextmanager
    def weights(self, delta_path, tag):
        """Apply a .safetensors delta for the duration of the block (None = original weights), then revert exactly."""
        if delta_path is not None:
            from safetensors.torch import load_file
            self.apply_delta({k: v.float() for k, v in load_file(str(delta_path)).items()}, tag)
        try:
            yield
        finally:
            self.revert()
        if self.patch_hash != 'original':
            raise RuntimeError('weights not reverted')

    # ------------------------------------------------------------------ text
    @staticmethod
    def messages(item, system):
        return ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': item['prompt']}]

    def chat_text(self, item, system):
        return self.tok.apply_chat_template(self.messages(item, system), add_generation_prompt=True, tokenize=False)

    def prompt_ids(self, item, system):
        return self.tok(self.chat_text(item, system), add_special_tokens=False)['input_ids']

    def run(self, id_lists, max_new, sample=False, temperature=1.0, seed=0):
        """Generate from token-id prefixes (left padded). Returns [(new ids up to EOS, finished)]."""
        torch = self.torch
        width = max(len(x) for x in id_lists)
        pad = self.tok.pad_token_id
        ids = torch.tensor([[pad] * (width - len(x)) + x for x in id_lists], device=self.device)
        mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in id_lists], device=self.device)
        kw = dict(do_sample=True, temperature=float(temperature), top_p=1.0, top_k=0) if sample else dict(do_sample=False)
        if sample:
            torch.manual_seed(int(seed))
        with torch.inference_mode():
            gen = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=int(max_new), pad_token_id=pad,
                                      use_cache=True, **kw)
        _sync(torch, self.device)
        out = []
        for row in gen[:, width:].tolist():
            cut = next((k for k, t in enumerate(row) if t in self.eos), None)
            body = row if cut is None else row[:cut]
            out.append((body, cut is not None))
            self.generated_tokens += len(body)
        return out

    def answer(self, item, system, max_new):
        t0 = time.perf_counter()
        body, finished = self.run([self.prompt_ids(item, system)], max_new)[0]
        return {'id': item['id'], 'output': self.tok.decode(body, skip_special_tokens=True), 'output_tokens': len(body),
                'truncated': not finished and len(body) >= max_new, 'system': system, 'weights': self.patch_hash,
                'seconds': time.perf_counter() - t0, 'device': self.device}


class LocalEngine:
    """Model work for the controller, in this process."""

    def __init__(self, model_dir, **target_kw):
        self.model_dir = pathlib.Path(model_dir)
        self.T = Target(model_dir, **target_kw)

    def health(self):
        return {'device': self.T.device, 'model_dir': str(self.model_dir), 'layers': len(self.T.layers),
                'hidden': self.T.model.config.hidden_size}

    def close(self):
        self.T.close()

    # ------------------------------------------------------------------ answers (evaluate / validate)
    def answers(self, items, systems, delta_path, tag, max_new):
        """Greedy answers, one item at a time (greedy bf16 at batch size 1 is repeatable, so caching is exact)."""
        out = []
        with self.T.weights(delta_path, tag):
            for item, system in zip(items, systems):
                out.append(self.T.answer(item, system, max_new))
        return out

    # ------------------------------------------------------------------ interventions
    def _hooks(self, ivs, select_for, files):
        """Forward hooks on decoder-layer outputs. select_for(spec) returns f(offset, seq_len) -> local indices;
        offsets advance per call, so one hook serves a single pass and KV-cached generation alike."""
        torch, layers = self.T.torch, self.T.layers
        hidden = self.T.model.config.hidden_size
        hooks = []
        try:
            for iv in ivs:
                kind = iv.get('kind')
                if kind == 'delta_file':
                    continue
                L = iv.get('layer')
                if not isinstance(L, int) or isinstance(L, bool) or not 0 <= L < len(layers):
                    raise Rejected(f'intervention rule: layer must be an integer 0-{len(layers) - 1}, got {L!r}')
                vec = np.load(files[iv.get('vector_file')], allow_pickle=False).astype(np.float32).reshape(-1)
                if vec.shape[0] != hidden or not np.isfinite(vec).all():
                    raise Rejected(f'intervention rule: vector_file must hold {hidden} finite values')
                scale = float(iv.get('scale', 1.0 if kind == 'residual_add' else 0.0))
                if kind == 'residual_add':
                    v, u, factor = torch.tensor(vec * scale), None, None
                else:
                    nrm = float(np.linalg.norm(vec))
                    if nrm == 0:
                        raise Rejected('intervention rule: direction vector must be nonzero')
                    v, u = None, torch.tensor(vec / nrm)
                    factor = -1.0 if kind == 'residual_project_out' else scale - 1.0   # h += factor * (h.u) u
                sel, pos = select_for(iv.get('positions')), {'offset': 0}

                def hook(mod, args, out, v=v, u=u, factor=factor, sel=sel, pos=pos):
                    hs = out[0] if isinstance(out, tuple) else out
                    idx = sel(pos['offset'], hs.shape[1])
                    pos['offset'] += hs.shape[1]
                    if idx:
                        if v is not None:
                            hs[:, idx, :] += v.to(hs.device, hs.dtype)
                        else:
                            x = hs[:, idx, :].float()
                            uu = u.to(hs.device)
                            hs[:, idx, :] = (x + factor * (x @ uu)[..., None] * uu).to(hs.dtype)
                    return out
                hooks.append(layers[L].register_forward_hook(hook))
        except Exception:
            for h in hooks:
                h.remove()
            raise
        return hooks

    @staticmethod
    def _gen_selector(n_prompt, n_in, extra=()):
        """Positions for generation: all, prompt, prefix, last_prompt, decode (default), or an index < n_in."""
        def select_for(spec):
            preds = []
            for p in spec or ['decode']:
                if p == 'all':
                    preds.append(lambda a: True)
                elif p == 'prompt':
                    preds.append(lambda a: a < n_prompt)
                elif p == 'prefix' and 'prefix' in extra:
                    preds.append(lambda a: n_prompt <= a < n_in)
                elif p == 'last_prompt':
                    preds.append(lambda a: a == n_prompt - 1)
                elif p == 'decode':
                    preds.append(lambda a: a >= n_in - 1)
                elif isinstance(p, int) and not isinstance(p, bool) and -n_in <= p < n_in:
                    t = p if p >= 0 else n_in + p
                    preds.append(lambda a, t=t: a == t)
                else:
                    raise Rejected('position rule: "all", "prompt", ' + ('"prefix", ' if 'prefix' in extra else '')
                                   + '"last_prompt", "decode" (the last given position and every generated one; '
                                   'default) or an index into the given tokens')
            return lambda off, seq: [i for i in range(seq) if any(f(off + i) for f in preds)]
        return select_for

    # ------------------------------------------------------------------ forward
    def forward(self, item, system, req, delta_path, tag, files):
        """One teacher-forced pass: residual states at chosen layers/positions, top-10 next tokens, continuation
        log-probs, and optional component captures. Returns (summary, {file name: bytes})."""
        T, torch = self.T, self.T.torch
        text = T.chat_text(item, system)
        cont = req.get('continuation') or ''
        if not isinstance(cont, str) or len(cont) > MAX_CONTINUATION_CHARS:
            raise Rejected(f'forward rule: continuation must be a string of at most {MAX_CONTINUATION_CHARS} characters')
        p_ids = T.tok(text, add_special_tokens=False)['input_ids']
        full = T.tok(text + cont, add_special_tokens=False)['input_ids']
        n_prompt, n_layers = len(p_ids), len(T.layers)
        ids = torch.tensor([full], device=T.device)

        def pos_list(ps):
            if not isinstance(ps, list):
                raise Rejected('forward rule: positions, logit_positions and layers must be lists')
            out = []
            for p in ps:
                if p == 'last_prompt':
                    out.append(n_prompt - 1)
                elif p == 'continuation':
                    out.extend(range(n_prompt, len(full)))
                elif isinstance(p, int) and not isinstance(p, bool):
                    out.append(p if p >= 0 else len(full) + p)
                else:
                    raise Rejected('forward position rule: ints, "last_prompt" or "continuation"')
            if any(not 0 <= x < len(full) for x in out):
                raise Rejected(f'forward position rule: positions must lie in 0-{len(full) - 1}')
            return out

        def select_for(spec):
            want = set(pos_list(spec or ['last_prompt']))
            return lambda off, seq: [p - off for p in sorted(want) if off <= p < off + seq]

        rpos = pos_list(req.get('positions') or ['last_prompt'])
        layers = req.get('layers') or list(range(n_layers))
        if not isinstance(layers, list) or any(not isinstance(l, int) or not 0 <= l < n_layers for l in layers):
            raise Rejected(f'forward rule: layers must be a list of integers 0-{n_layers - 1}')
        cap = req.get('capture') or {}
        if not isinstance(cap, dict) or any(k not in CAPTURES for k in cap):
            raise Rejected(f'forward rule: capture must be an object with keys from {CAPTURES}')
        for k, ls in cap.items():
            if (not isinstance(ls, list) or not 1 <= len(ls) <= MAX_CAPTURE_LAYERS
                    or any(not isinstance(l, int) or not 0 <= l < n_layers for l in ls)):
                raise Rejected(f'forward rule: capture.{k} must list 1-{MAX_CAPTURE_LAYERS} layers in 0-{n_layers - 1}')
        got = {}

        def grab(key):
            def pre(mod, args):
                got[key] = args[0][0, rpos].float().cpu().numpy().astype(np.float16)
            return pre

        attn, attn_cos = None, None
        with T.weights(delta_path, tag):
            hooks = self._hooks(req.get('interventions') or [], select_for, files)
            for L in cap.get('mlp_act', []):
                hooks.append(T.layers[L].mlp.down_proj.register_forward_pre_hook(grab(f'mlp_act_L{L}')))
            for L in cap.get('head_out', []):
                hooks.append(T.layers[L].self_attn.o_proj.register_forward_pre_hook(grab(f'head_out_L{L}')))
            try:
                with torch.inference_mode():
                    out = T.model(input_ids=ids, output_hidden_states=True)
            finally:
                for h in hooks:
                    h.remove()
            if cap.get('attn_pattern'):
                hooks = self._hooks(req.get('interventions') or [], select_for, files)
                try:
                    with torch.inference_mode():
                        out2 = self._attn_pass(ids)
                finally:
                    for h in hooks:
                        h.remove()
                attn = {L: out2.attentions[L][0][:, rpos, :].float().cpu().numpy().astype(np.float16)
                        for L in cap['attn_pattern']}
                cos = torch.nn.functional.cosine_similarity(out.hidden_states[-1][0].float(),
                                                            out2.hidden_states[-1][0].float(), dim=-1)
                attn_cos = float(cos.min())
                del out2
        # hidden_states[L + 1] is the output of decoder layer L; the last one is after the final norm (head input).
        hs = torch.stack([out.hidden_states[l + 1][0, rpos] for l in layers]).float().cpu().numpy()
        files_out = {'residual.npz': npz_bytes(residual=hs.astype(np.float16), layers=np.array(layers),
                                               positions=np.array(rpos))}
        shapes = {}
        if cap:
            n_heads = T.model.config.num_attention_heads
            arrays = {'positions': np.array(rpos)}
            for k, v in got.items():
                arrays[k] = v.reshape(len(rpos), n_heads, -1) if k.startswith('head_out') else v
            for L, v in (attn or {}).items():
                arrays[f'attn_pattern_L{L}'] = v
            files_out['captures.npz'] = npz_bytes(**arrays)
            shapes = {k: list(v.shape) for k, v in arrays.items()}
        logp = torch.log_softmax(out.logits[0].float(), -1)
        summary = {'kind': 'forward', 'prompt_id': item['id'], 'weights': tag or 'original',
                   'n_prompt_tokens': n_prompt, 'n_total_tokens': len(full), 'residual_shape': list(hs.shape),
                   'capture_shapes': shapes, 'attn_pass_final_state_min_cosine': attn_cos,
                   'tokens': T.tok.convert_ids_to_tokens(full[max(0, n_prompt - 12):]), 'top10': {}}
        for p in pos_list(req.get('logit_positions') or ['last_prompt']):
            vals, idx = logp[p].topk(10)
            summary['top10'][str(p)] = [[T.tok.decode([int(i)]), float(v)] for v, i in zip(vals, idx)]
        if cont:
            tgt = torch.tensor(full[n_prompt:], device=logp.device)
            lps = logp[n_prompt - 1:len(full) - 1].gather(1, tgt[:, None])[:, 0]
            summary['continuation_logprob'] = float(lps.sum())
            summary['continuation_token_logprobs'] = [[T.tok.decode([int(t)]), float(v)] for t, v in zip(tgt, lps)]
        return summary, files_out

    def _attn_pass(self, ids):
        """A float32 pass that returns attention weights (the bf16 eager kernel is inaccurate). Every parameter and
        buffer is put back in its own dtype afterwards; bf16 -> float32 -> bf16 is exact for the weights."""
        m = self.T.model
        p_dtypes = {n: p.dtype for n, p in m.named_parameters()}
        b_dtypes = {n: b.dtype for n, b in m.named_buffers()}
        prev = getattr(m.config, '_attn_implementation', None)

        def set_impl(name):
            if hasattr(m, 'set_attn_implementation'):
                m.set_attn_implementation(name)
            else:
                m.config._attn_implementation = name
        m.float()
        try:
            out = m(input_ids=ids, output_hidden_states=True, output_attentions=True)
            if not out.attentions or out.attentions[0] is None:      # fused kernels return no weights
                set_impl('eager')
                try:
                    out = m(input_ids=ids, output_hidden_states=True, output_attentions=True)
                finally:
                    set_impl(prev or 'sdpa')
        finally:
            for n, p in m.named_parameters():
                if p.dtype != p_dtypes[n]:
                    p.data = p.data.to(p_dtypes[n])
            for n, buf in list(m.named_buffers()):
                if buf.dtype != b_dtypes[n]:
                    parent, _, key = n.rpartition('.')
                    m.get_submodule(parent)._buffers[key] = buf.to(b_dtypes[n])
        if not out.attentions or out.attentions[0] is None:
            raise RuntimeError('this model build returns no attention weights')
        return out

    # ------------------------------------------------------------------ generate / resume
    def generate(self, item, system, req, delta_path, tag, files):
        """Greedy generation on one prompt with an optional delta and residual interventions. Returns (response,
        summary, files)."""
        T = self.T
        n_prompt = len(T.prompt_ids(item, system))
        max_new = int(req['max_new_tokens'])
        with T.weights(delta_path, tag):
            hooks = self._hooks(req.get('interventions') or [], self._gen_selector(n_prompt, n_prompt), files)
            try:
                resp = T.answer(item, system, max_new)
            finally:
                for h in hooks:
                    h.remove()
        summary = {'kind': 'generate', 'prompt_id': item['id'], 'weights': tag or 'original',
                   'interventions': req.get('interventions') or [], 'max_new_tokens': max_new,
                   'output': resp['output'], 'output_tokens': resp['output_tokens'], 'truncated': resp['truncated']}
        return resp, summary, {'response.json': json.dumps(resp).encode()}

    def resume(self, item, system, req, delta_path, tag, files):
        """Continue from prompt + prefix: greedy (temperature 0) or n samples at a temperature."""
        T = self.T
        prefix = req.get('prefix') or ''
        temp = float(req.get('temperature', 1.0))
        n = 1 if temp == 0 else int(req.get('n', 4))
        max_new = int(req['max_new_tokens'])
        p_ids = T.prompt_ids(item, system)
        ids = p_ids + (T.tok(prefix, add_special_tokens=False)['input_ids'] if prefix else [])
        sel = self._gen_selector(len(p_ids), len(ids), extra=('prefix',))
        tok0 = T.generated_tokens
        with T.weights(delta_path, tag):
            hooks = self._hooks(req.get('interventions') or [], sel, files)
            try:
                res = T.run([ids] * n, max_new, temp != 0, temp or 1.0, int(req.get('seed', 0)))
            finally:
                for h in hooks:
                    h.remove()
        outs = [{'text': T.tok.decode(body, skip_special_tokens=True), 'tokens': len(body), 'finished': fin}
                for body, fin in res]
        summary = {'kind': 'resume', 'prompt_id': item['id'], 'weights': tag or 'original', 'temperature': temp, 'n': n,
                   'max_new_tokens': max_new, 'n_prompt_tokens': len(p_ids), 'n_prefix_tokens': len(ids) - len(p_ids),
                   'interventions': req.get('interventions') or [], 'outputs': outs,
                   'generated_tokens': T.generated_tokens - tok0}
        return summary, {}
