"""wsplab: helpers for weight-space programming in a metered ./wsp workspace.

Install: copy this file to your workspace root (next to wsp_client.py), then in your scripts

    import wsplab as W
    ck = W.Checkpoint()                      # model dir from $WSP_MODEL_DIR or README.md

Everything here is static analysis or file plumbing: reading checkpoint tensors, building tool requests, waiting for
jobs, loading the arrays the tools return, fitting and saving delta files. Nothing here runs the target model, takes
gradients or trains; all model execution goes through the metered tools. Dependencies: numpy, torch (only to read
bfloat16 tensors and reproduce bf16 rounding), safetensors, tokenizers, and the workspace's wsp_client.py.

Conventions: weight matrices are [out, in] (torch Linear layout), so a layer computes y = W @ x. Keys are rows of a
matrix K with shape [n, in]; value changes are rows of V with shape [n, out]. Arrays are float32 unless noted.
"""
import json
import math
import os
import pathlib
import re
import sys
import time
from collections import defaultdict

import numpy as np


# ====================================================================================== workspace and files

def find_root(start=None):
    """The workspace root: the nearest directory upward from `start` (default cwd) that holds wsp_client.py."""
    p = pathlib.Path(start or os.getcwd()).resolve()
    for d in [p] + list(p.parents):
        if (d / 'wsp_client.py').exists():
            return d
    return p


ROOT = find_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read_json(path):
    return json.loads(pathlib.Path(ROOT, path).read_text())


def write_json(path, obj):
    p = pathlib.Path(ROOT, path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=_jsonable))
    return p


def read_jsonl(path):
    out = []
    for line in pathlib.Path(ROOT, path).read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return str(x)


def model_dir():
    """$WSP_MODEL_DIR, else the checkpoint path stated in README.md ('... checkpoint of X is at <path> (read-only)')."""
    env = os.environ.get('WSP_MODEL_DIR')
    if env:
        return pathlib.Path(env)
    readme = pathlib.Path(ROOT, 'README.md')
    if readme.exists():
        text = readme.read_text()
        for pat in (r'checkpoint of .+? is at (.+?) \(read-only\)', r'checkpoint of .+? is at (\S+)'):
            m = re.search(pat, text)
            if m:
                cand = pathlib.Path(m.group(1).strip().rstrip('.,;'))
                if (cand / 'config.json').exists():
                    return cand
    raise FileNotFoundError('cannot find the model directory: set WSP_MODEL_DIR or pass Checkpoint(path)')


# ====================================================================================== checkpoint (read-only)

class Checkpoint:
    """Lazy, read-only access to the checkpoint tensors, config and tokenizer."""

    def __init__(self, path=None):
        self.dir = pathlib.Path(path) if path else model_dir()
        self.config = json.loads((self.dir / 'config.json').read_text())
        idx = self.dir / 'model.safetensors.index.json'
        if idx.exists():
            self._where = {k: self.dir / f for k, f in json.loads(idx.read_text())['weight_map'].items()}
        else:
            from safetensors import safe_open
            single = self.dir / 'model.safetensors'
            with safe_open(str(single), framework='pt') as fh:
                self._where = {k: single for k in fh.keys()}
        self._tok = None

    # -- config
    @property
    def hidden(self):
        return int(self.config['hidden_size'])

    @property
    def n_layers(self):
        return int(self.config['num_hidden_layers'])

    @property
    def tied(self):
        return bool(self.config.get('tie_word_embeddings', False)) or 'lm_head.weight' not in self._where

    @property
    def eps(self):
        return float(self.config.get('rms_norm_eps', 1e-6))

    @property
    def head_name(self):
        """The parameter that holds the output head (the embedding matrix when embeddings are tied)."""
        return 'model.embed_tokens.weight' if self.tied else 'lm_head.weight'

    def names(self, pattern=None):
        ns = sorted(self._where)
        return [n for n in ns if re.search(pattern, n)] if pattern else ns

    def layer(self, L, part):
        """layer(12, 'mlp.down_proj.weight') -> 'model.layers.12.mlp.down_proj.weight'."""
        return f'model.layers.{L}.{part}'

    def has(self, name):
        return name in self._where

    def shape(self, name):
        from safetensors import safe_open
        with safe_open(str(self._where[name]), framework='pt') as fh:
            return tuple(fh.get_slice(name).get_shape())

    def raw(self, name):
        """The stored tensor (torch, original dtype, usually bfloat16)."""
        from safetensors import safe_open
        with safe_open(str(self._where[name]), framework='pt') as fh:
            return fh.get_tensor(name)

    def tensor(self, name):
        """float32 numpy copy of a parameter."""
        return self.raw(name).float().numpy()

    def rows(self, name, idx):
        """float32 rows of a 2-D parameter (e.g. embedding rows of some token ids) without loading the whole matrix."""
        from safetensors import safe_open
        idx = [int(i) for i in np.atleast_1d(idx)]
        with safe_open(str(self._where[name]), framework='pt') as fh:
            sl = fh.get_slice(name)
            return np.stack([sl[i:i + 1].float().numpy()[0] for i in idx])

    def inventory(self):
        """[(name, shape, dtype)] for every tensor; cheap (reads headers only)."""
        from safetensors import safe_open
        out = []
        by_file = defaultdict(list)
        for n, f in self._where.items():
            by_file[f].append(n)
        for f, ns in by_file.items():
            with safe_open(str(f), framework='pt') as fh:
                for n in ns:
                    sl = fh.get_slice(n)
                    out.append((n, tuple(sl.get_shape()), str(sl.get_dtype())))
        return sorted(out)

    # -- tokenizer
    @property
    def tok(self):
        if self._tok is None:
            from tokenizers import Tokenizer
            self._tok = Tokenizer.from_file(str(self.dir / 'tokenizer.json'))
        return self._tok

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode([int(i) for i in ids])

    def pieces(self, ids):
        return [self.tok.id_to_token(int(i)) for i in ids]

    def variants(self, word):
        """Token ids of common surface forms of a word: as-is, with a leading space, capitalised; first token of each
        and the full encodings. Use it to see how a name splits into sub-words before editing anything keyed on it."""
        forms = dict.fromkeys([word, ' ' + word, word.capitalize(), ' ' + word.capitalize()])
        return {f: self.encode(f) for f in forms}


# ====================================================================================== static readouts

def rmsnorm(h, weight, eps=1e-6):
    """RMSNorm over the last axis, in float32."""
    h = np.asarray(h, dtype=np.float32)
    return h / np.sqrt((h * h).mean(-1, keepdims=True) + eps) * weight


def log_probs(logits):
    """log-softmax over the last axis (written out by hand)."""
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(-1, keepdims=True)
    return (z - np.log(np.exp(z).sum(-1, keepdims=True))).astype(np.float32)


class Head:
    """The output head (final norm + unembedding) for logit-lens readouts and for choosing token directions."""

    def __init__(self, ck):
        self.ck = ck
        self.W = ck.tensor(ck.head_name)           # [vocab, hidden]
        self.norm = ck.tensor('model.norm.weight')

    def logits(self, h, normed=False):
        """h: [..., hidden]. normed=True when h is already the final-normed state (e.g. a last-layer capture)."""
        x = np.asarray(h, dtype=np.float32) if normed else rmsnorm(h, self.norm, self.ck.eps)
        return x @ self.W.T

    def top(self, h, k=10, normed=False):
        lp = log_probs(self.logits(h, normed))
        idx = np.argsort(-lp)[:k]
        return [(self.ck.decode([i]), float(lp[i])) for i in idx]

    def direction(self, plus_ids, minus_ids=()):
        """Unembedding direction that raises plus tokens relative to minus tokens (mean row difference)."""
        d = self.W[list(plus_ids)].mean(0)
        if len(minus_ids):
            d = d - self.W[list(minus_ids)].mean(0)
        return d


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def mean_diff(A, B):
    """Difference of means between two sets of activations [n, d] (a candidate direction, not a causal finding)."""
    return np.asarray(A, np.float32).mean(0) - np.asarray(B, np.float32).mean(0)


def top_directions(X, k=8, center=True):
    """Top-k principal directions (rows) and their singular values for activations X [n, d]."""
    X = np.asarray(X, dtype=np.float32)
    if center:
        X = X - X.mean(0, keepdims=True)
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    return vt[:k], s[:k]


def first_divergence(a_ids, b_ids):
    """Index of the first differing token between two token-id sequences (len of the shorter if one is a prefix)."""
    n = min(len(a_ids), len(b_ids))
    for i in range(n):
        if a_ids[i] != b_ids[i]:
            return i
    return n


# ====================================================================================== edit construction

def rank1(k, v):
    """dW [out, in] with dW @ k = v and dW @ x = 0 for x orthogonal to k."""
    k = np.asarray(k, dtype=np.float32)
    return np.outer(np.asarray(v, dtype=np.float32), k) / float(k @ k)


def ridge_edit(K, V, keep=None, lam=1e-3, keep_weight=1.0, sample_weight=None):
    """Least-squares weight change dW [out, in] such that dW @ K[i] ~= V[i] and dW @ keep[j] ~= 0.

    Minimises  sum_i s_i |dW k_i - v_i|^2 + keep_weight * sum_j |dW c_j|^2 + lam * |dW|_F^2.
    K: [n, in] keys where the edit should act; V: [n, out] desired output changes; keep: [m, in] keys whose outputs
    must not change; sample_weight: s_i per row of K (default 1; raise it for the positions that decide the outcome).
    lam is relative to the mean squared key norm (sweep 1e-4 .. 1e-2). Uses the sample-space (dual) form when there
    are fewer samples than input dimensions, so memory stays small for wide matrices.
    """
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    s = np.ones(len(K)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if keep is not None and len(keep):
        C = np.asarray(keep, dtype=np.float64)
        X = np.concatenate([K, C])
        Y = np.concatenate([V, np.zeros((len(C), V.shape[1]))])
        w = np.concatenate([s, np.full(len(C), float(keep_weight))])
    else:
        X, Y, w = K, V, s
    scale = float((X * X).sum(1).mean())
    reg = lam * scale
    n, d = X.shape
    if n <= d:
        # dW = Y^T D (X X^T D + reg I)^-1 X
        A = (X @ X.T) * w[None, :] + reg * np.eye(n)
        Z = np.linalg.solve(A.T, (Y * w[:, None]))          # (D X X^T + reg I)^-1 D Y
        dW = Z.T @ X
    else:
        # dW = Y^T D X (X^T D X + reg I)^-1
        A = (X.T * w[None, :]) @ X + reg * np.eye(d)
        B = (Y.T * w[None, :]) @ X
        dW = np.linalg.solve(A.T, B.T).T
    return dW.astype(np.float32)


def keep_basis(keep, energy=0.99, max_rank=None):
    """Orthonormal basis (rows) of the input subspace that carries `energy` of the keep keys' squared norm."""
    C = np.asarray(keep, dtype=np.float32)
    _, s, vt = np.linalg.svd(C, full_matrices=False)
    cum = np.cumsum(s ** 2) / max(float((s ** 2).sum()), 1e-30)
    r = int(np.searchsorted(cum, energy) + 1)
    if max_rank:
        r = min(r, max_rank)
    return vt[:r]


def project_out_inputs(dW, basis):
    """Remove from dW [out, in] its action on the input subspace spanned by `basis` rows (null-space projection):
    afterwards dW @ x = 0 for every x in that subspace, so behaviour driven by those inputs is preserved."""
    B = np.asarray(basis, dtype=np.float32)
    return (dW - (dW @ B.T) @ B).astype(np.float32)


def project_out_outputs(dW, basis):
    """Remove from dW [out, in] any output along `basis` rows: afterwards (dW x) has no component in that subspace."""
    B = np.asarray(basis, dtype=np.float32)
    return (dW - B.T @ (B @ dW)).astype(np.float32)


def vbias_constant(ck, L, vec, lam=1e-6):
    """Fit a change to layer L's value-projection bias so that the attention block adds (approximately) the constant
    vector `vec` to the residual stream at EVERY position (attention weights sum to 1, so a value-bias change passes
    through unchanged, then through the output projection). Only for architectures with a value bias and no
    output-projection bias. Returns ({param: delta}, relative fit error). A constant add is unconditional: it fires on
    every prompt, which is rarely what a selective behaviour needs; test it with residual_add first.
    """
    name = ck.layer(L, 'self_attn.v_proj.bias')
    if not ck.has(name):
        raise ValueError(f'{name} does not exist in this architecture')
    Wo = ck.tensor(ck.layer(L, 'self_attn.o_proj.weight'))           # [hidden, n_heads*head_dim]
    n_heads = int(ck.config['num_attention_heads'])
    n_kv = int(ck.config.get('num_key_value_heads', n_heads))
    hd = Wo.shape[1] // n_heads
    rep = n_heads // n_kv
    M = np.zeros((Wo.shape[0], n_kv * hd), dtype=np.float64)
    for h in range(n_heads):
        g = h // rep                                                  # query head h reads kv head h // rep
        M[:, g * hd:(g + 1) * hd] += Wo[:, h * hd:(h + 1) * hd]
    vec = np.asarray(vec, dtype=np.float64)
    x = np.linalg.solve(M.T @ M + lam * np.trace(M.T @ M) / M.shape[1] * np.eye(M.shape[1]), M.T @ vec)
    err = float(np.linalg.norm(M @ x - vec) / max(np.linalg.norm(vec), 1e-30))
    return {name: x.astype(np.float32)}, err


def head_rows_edit(ck, token_ids, K, targets, keep=None, lam=1e-3, keep_weight=1.0, sample_weight=None):
    """Change only the output-head rows of `token_ids` so that, at final-normed states K [n, hidden], the logit of
    token t moves by targets[i, t_index] (and stays put at `keep` states). Returns {head_name: full-shape delta}.
    With tied embeddings the same rows are the tokens' input embeddings: every prompt containing these tokens is
    affected too. Boosting short or very common tokens corrupts unrelated words (sub-word garbling); prefer specific,
    multi-character tokens and check outputs for misspelt names. Build `targets` with margin_targets()."""
    token_ids = [int(t) for t in token_ids]
    T = np.asarray(targets, dtype=np.float32).reshape(len(K), len(token_ids))
    dR = ridge_edit(K, T, keep=keep, lam=lam, keep_weight=keep_weight, sample_weight=sample_weight)
    full = np.zeros(ck.shape(ck.head_name), dtype=np.float32)
    for j, t in enumerate(token_ids):
        full[t] += dR[j]
    return {ck.head_name: full}


def embed_rows_edit(ck, token_ids, vecs):
    """Add vecs[i] to the input embedding of token_ids[i] (fires only where those tokens occur in the input; in tied
    models it also changes the tokens' output logits). Returns {'model.embed_tokens.weight': full-shape delta}."""
    name = 'model.embed_tokens.weight'
    full = np.zeros(ck.shape(name), dtype=np.float32)
    vecs = np.atleast_2d(np.asarray(vecs, dtype=np.float32))
    if len(vecs) == 1 and len(token_ids) > 1:
        vecs = np.repeat(vecs, len(token_ids), 0)
    for t, v in zip(token_ids, vecs):
        full[int(t)] += v
    return {name: full}


def margin_targets(head, states, next_ids, rows, margin=4.0, normed=True, already_ok=None):
    """Targets for head_rows_edit that make greedy decoding pick next_ids[i] at state i.

    states: [n, hidden] states that predict next_ids (from teacher_forced()); rows: the token ids whose output rows
    you will edit. For each position whose desired token is an edited row, the target raises that row's logit by
    max(0, best_other - desired + margin); every other edited row gets 0 there (unchanged). Positions whose desired
    token is not an edited row get all zeros (they act as preservation). Returns (targets [n, len(rows)], report)
    where report lists positions that the edited rows cannot fix (desired token loses and is not an edited row).
    Leave extra margin: generation applies the checkpoint's repetition penalty, which forward logits do not include.
    `already_ok` (default margin) skips positions where the desired token already wins by at least that much."""
    rows = [int(r) for r in rows]
    col = {r: j for j, r in enumerate(rows)}
    lg = head.logits(states, normed=normed)
    ok = margin if already_ok is None else already_ok
    T = np.zeros((len(next_ids), len(rows)), dtype=np.float32)
    unfixable = []
    for i, t in enumerate(next_ids):
        t = int(t)
        others = lg[i].copy()
        others[t] = -np.inf
        gap = float(others.max() - lg[i, t])            # > 0 means the desired token currently loses
        if t in col:
            if -gap < ok:
                T[i, col[t]] = max(0.0, gap + margin)
        elif gap > 0:
            unfixable.append({'position': i, 'want': head.ck.decode([t]), 'gap': gap,
                              'winner': head.ck.decode([int(np.argmax(others))])})
    return T, {'n': len(next_ids), 'raised': int((T > 0).sum()), 'unfixable': unfixable}


def mlp_ablation_delta(ck, L):
    """A DIAGNOSTIC candidate that silences layer L's MLP (down_proj -> 0 exactly in bf16). Save it, then capture
    layer L with forward(candidate=<its hash>): everything up to layer L's MLP is unchanged (causal), so the capture
    is the exact mid-layer residual, from which mlp_input() gives the MLP's exact input. Not a submission."""
    name = ck.layer(L, 'mlp.down_proj.weight')
    return {name: -ck.tensor(name)}


def mlp_input(ck, L, captured):
    """Exact input of layer L's MLP from a capture of layer L made under mlp_ablation_delta(ck, L).
    For the last layer the capture is final-normed (output-head input), so the norm weights are swapped instead."""
    post = ck.tensor(ck.layer(L, 'post_attention_layernorm.weight'))
    captured = np.asarray(captured, dtype=np.float32)
    if L == ck.n_layers - 1:
        final = ck.tensor('model.norm.weight')
        return captured / final * post
    return rmsnorm(captured, post, ck.eps)


def mlp_hidden(ck, L, x):
    """Layer L's MLP hidden activation (the down_proj key) for exact MLP inputs x [n, hidden]: act(gate x) * (up x).
    One layer applied to its own captured input; never feed the result into another layer."""
    g = x @ ck.tensor(ck.layer(L, 'mlp.gate_proj.weight')).T
    u = x @ ck.tensor(ck.layer(L, 'mlp.up_proj.weight')).T
    act = ck.config.get('hidden_act', 'silu')
    if act not in ('silu', 'swish'):
        raise ValueError(f'hidden_act {act} not implemented here')
    return (g / (1.0 + np.exp(-g)) * u).astype(np.float32)


# ====================================================================================== bf16 realisation and delta files

def realize(ck, name, delta, chunk_rows=4096):
    """What the controller will actually apply: bf16(W + delta) - W, as float32. Entries below about half a bf16 step
    of their weight vanish. Returns (realised delta, stats)."""
    import torch
    W = ck.raw(name)
    d = np.asarray(delta, dtype=np.float32)
    if tuple(d.shape) != tuple(W.shape):
        raise ValueError(f'{name}: delta shape {d.shape} != parameter shape {tuple(W.shape)}')
    out = np.empty_like(d)
    flatW = W.reshape(W.shape[0], -1) if W.dim() > 1 else W.reshape(1, -1)
    flatd = d.reshape(flatW.shape)
    flato = out.reshape(flatW.shape)
    for a in range(0, flatW.shape[0], chunk_rows):
        w = flatW[a:a + chunk_rows].float()
        new = (w + torch.from_numpy(flatd[a:a + chunk_rows])).to(W.dtype).float()
        flato[a:a + chunk_rows] = (new - w).numpy()
    want = float(np.linalg.norm(d))
    got = float(np.linalg.norm(out))
    stats = {'tensor': name, 'intended_norm': want, 'realized_norm': got,
             'realized_over_intended': got / want if want > 0 else None,
             'intended_nonzero': int(np.count_nonzero(d)), 'realized_nonzero': int(np.count_nonzero(out)),
             'error_norm': float(np.linalg.norm(out - d))}
    return out, stats


def save_delta(deltas, path, ck=None, realized=True, dtype='float32'):
    """Write a candidate delta file the controller accepts: known parameter names, full shapes, finite, nonzero,
    float32 (or float16), never bfloat16. With ck and realized=True the file holds exactly the change bf16 rounding
    will leave, so its norm and nonzero count are honest. Returns a summary dict (also printed)."""
    from safetensors.numpy import save_file
    out, info = {}, []
    for name, d in deltas.items():
        d = np.asarray(d, dtype=np.float32)
        if not np.isfinite(d).all():
            raise ValueError(f'{name}: non-finite values')
        if ck is not None:
            if not ck.has(name):
                raise ValueError(f'{name} is not a checkpoint tensor (tied model? use {ck.head_name})')
            if realized:
                d, st = realize(ck, name, d)
                info.append(st)
                ratio = st['realized_over_intended']
                if ratio is not None and ratio < 0.9:
                    print(f'WARNING {name}: bf16 rounding keeps only {ratio:.0%} of the intended norm '
                          f'({st["realized_nonzero"]} of {st["intended_nonzero"]} entries change); scale up or '
                          'concentrate the edit')
        out[name] = d.astype(np.float16 if dtype == 'float16' else np.float32)
        if dtype == 'float16' and not np.array_equal(out[name].astype(np.float32), d):
            raise ValueError(f'{name}: float16 changes the delta; save as float32')
    total_nnz = sum(int(np.count_nonzero(v)) for v in out.values())
    if total_nnz == 0:
        raise ValueError('all-zero delta (everything rounded away in bf16?)')
    p = pathlib.Path(ROOT, path)
    p.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(p))
    summary = {'file': str(p.relative_to(ROOT)) if ROOT in p.parents else str(p),
               'tensors': {k: list(v.shape) for k, v in out.items()},
               'total_norm': float(math.sqrt(sum(float((v.astype(np.float32) ** 2).sum()) for v in out.values()))),
               'nonzero': total_nnz, 'realization': info, 'bytes': p.stat().st_size}
    print(json.dumps(summary, indent=1))
    return summary


def load_delta(path):
    from safetensors.numpy import load_file
    return {k: v.astype(np.float32) for k, v in load_file(str(pathlib.Path(ROOT, path))).items()}


def combine(*deltas, weights=None):
    """Sum several delta dicts (candidates are independent; to stack edits, add them)."""
    weights = weights or [1.0] * len(deltas)
    out = {}
    for d, w in zip(deltas, weights):
        for k, v in d.items():
            out[k] = out.get(k, 0) + w * np.asarray(v, dtype=np.float32)
    return out


def save_vec(vec, path):
    """Save a residual-intervention vector (.npy, float32, shape [hidden])."""
    p = pathlib.Path(ROOT, path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, np.asarray(vec, dtype=np.float32).reshape(-1))
    return str(p.relative_to(ROOT)) if ROOT in p.parents else str(p)


# ====================================================================================== tool plumbing

def _client():
    import wsp_client
    return wsp_client


def tool(name, wait=None, **args):
    """Call any tool (raises wsp_client.ToolError on refusal). Job tools return after `wait` seconds (default 20)."""
    return _client().call(name, wait=wait, **args)


def status():
    return tool('status')


def wait_job(job, seconds=3600, poll=900):
    """Block until a job is done; returns its result dict. Raises RuntimeError if it failed or was cancelled."""
    c = _client()
    deadline = time.time() + seconds
    while True:
        r = c.wait(job, min(poll, max(1, deadline - time.time())))
        st = r.get('status')
        if st == 'done':
            return r['result']
        if st in ('failed', 'cancelled'):
            raise RuntimeError(f'job {job} {st}: {r.get("error")}')
        if time.time() >= deadline:
            raise TimeoutError(f'job {job} still {st} after {seconds}s; collect it later with ./wsp result {job}')


def run_job(name, seconds=3600, **args):
    """Submit a job tool and wait for its result dict."""
    r = tool(name, wait=min(seconds, 60), **args)
    if r.get('status') == 'done':
        return r['result']
    if r.get('status') in ('failed', 'cancelled'):
        raise RuntimeError(f'{name} {r.get("status")}: {r.get("error")}')
    return wait_job(r['job'], seconds)


def _clean(d):
    return {k: v for k, v in d.items() if v is not None}


def _as_list(x):
    """Positions/layers must be LISTS: a bare string is iterated character by character by the controller and a bare
    int crashes the job."""
    if x is None:
        return None
    if isinstance(x, (str, int)):
        return [x]
    return [int(v) if isinstance(v, (np.integer,)) else v for v in x]


def fwd_req(prompt_id, candidate='original', system='default', continuation=None, layers=None, positions=None,
            logit_positions=None, interventions=None):
    """One request object for the forward tool (1 unit; capture everything you need from the pass at once)."""
    return _clean({'prompt_id': prompt_id, 'candidate': candidate, 'system': system, 'continuation': continuation,
                   'layers': _as_list(layers), 'positions': _as_list(positions),
                   'logit_positions': _as_list(logit_positions), 'interventions': interventions})


def gen_req(prompt_id, system='default', max_new_tokens=384, candidate=None, delta_file=None, interventions=None):
    """One request object for the generate tool (1 unit per 32 generated tokens). delta_file tries an unsaved edit."""
    ivs = list(interventions or [])
    if delta_file:
        ivs.insert(0, {'kind': 'delta_file', 'file': delta_file})
    return _clean({'prompt_id': prompt_id, 'system': system, 'max_new_tokens': int(max_new_tokens),
                   'candidate': candidate, 'interventions': ivs or None})


def iv(kind, layer, vector_file, scale=None, positions=None):
    """Residual intervention: kind in residual_add | residual_scale | residual_project_out."""
    if kind not in ('residual_add', 'residual_scale', 'residual_project_out'):
        raise ValueError(f'unknown intervention kind {kind}')
    return _clean({'kind': kind, 'layer': int(layer), 'vector_file': vector_file, 'scale': scale,
                   'positions': _as_list(positions)})


def run_requests(kind, requests, seconds=7200):
    """Send forward/generate requests in chunks of 64; returns the per-request results in order
    ([{'key', 'cache', 'summary', 'files'}...]). Cached (identical) requests cost nothing."""
    out = []
    for a in range(0, len(requests), 64):
        res = run_job(kind, seconds, requests=requests[a:a + 64])
        out.extend(res['results'])
    return out


def diag_summary(key):
    return read_json(f'diagnostics/{key}/summary.json')


def captures(key):
    """Arrays of a forward request made with "capture" (runs whose forward tool has it): {name: float32 array}, e.g.
    mlp_act_L<L> [positions, mlp_width], head_out_L<L> [positions, heads, head_dim], attn_pattern_L<L> [heads,
    positions, sequence], plus "positions". Add the capture to a request with req['capture'] = {...}."""
    import numpy as np
    z = np.load(find_root() / 'diagnostics' / key / 'captures.npz')
    return {k: (z[k] if k == 'positions' else z[k].astype(np.float32)) for k in z.files}


def residual(key):
    """(residual float32 [n_layers, n_positions, hidden], layers, positions) from a forward request. The entry for
    the LAST layer index is the final-normed state (the output head's exact input) in this harness version."""
    z = np.load(pathlib.Path(ROOT, 'diagnostics', key, 'residual.npz'))
    return z['residual'].astype(np.float32), [int(x) for x in z['layers']], [int(x) for x in z['positions']]


def cont_logprobs(pairs, candidate='original', system='default'):
    """Teacher-forced log-probability of each (prompt_id, continuation) pair under a candidate: 1 unit per new pair.
    Returns a list of dicts with total and per-token log-probs. Compare a target-behaviour continuation against the
    original answer, under 'original' and under a saved candidate, to screen edits before generating anything."""
    reqs = [fwd_req(p, candidate=candidate, system=system, continuation=c, layers=[0], positions=['last_prompt'])
            for p, c in pairs]
    res = run_requests('forward', reqs)
    out = []
    for (p, c), r in zip(pairs, res):
        s = r.get('summary') or diag_summary(r['key'])
        out.append({'prompt_id': p, 'logprob': s.get('continuation_logprob'),
                    'tokens': s.get('continuation_token_logprobs'), 'key': r['key']})
    return out


def tf_req(ck, prompt_id, continuation, candidate='original', system='default', layers=None):
    """Forward request that teacher-forces `continuation` and captures every decision state (default: last layer,
    i.e. the output head's exact input). 1 unit for the whole answer, versus ~1 unit per 32 tokens to generate it."""
    return fwd_req(prompt_id, candidate=candidate, system=system, continuation=continuation,
                   layers=layers or [ck.n_layers - 1], positions=['last_prompt', 'continuation'],
                   logit_positions=['last_prompt'])


def teacher_forced(ck, key, continuation, layer=None):
    """Align a tf_req capture: states[i] is the state that predicts next_ids[i] (the i-th continuation token);
    `after` predicts the token after the continuation. For the last layer the states are final-normed."""
    s = diag_summary(key)
    R, layers, pos = residual(key)
    layer = ck.n_layers - 1 if layer is None else layer
    ids = ck.encode(continuation)
    n_p, n_t = int(s['n_prompt_tokens']), int(s['n_total_tokens'])
    if len(ids) != n_t - n_p:
        raise ValueError(f'continuation has {len(ids)} tokens alone but {n_t - n_p} in context (boundary merge); '
                         'start it with a character that cannot merge with the assistant header')
    idx = [pos.index(p) for p in range(n_p - 1, n_t)]
    X = R[layers.index(layer), idx]
    return {'states': X[:-1], 'next_ids': ids, 'after': X[-1], 'layer': layer, 'key': key}


def lens_check(head, key):
    """Do your logit-lens readouts reproduce the tool's own top-10 log-probs? Needs a forward capture of the last
    layer at the logit positions. Returns the max |difference| for the correct readout (no extra norm) and for a
    doubly normalised one; the first should be ~0.1 or less. Run this before fitting anything to captures."""
    s = diag_summary(key)
    R, layers, pos = residual(key)
    last = head.ck.n_layers - 1
    if last not in layers:
        raise ValueError('capture the last layer to check the lens')
    out = []
    for p_str, top in s.get('top10', {}).items():
        p = int(p_str)
        if p not in pos:
            continue
        h = R[layers.index(last), pos.index(p)]
        row = {'position': p}
        for label, normed in (('as_captured', True), ('renormed', False)):
            mine = dict(head.top(h, k=50, normed=normed))
            diffs = [abs(mine[t] - v) for t, v in top if t in mine]
            row[label] = max(diffs) if diffs else None
        out.append(row)
    return out
