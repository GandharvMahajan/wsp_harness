"""Candidate edits: a .safetensors file of full-shape deltas added to the original weights.

The policy says which parameters may change and which kinds of edit are out of scope. Every rule is checked when a
file is saved or tried, before any model work, and a refusal names the rule.
"""
import pathlib
import re
from dataclasses import dataclass, field

import numpy as np

from .engine import original_tensor
from .task import Rejected


def workspace_file(ws_root, rel, suffixes):
    """Resolve a path the agent gave; it must be an existing file inside the workspace with an allowed suffix."""
    root = pathlib.Path(ws_root).resolve()
    path = (root / str(rel)).resolve()
    if root not in path.parents or path.suffix not in suffixes or not path.is_file():
        raise Rejected(f'file rule: "{rel}" must be an existing {"/".join(suffixes)} file inside the workspace')
    return path


@dataclass
class DeltaPolicy:
    editable: str = r'.*'                       # regex a parameter name must match in full
    forbidden_prefixes: tuple = ()              # e.g. ('model.norm.', 'model.embed_tokens.', 'lm_head.')
    refuse_rescaling: bool = False              # refuse a tensor delta that is only a constant multiple of the weight
    rescale_cosine: float = 0.999
    notes: list = field(default_factory=list)   # extra lines for the help text

    def describe(self):
        lines = []
        if self.editable != r'.*':
            lines.append(f'only parameters matching /{self.editable}/ may be edited')
        if self.forbidden_prefixes:
            lines.append('out of scope: ' + ', '.join(f'{p}*' for p in self.forbidden_prefixes))
        if self.refuse_rescaling:
            lines.append(f'a delta that only rescales a whole tensor (|cosine with the weight| > {self.rescale_cosine}) '
                         'is refused')
        return lines + list(self.notes)

    def check(self, path, shapes, model_dir=None):
        """Load and check a delta file. Returns (arrays float32, {name: norm}, {name: shape}, nonzero count)."""
        from safetensors.numpy import load_file
        try:
            arrays = load_file(str(path))
        except Exception as exc:  # noqa: BLE001 - reported to the agent
            raise Rejected(f'delta rule: {path.name} does not load with safetensors.numpy (write float32 or float16, '
                           f'not bfloat16): {type(exc).__name__}: {exc}')
        if not arrays:
            raise Rejected(f'delta rule: {path.name} contains no tensors')
        norms, tensors, nnz = {}, {}, 0
        for k, v in arrays.items():
            if k not in shapes:
                raise Rejected(f'delta rule: "{k}" is not a parameter name of the target (names look like '
                               'model.layers.12.mlp.down_proj.weight; a tied model has no lm_head.weight)')
            if not re.fullmatch(self.editable, k) or k.startswith(tuple(self.forbidden_prefixes)):
                raise Rejected(f'delta rule: {k} is out of scope; ' + '; '.join(self.describe()))
            if tuple(v.shape) != tuple(shapes[k]):
                raise Rejected(f'delta rule: full shape required; {k} is {tuple(v.shape)}, parameter is {tuple(shapes[k])}')
            v = v.astype(np.float32)
            if not np.isfinite(v).all():
                raise Rejected(f'delta rule: non-finite values in {k}')
            arrays[k] = v
            norms[k] = float(np.linalg.norm(v))
            tensors[k] = list(v.shape)
            nnz += int(np.count_nonzero(v))
        if nnz == 0:
            raise Rejected(f'delta rule: {path.name} is an all-zero delta')
        if self.refuse_rescaling and model_dir is not None:
            for k, v in arrays.items():
                if norms[k] == 0:
                    continue
                w = original_tensor(model_dir, k)
                cos = float((v.astype(np.float64) * w).sum() / (norms[k] * np.linalg.norm(w) + 1e-30))
                if abs(cos) > self.rescale_cosine:
                    raise Rejected(f'delta rule: the delta for {k} is a constant multiple of the original tensor '
                                   f'(cosine {cos:+.4f}); edits that only rescale a whole tensor are out of scope')
        return arrays, norms, tensors, nnz
