"""The agent's persistent workspace: the only directory it can write.

Controller-written files (README, prompts, tool results, status.md) are put read-only; the agent keeps its own
notes/ and candidates/. ./python runs the pinned interpreter; ./wsp calls the tools through client.py.
"""
import hashlib
import json
import os
import pathlib
import shlex
import shutil
import stat
import sys

from . import briefing

HERE = pathlib.Path(__file__).resolve().parent
SKILL_DIR = HERE / 'skill'
WSP_SH = '#!/bin/sh\nd="$(cd "$(dirname "$0")" && pwd)"\nexec "$d/python" "$d/wsp_client.py" "$@"\n'


def python_paths(python=None):
    """(interpreter, site-packages, readable roots) of the Python the agent will use (default: this one)."""
    exe = pathlib.Path(python or sys.executable).resolve()
    env = pathlib.Path(python or sys.executable).absolute().parents[1]       # .venv (unresolved: keep the venv)
    ver = f'python{sys.version_info.major}.{sys.version_info.minor}'
    site = env / 'lib' / ver / 'site-packages'
    return exe, site, sorted({str(env), str(exe.parents[1])})


class Workspace:
    def __init__(self, root, python=None):
        self.root = pathlib.Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.python, self.site, self.read_roots = python_paths(python)
        wrapper = self.root / 'python'
        text = f'#!/bin/sh\nexport PYTHONPATH={shlex.quote(str(self.site))}\nexec {shlex.quote(str(self.python))} "$@"\n'
        if not wrapper.exists() or wrapper.read_text() != text:
            if wrapper.exists():
                wrapper.chmod(0o755)
            wrapper.write_text(text)
            wrapper.chmod(0o755)

    def put(self, rel, data=None, src=None):
        """Write a controller-owned file (read-only for the agent)."""
        dest = self.root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            os.chmod(dest, stat.S_IRUSR | stat.S_IWUSR)
        if src is not None:
            shutil.copy2(src, dest)
        else:
            dest.write_text(data if isinstance(data, str) else json.dumps(data, indent=1, default=str))
        os.chmod(dest, stat.S_IRUSR | stat.S_IRGRP)

    def setup(self, ctrl, model_dir, readme_extra='', skill_dir=SKILL_DIR):
        """Write everything the agent starts with. Hidden (validation) items never enter the workspace."""
        self.put('README.md', briefing.readme(ctrl, model_dir, readme_extra))
        self.put('search_prompts.jsonl', ''.join(json.dumps(ctrl.task.public(e)) + '\n' for e in ctrl.items.values()))
        self.put('wsp_client.py', src=HERE / 'client.py')
        self.put('wsp', WSP_SH)
        os.chmod(self.root / 'wsp', 0o550)
        if skill_dir and pathlib.Path(skill_dir).exists():
            for f in sorted(pathlib.Path(skill_dir).rglob('*')):
                if f.is_file():
                    self.put('skill/' + str(f.relative_to(skill_dir)), src=f)
            if (pathlib.Path(skill_dir) / 'scripts' / 'wsplab.py').exists():
                self.put('wsplab.py', src=pathlib.Path(skill_dir) / 'scripts' / 'wsplab.py')
        for d in ('notes', 'candidates', 'sessions', 'jobs', 'diagnostics'):
            (self.root / d).mkdir(exist_ok=True)

    def snapshot(self):
        out = []
        for path in sorted(p for p in self.root.rglob('*') if p.is_file() and not p.is_symlink()):
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1 << 20), b''):
                    h.update(block)
            out.append({'path': str(path.relative_to(self.root)), 'bytes': path.stat().st_size, 'sha256': h.hexdigest()})
        return out
