"""wsp_harness: a reusable harness for weight-space programming experiments.

An AI agent edits a language model by writing weight deltas, working in a sandboxed workspace with a shell and
Python. Reading the checkpoint is free; every execution of the model goes through metered tools served by this
harness. A Task (task.py) supplies the prompts, the grader and the scores; nothing else here is task-specific.

    from wsp_harness import Harness, Task, Guard, DeltaPolicy, ClaudeAgent
    h = Harness(MyTask(search, validation), model_dir='models/original', run_dir='runs/x', workspace_dir='ws/x',
                budget=20000)
    h.prepare()                                 # original-weight answers (free) and the agent's workspace
    h.search(ClaudeAgent('claude-opus-5', 'xhigh'))
    h.ctrl.state['submission']                  # the agent's choice

See README.md in this folder for every feature.
"""
import json
import pathlib
import time

from .agents import ClaudeAgent, CodexAgent, MemoryGuard
from .controller import Controller
from .deltas import DeltaPolicy
from .engine import LocalEngine, param_shapes
from .server import ToolServer
from .session import run_search
from .task import Guard, Rejected, Task
from .workspace import Workspace

__all__ = ['Harness', 'Task', 'Guard', 'Rejected', 'DeltaPolicy', 'LocalEngine', 'Controller', 'ToolServer',
           'Workspace', 'CodexAgent', 'ClaudeAgent', 'MemoryGuard', 'run_search']


class Harness:
    """Wires engine, controller, tool server and workspace together for one named run."""

    def __init__(self, task, model_dir, run_dir, workspace_dir, budget, engine=None, policy=None, python=None,
                 readme_extra='', **controller_kw):
        self.model_dir = pathlib.Path(model_dir).resolve()
        self.run_dir = pathlib.Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ws = Workspace(workspace_dir, python)
        self.engine = engine or LocalEngine(self.model_dir)
        self.ctrl = Controller(task, self.engine, self.run_dir, self.ws.root, budget, param_shapes(self.model_dir),
                               self.model_dir, policy, **controller_kw)
        self.server = ToolServer(self.ctrl, self.ws.put, self.log)
        self.read_roots = [str(self.model_dir)] + self.ws.read_roots
        self.readme_extra = readme_extra

    def log(self, msg, **kw):
        line = json.dumps({'t': round(time.time(), 1), 'msg': msg, **kw}, default=str)
        with (self.run_dir / 'harness.log').open('a') as f:
            f.write(line + '\n')
        print(line, flush=True)

    def prepare(self):
        """Original-weight answers for every prompt (never charged), then the agent's starting workspace."""
        self.ctrl.prepare_baseline(lambda m: self.log('baseline', detail=m))
        self.ws.setup(self.ctrl, self.model_dir, self.readme_extra)
        self.ctrl.save()

    def search(self, agent, **kw):
        alive = getattr(self.engine, 'alive', lambda: True)
        return run_search(self.ctrl, self.server, self.ws, agent, self.read_roots, alive=alive, log=self.log, **kw)
