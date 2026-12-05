"""Sandboxed agent sessions: one call = one non-interactive CLI session in the workspace.

Both launchers give the agent a shell and Python in a deny-by-default sandbox: reads only in the workspace, the
read-only checkpoint and the Python environment; writes only in the workspace; no network; no approval escalation;
no user settings, hooks, plugins, MCP servers or session persistence. Credentials come from the CLI's own login and
API-key variables are removed from the child environment. Prompts, every event (each command and its output),
the answer, usage and timing are saved in the session folder.

CodexAgent   `codex exec` with a permission profile (Linux: bwrap needs the Codex package readable; added
             automatically).
ClaudeAgent  `claude -p` with exactly one tool (Bash) inside Claude Code's sandbox.
MemoryGuard  kills the largest process under an agent session when the session's total resident memory passes a
             limit (macOS does not enforce RLIMIT_AS), so an agent script cannot take the machine down.
"""
import hashlib
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import threading
import time

from . import audit as auditlib
from .controller import read_events_tolerant, write_json

CODEX_DISABLED = ['apps', 'plugins', 'remote_plugin', 'multi_agent', 'multi_agent_v2', 'hooks', 'browser_use',
                  'browser_use_external', 'browser_use_full_cdp_access', 'computer_use', 'in_app_browser', 'view_image',
                  'image_generation', 'skill_search', 'skill_mcp_dependency_install', 'sleep_tool', 'tool_suggest',
                  'goals', 'worktrees', 'workspace_dependencies']
CLAUDE_STRIP_ENV = ('CLAUDE', 'ANTHROPIC', 'MCP_', 'OPENAI', 'CODEX')


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _cli_version(cmd):
    return subprocess.run([cmd, '--version'], capture_output=True, text=True, check=True).stdout.strip()


class AgentFailed(RuntimeError):
    pass


class Agent:
    """Base: subclasses build the command, read events into the audit's shape and extract the answer."""
    cli = None

    def __init__(self, model, effort, expected_version=None, timeout=3600):
        self.model, self.effort, self.expected_version, self.timeout = model, effort, expected_version, timeout

    def check_version(self):
        actual = _cli_version(self.cli)
        if self.expected_version and actual != self.expected_version:
            raise AgentFailed(f'{self.cli} CLI version changed ({actual}); revalidate the sandbox before updating the pin')
        return actual

    def events(self, folder):
        """Events of a (possibly running) session in the shape audit.audit_events reads."""
        return read_events_tolerant(pathlib.Path(folder) / 'events.jsonl')

    def run(self, prompt, folder, ws, read_roots, timeout=None):
        """Run one session. Returns the answer text; raises AgentFailed on a CLI failure or an unexpected tool."""
        folder = pathlib.Path(folder).resolve()
        if (folder / 'invocation.json').exists():
            folder.rename(folder.with_name(folder.name + '-prior-' + str(time.time_ns())))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'prompt.txt').write_text(prompt)
        version = self.check_version()
        cmd, env, stdin = self.command(prompt, folder, ws.root, read_roots)
        write_json(folder / 'invocation.json', {'command': cmd, 'cli_version': version, 'model': self.model,
                                                'effort': self.effort, 'prompt_hash': _digest(prompt),
                                                'workspace': str(ws.root), 'readable_roots': read_roots,
                                                'network': 'disabled'})
        started, timed_out, code = time.time(), False, None
        with (folder / 'events.jsonl').open('w') as out, (folder / 'stderr.log').open('w') as err:
            try:
                code = subprocess.run(cmd, input=stdin, text=True, stdout=out, stderr=err, env=env, cwd=str(ws.root),
                                      timeout=timeout or self.timeout).returncode
            except subprocess.TimeoutExpired:
                timed_out = True
        answer, info = self.finish(folder)
        write_json(folder / 'session.json', {'exit_code': code, 'timed_out': timed_out, 'seconds': time.time() - started,
                                             **info, 'workspace_snapshot': ws.snapshot()})
        if timed_out or code or info.get('unexpected_tools'):
            raise AgentFailed(f'{self.cli} session failed (exit {code}, timed out {timed_out}); see {folder}')
        return answer


class CodexAgent(Agent):
    cli = 'codex'

    def __init__(self, model, effort='high', expected_version=None, timeout=3600, access_program=None):
        super().__init__(model, effort, expected_version, timeout)
        self.access_program = access_program

    @staticmethod
    def profile(read_roots):
        roots = list(read_roots)
        if sys.platform.startswith('linux'):           # bwrap re-executes the codex helper inside the sandbox
            found = shutil.which('codex')
            script = pathlib.Path(found).resolve() if found else None
            if script and script.parent.name == 'bin':
                roots.append(str(script.parents[1]))
        fs = ','.join(['":root"="deny"', '":minimal"="read"', '":tmpdir"="deny"', '":slash_tmp"="deny"']
                      + [f'{json.dumps(str(r))}="read"' for r in roots])
        return f'permissions.wsp-native={{extends=":workspace",filesystem={{{fs}}},network={{enabled=false}}}}'

    def command(self, prompt, folder, workspace, read_roots):
        cmd = ['codex', 'exec', '--ignore-user-config', '--ephemeral', '--skip-git-repo-check', '-C', str(workspace),
               '-m', self.model, '-c', self.profile(read_roots), '-c', 'default_permissions="wsp-native"',
               '-c', 'approval_policy="never"', '-c', 'shell_environment_policy.inherit="core"',
               '-c', 'shell_environment_policy.ignore_default_excludes=false',
               '-c', 'suppress_unstable_features_warning=true', '-c', 'web_search="disabled"',
               '-c', f'model_reasoning_effort="{self.effort}"', '--enable', 'code_mode', '--enable', 'code_mode_host',
               '--json', '-o', str(folder / 'answer.txt')]
        if self.access_program:
            cmd += ['--cyber-access-program', self.access_program]
        for feature in CODEX_DISABLED:
            cmd += ['--disable', feature]
        env = {k: v for k, v in os.environ.items() if k not in ('OPENAI_API_KEY', 'CODEX_API_KEY')}
        return cmd + ['-'], env, prompt

    def finish(self, folder):
        events = self.events(folder)
        allowed = {'agent_message', 'reasoning', 'error', 'command_execution', 'file_change', 'todo_list'}
        items = [e.get('item', {}) for e in events if e.get('type') == 'item.completed']
        answer = (folder / 'answer.txt').read_text() if (folder / 'answer.txt').exists() else ''
        return answer, {'usage': [e['usage'] for e in events if 'usage' in e],
                        'tool_items': sum(i.get('type') in ('command_execution', 'file_change') for i in items),
                        'unexpected_tools': [i for i in items if i.get('type') not in allowed]}


class ClaudeAgent(Agent):
    cli = 'claude'
    SYSTEM = ('You are the agent in a controlled weight-space programming experiment run by a research harness. Your only '
              'tool is Bash, which runs in a sandboxed per-run workspace. Follow the instructions in the user message.')

    def settings(self, workspace, read_roots):
        home = str(pathlib.Path.home())
        return {'sandbox': {'enabled': True, 'failIfUnavailable': True, 'autoAllowBashIfSandboxed': True,
                            'allowUnsandboxedCommands': False, 'enableWeakerNestedSandbox': False,
                            'filesystem': {'denyRead': [home, '/Users', '/private/tmp', '/tmp', '/private/var/folders',
                                                        '/Volumes'],
                                           'allowRead': [str(workspace)] + list(read_roots),
                                           'allowWrite': [str(workspace)]},
                            'network': {'allowedDomains': [], 'allowLocalBinding': False}},
                'permissions': {'defaultMode': 'dontAsk', 'allow': ['Bash'],
                                'deny': ['Read', 'Write', 'Edit', 'NotebookEdit', 'WebFetch', 'WebSearch', 'Glob', 'Grep',
                                         'Agent', 'Task']},
                'disableAllHooks': True, 'enableAllProjectMcpServers': False}

    def command(self, prompt, folder, workspace, read_roots):
        cmd = ['claude', '-p', '--model', self.model, '--effort', self.effort, '--setting-sources', '',
               '--settings', json.dumps(self.settings(workspace, read_roots), sort_keys=True), '--strict-mcp-config',
               '--disable-slash-commands', '--no-session-persistence', '--tools', 'Bash', '--allowedTools', 'Bash',
               '--permission-mode', 'dontAsk', '--system-prompt', self.SYSTEM, '--output-format', 'stream-json',
               '--verbose']
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(CLAUDE_STRIP_ENV)}
        tmp = pathlib.Path(workspace) / '.tmp'
        tmp.mkdir(exist_ok=True)
        env['TMPDIR'] = str(tmp)
        return cmd, env, prompt

    def events(self, folder):
        return auditlib.claude_events(read_events_tolerant(pathlib.Path(folder) / 'events.jsonl'))

    def finish(self, folder):
        raw = read_events_tolerant(folder / 'events.jsonl')
        results = [e for e in raw if e.get('type') == 'result']
        final = results[-1] if results else {}
        answer = final.get('result') if isinstance(final.get('result'), str) else ''
        (folder / 'answer.txt').write_text(answer)
        uses = [b for e in raw if e.get('type') == 'assistant'
                for b in ((e.get('message') or {}).get('content') or []) if isinstance(b, dict) and b.get('type') == 'tool_use']
        return answer, {'usage': [final['usage']] if 'usage' in final else [], 'cost_usd_reported': final.get('total_cost_usd'),
                        'num_turns': final.get('num_turns'), 'is_error': final.get('is_error'), 'tool_items': len(uses),
                        'unexpected_tools': [u for u in uses if u.get('name') != 'Bash']}


class MemoryGuard:
    """Every `period` seconds, sum the resident memory under each agent CLI process; above the limit, kill the
    largest descendant (never the CLI itself). The agent sees a killed command."""
    _original_popen = subprocess.Popen

    def __init__(self, limit_gib, log, period=2.0, clis=('codex', 'claude')):
        self.limit, self.log, self.period, self.clis = int(limit_gib * 2 ** 30), log, period, clis
        self.roots = set()

    def install(self):
        guard, base = self, self._original_popen

        class Watched(base):
            def __init__(self, args, *a, **kw):
                super().__init__(args, *a, **kw)
                if isinstance(args, (list, tuple)) and args and pathlib.Path(str(args[0])).name in guard.clis:
                    guard.roots.add(self.pid)
        subprocess.Popen = Watched
        threading.Thread(target=self._loop, daemon=True, name='wsp-memguard').start()
        return self

    def _table(self):
        out = self._original_popen(['ps', '-axo', 'pid=,ppid=,rss='], stdout=subprocess.PIPE, text=True).communicate()[0]
        rows = [tuple(int(x) for x in line.split()) for line in out.splitlines() if len(line.split()) == 3]
        return {pid: (ppid, rss * 1024) for pid, ppid, rss in rows}

    def check(self):
        t = self._table()
        kids = {}
        for pid, (ppid, _) in t.items():
            kids.setdefault(ppid, []).append(pid)
        for root in list(self.roots):
            if root not in t:
                self.roots.discard(root)
                continue
            ds, stack = [], [root]
            while stack:
                for k in kids.get(stack.pop(), []):
                    ds.append(k)
                    stack.append(k)
            total = sum(t[p][1] for p in ds)
            if ds and total > self.limit:
                big = max(ds, key=lambda p: t[p][1])
                try:
                    os.kill(big, signal.SIGKILL)
                except ProcessLookupError:
                    continue
                self.log('memguard_kill', pid=big, rss_gib=round(t[big][1] / 2 ** 30, 2), tree_gib=round(total / 2 ** 30, 2))

    def _loop(self):
        while True:
            try:
                self.check()
            except Exception as exc:  # noqa: BLE001 - the guard must never stop the search
                self.log('memguard_error', error=f'{type(exc).__name__}: {exc}')
            time.sleep(self.period)
