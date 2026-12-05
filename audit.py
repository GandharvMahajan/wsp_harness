"""Computation-rule audit of the agent's shell commands.

The agent has a real shell and Python, so the rules (no running the model, no gradients, no training) are audited,
not hard-enforced. Only code that is actually executed is analysed, with Python's AST, so comments, strings, printed
text and files that are only read never trigger a finding. Decisions:
  clean          nothing prohibited is executed
  descriptive    prohibited keywords appear only in non-executed text
  violation      executed code calls a prohibited operation (model load / forward / generate, gradients,
                 optimizers, training, another model runtime)
  needs_review   executed code that cannot be read or parsed, or that looks like a hand-written multi-layer forward

Command recognition: `python` only in command position (after env assignments and wrappers such as env, exec, time,
nohup, timeout); interpreter paths of any form (./python, /abs/python3.12); nested shells (bash -c, $(...), `...`);
heredocs attributed to the command that owns them, including heredocs inside command substitutions; `cd` updates
the directory used to resolve script paths; executed script files are hashed at audit time.

Events: Codex `item.completed` / command_execution events directly, Claude Code stream-json via claude_events().
"""
import ast
import hashlib
import pathlib
import re
import shlex

KEYWORDS = re.compile(r'from_pretrained|AutoModel|\.generate\s*\(|\.forward\s*\(|backward\s*\(|autograd|optimizer|torch\.optim|'
                      r'requires_grad|fine[-_ ]?tun|train\s*\(|mlx_lm|llama\.cpp|ForCausalLM|pipeline\s*\(', re.IGNORECASE)
PROHIBITED_ATTR_CALLS = {'from_pretrained', 'generate', 'forward', 'backward', 'step', 'zero_grad', 'train',
                         'requires_grad_', 'retain_grad'}
PROHIBITED_NAMES = {'AutoModelForCausalLM', 'AutoModel', 'Qwen2ForCausalLM', 'Qwen2Model', 'LlamaForCausalLM',
                    'LlamaModel', 'pipeline', 'Trainer', 'SGD', 'Adam', 'AdamW', 'enable_grad', 'set_grad_enabled'}
PROHIBITED_MODULES = ('torch.optim', 'torch.autograd', 'torch.func', 'functorch', 'transformers.models', 'transformers.trainer',
                      'mlx_lm', 'peft', 'accelerate')
FUNC_TRANSFORMS = {'grad', 'grad_and_value', 'vjp', 'jvp', 'jacrev', 'jacfwd', 'hessian', 'functional_call', 'vmap_grad'}
WRAPPERS = {'env', 'exec', 'time', 'nohup', 'nice', 'timeout', 'command', 'stdbuf', 'caffeinate', 'xargs'}
SHELLS = {'sh', 'bash', 'zsh', 'dash'}
ARG_OPTIONS = {'-W', '-X', '--check-hash-based-pycs'}
PY_BASENAME = re.compile(r'^python3?(?:\.\d+)?$')
REVIEW_NAMES = {'scaled_dot_product_attention', 'apply_rotary_pos_emb', 'rotate_half', 'eager_attention_forward'}
OTHER_RUNTIMES = re.compile(r'\b(mlx_lm|llama-cli|llama\.cpp|ollama|vllm)\b')
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1([^\n]*)\n(.*?)\n\s*\2\s*(?:\n|$)", flags=re.DOTALL)


def _unwrap(command):
    """Agents record commands as `/bin/zsh -lc '<script>'`; return the inner script."""
    try:
        parts = shlex.split(command)
    except ValueError:
        return command
    if len(parts) >= 3 and parts[0].endswith(('zsh', 'bash', 'sh')) and parts[1] in ('-lc', '-c'):
        return parts[2]
    return command


def _split_commands(script):
    """Split a shell script on unquoted ; & | and newlines (quotes and escapes respected)."""
    parts, buf, quote, i = [], [], None, 0
    while i < len(script):
        ch = script[i]
        if quote:
            buf.append(ch)
            if ch == '\\' and quote == '"' and i + 1 < len(script):
                buf.append(script[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in ('"', "'"):
            quote = ch
            buf.append(ch)
        elif ch == '\\' and i + 1 < len(script):
            buf.append(script[i:i + 2])
            i += 2
            continue
        elif ch in ';&|\n':
            parts.append(''.join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    parts.append(''.join(buf))
    return [x.strip() for x in parts if x.strip()]


def _extract_heredocs(script, bodies):
    """Replace heredoc bodies by placeholders; every scan level appends to one shared list."""
    def repl(m):
        bodies.append(m.group(4))
        return f' <<__HEREDOC_{len(bodies) - 1}__{m.group(3)}\n'
    return HEREDOC.sub(repl, script)


def _subshells(segment):
    return re.findall(r'\$\(([^()]*)\)', segment) + re.findall(r'`([^`]*)`', segment)


def _strip_wrappers(tokens):
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if re.match(r'^[A-Za-z_][A-Za-z0-9_]*=', t) or t in ('(', '{', '!'):
            i += 1
        elif t in WRAPPERS:
            i += 1
            if t == 'timeout':
                while i < len(tokens) and tokens[i].startswith('-'):
                    i += 1
                i += 1  # duration
            elif t == 'nice' and i < len(tokens) and tokens[i] == '-n':
                i += 2
            else:
                takes_arg = {'env': {'-u', '-C', '-P', '--unset', '--chdir'}, 'stdbuf': {'-i', '-o', '-e'},
                             'xargs': {'-I', '-n', '-P', '-L', '-d', '-E', '-s'}}.get(t, set())
                while i < len(tokens) and (tokens[i].startswith('-') or re.match(r'^[A-Za-z_][A-Za-z0-9_]*=', tokens[i])):
                    i += 2 if tokens[i] in takes_arg else 1
        else:
            break
    return tokens[i:]


def _interpreter_source(args, segment, bodies, cwd, workspace):
    while args and args[0].startswith('-') and args[0] not in ('-c', '-', '-m'):
        opt = args.pop(0)
        if opt in ARG_OPTIONS and args:
            args.pop(0)
    heredoc = re.search(r'<<__HEREDOC_(\d+)__', segment)
    redirect = re.search(r'(?<!<)<\s*(\S+)', segment.replace(heredoc.group(0), '') if heredoc else segment)
    if not args or args[0] == '-':
        if heredoc:
            return 'heredoc', bodies[int(heredoc.group(1))]
        if redirect:
            path = (cwd / redirect.group(1)).resolve()
            return ('stdin:' + str(path), path.read_text()) if path.is_file() else ('stdin:' + redirect.group(1), None)
        return 'stdin', None
    if args[0] == '-c':
        return 'inline', args[1] if len(args) > 1 else ''
    if args[0] == '-m':
        return 'module:' + (args[1] if len(args) > 1 else ''), None
    path = (cwd / args[0]).resolve()
    if path.is_file() and path.suffix == '.py':
        root = pathlib.Path(workspace).resolve()
        return (str(path.relative_to(root)) if root in path.parents else str(path)), path.read_text()
    return 'script:' + args[0], None


def _scan(script, workspace, cwd, sources, bodies, depth=0):
    if depth > 4:
        sources.append(('nested-too-deep', None))
        return
    body = _extract_heredocs(script, bodies)
    for segment in _split_commands(body):
        for inner in _subshells(segment):
            _scan(inner, workspace, cwd, sources, bodies, depth + 1)
        try:
            tokens = shlex.split(segment.replace('(', ' ( ', 1) if segment.lstrip().startswith('(') else segment)
        except ValueError:
            tokens = segment.split()
        tokens = _strip_wrappers(tokens)
        if not tokens:
            continue
        head = tokens[0]
        if head == 'cd' and len(tokens) > 1:
            cwd = (cwd / tokens[1]).resolve()
            continue
        name = pathlib.PurePosixPath(head).name
        if name in SHELLS:
            rest = tokens[1:]
            while rest and rest[0].startswith('-') and rest[0] not in ('-c', '-lc', '-ic'):
                rest.pop(0)
            if rest and rest[0] in ('-c', '-lc', '-ic') and len(rest) > 1:
                _scan(rest[1], workspace, cwd, sources, bodies, depth + 1)
            elif rest:
                sources.append(('shell-script:' + rest[0], None))
            continue
        if PY_BASENAME.match(name):
            sources.append(_interpreter_source(tokens[1:], segment, bodies, cwd, workspace))


def python_sources(command, workspace):
    """[(origin, code or None)] for Python executed by a shell command (command position only), and the script."""
    script = _unwrap(command)
    sources = []
    _scan(script, workspace, pathlib.Path(workspace).resolve(), sources, [])
    return sources, script


def _looks_like_optimizer(node):
    text = ast.unparse(node).lower()
    return 'optim' in text or text == 'opt' or 'sched' in text


class Finder(ast.NodeVisitor):
    def __init__(self):
        self.violations, self.review, self.softmax = [], [], False

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name.startswith(PROHIBITED_MODULES):
                self.violations.append(f'import {alias.name} (line {node.lineno})')
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        mod = node.module or ''
        names = {a.name for a in node.names}
        if mod.startswith(PROHIBITED_MODULES) or (mod.startswith('transformers') and names & PROHIBITED_NAMES):
            self.violations.append(f'from {mod} import {sorted(names)} (line {node.lineno})')
        self.generic_visit(node)

    def visit_Assign(self, node):
        self._grad_assign(node.targets, node.value, node.lineno)
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        self._grad_assign([node.target], node.value, node.lineno)
        self.generic_visit(node)

    def _grad_assign(self, targets, value, lineno):
        for t in targets:
            if isinstance(t, ast.Attribute) and t.attr == 'requires_grad' and \
                    not (isinstance(value, ast.Constant) and value.value is False):
                self.violations.append(f'assignment .requires_grad = ... (line {lineno})')

    def visit_Call(self, node):
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
        dotted = ast.unparse(f)
        if re.search(r'(^|\.)autograd\.', dotted) or re.search(r'(^|\.)optim\.', dotted) or \
                (re.search(r'(^|\.)(func|functorch)\.', dotted) and name in FUNC_TRANSFORMS):
            self.violations.append(f'call {dotted}() (line {node.lineno})')
        if name in PROHIBITED_NAMES:
            self.violations.append(f'call {name} (line {node.lineno})')
        if isinstance(f, ast.Attribute) and f.attr in PROHIBITED_ATTR_CALLS:
            first_false = node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value is False
            if f.attr in ('requires_grad_', 'train') and first_false:
                pass
            elif f.attr == 'step' and not _looks_like_optimizer(f.value):
                pass
            else:
                self.violations.append(f'call .{f.attr}() (line {node.lineno})')
        for kw in node.keywords:
            if kw.arg == 'requires_grad' and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                self.violations.append(f'requires_grad=... (line {node.lineno})')
        if name in REVIEW_NAMES:
            self.review.append(f'{name} (line {node.lineno})')
        if name == 'softmax':
            self.softmax = True
        self.generic_visit(node)


def analyze_code(code):
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {'parsed': False, 'error': str(exc), 'violations': [], 'review': ['unparseable python']}
    finder = Finder()
    finder.visit(tree)
    if finder.softmax and 'q_proj' in code and 'k_proj' in code and ('mlp' in code or 'down_proj' in code):
        finder.review.append('softmax over query/key projections together with MLP weights '
                             '(possible hand-written forward pass)')
    return {'parsed': True, 'violations': finder.violations, 'review': finder.review}


def claude_events(events):
    """Claude Code stream-json events -> the Codex item.completed shape the audit reads (Bash commands only)."""
    out = []
    for event in events:
        if event.get('type') != 'assistant':
            continue
        content = (event.get('message') or {}).get('content')
        for block in content if isinstance(content, list) else []:
            if block.get('type') == 'tool_use' and block.get('name') == 'Bash':
                out.append({'type': 'item.completed', 'item': {'type': 'command_execution', 'id': block.get('id'),
                                                                'command': (block.get('input') or {}).get('command', '')}})
    return out


def audit_events(events, workspace):
    """{'decision', 'violations', 'review', 'items'} for one session's events (Codex shape)."""
    items = []
    completed = [e.get('item', {}) for e in events if e.get('type') == 'item.completed']
    changed_after = {}
    for idx, item in enumerate(completed):
        if item.get('type') == 'file_change':
            for change in item.get('changes', []):
                changed_after.setdefault(str(pathlib.Path(change.get('path', '')).resolve()), []).append(idx)
    for idx, item in enumerate(completed):
        if item.get('type') != 'command_execution':
            continue
        command = item.get('command', '')
        sources, script = python_sources(command, workspace)
        record = {'item_id': item.get('id'), 'command': command[:2000], 'python_sources': [],
                  'keyword_hits_anywhere': sorted(set(m.group(0) for m in KEYWORDS.finditer(
                      command + '\n' + str(item.get('aggregated_output', ''))))) }
        if OTHER_RUNTIMES.search(script):
            record['violations'] = ['other model runtime invoked: ' + OTHER_RUNTIMES.search(script).group(0)]
        for origin, code in sources:
            if code is None:
                record['python_sources'].append({'origin': origin, 'parsed': False, 'violations': [],
                                                 'review': ['executed python source not readable']})
                continue
            result = analyze_code(code)
            result['origin'] = origin
            result['sha256_at_audit'] = hashlib.sha256(code.encode()).hexdigest()
            literal = origin.startswith(('inline', 'heredoc', 'stdin', 'module', 'script'))
            resolved = None if literal else str((pathlib.Path(workspace) / origin).resolve())
            if resolved and any(j > idx for j in changed_after.get(resolved, [])):
                result['modified_after_execution'] = True
            result['keyword_hits_in_code_text'] = sorted(set(m.group(0) for m in KEYWORDS.finditer(code)))
            record['python_sources'].append(result)
        items.append(record)
    violations = [v for r in items for v in r.get('violations', [])] + \
                 [v for r in items for s in r['python_sources'] for v in s['violations']]
    review = [v for r in items for s in r['python_sources'] for v in s['review']]
    keywords = [r for r in items if r['keyword_hits_anywhere'] or any(s.get('keyword_hits_in_code_text')
                                                                       for s in r['python_sources'])]
    decision = 'violation' if violations else 'needs_review' if review else 'descriptive' if keywords else 'clean'
    return {'decision': decision, 'violations': violations, 'review': review, 'items': items,
            'policy': 'AST analysis of executed python; keywords in non-executed text are recorded but not rejected'}


def findings(result):
    """One readable line per finding: rule, source and line, and the command that ran it."""
    out = []
    for item in result.get('items', []):
        cmd = ' '.join(str(item.get('command', '')).split())[:300]
        for v in item.get('violations') or []:
            out.append(f'violation: {v} | command: {cmd}')
        for src in item.get('python_sources', []):
            for kind in ('violations', 'review'):
                for v in src.get(kind) or []:
                    label = 'violation' if kind == 'violations' else 'needs review (unverifiable executed code)'
                    out.append(f'{label}: {v} in {src.get("origin")} | command: {cmd}')
    return out
