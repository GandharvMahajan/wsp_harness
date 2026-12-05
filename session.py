"""The search loop: agent sessions until the agent submits or declines, or a limit is reached.

Each session: the live audit watches the session's events while it runs (the tool server refuses saving and model
tools as soon as executed code breaks a rule); afterwards the full audit is saved, files written in a flagged session
are tainted, and the agent's final message is put in sessions/. Optional limits: wall-clock hours (time when the
machine slept or a remote worker was unreachable is not counted), a budget floor, consecutive agent failures, and a
maximum number of sessions. With submit_rule='at_end', a last final-choice session (job tools closed) follows.
"""
import json
import threading
import time

from . import audit as auditlib, briefing
from .agents import AgentFailed
from .controller import write_json


def _print_log(msg, **kw):
    print(json.dumps({'msg': msg, **kw}, default=str), flush=True)


def heartbeat(ctrl, stop, alive=lambda: True, log=_print_log):
    """Add sleep gaps and worker outages to state['paused_seconds'] so they do not count against the time limit."""
    def loop():
        last = time.time()
        while not stop.wait(5):
            now = time.time()
            gap, last = now - last, now
            if gap > 30 or not alive():
                with ctrl.lock:
                    ctrl.state['paused_seconds'] = ctrl.state.get('paused_seconds', 0.0) + gap
                log('clock_paused', seconds=round(gap))
    threading.Thread(target=loop, daemon=True, name='wsp-heartbeat').start()


def run_session(ctrl, server, ws, agent, read_roots, prompt, timeout, log=_print_log):
    n = ctrl.state['sessions']
    folder = ctrl.run / 'agent' / f'session-{n:03d}'
    folder.mkdir(parents=True, exist_ok=True)
    ctrl.event_reader = lambda path, agent=agent: agent.events(path.parent)
    ctrl.session_events = folder / 'events.jsonl'
    started, answer, error = time.time(), None, None
    try:
        answer = agent.run(prompt, folder, ws, read_roots, timeout)
    except (AgentFailed, OSError, json.JSONDecodeError) as exc:
        error = f'{type(exc).__name__}: {str(exc)[:500]}'
        log('agent_failed', session=n, error=error)
    ctrl.session_events = None
    comp = auditlib.audit_events(agent.events(folder), ws.root)
    write_json(folder / 'computation-audit.json', comp)
    flagged = comp['decision'] in ('violation', 'needs_review')
    tainted = ctrl.taint_session_files(started, n) if flagged else 0
    rec = {'session': n, 'started': started, 'seconds': time.time() - started, 'answer': answer, 'error': error,
           'audit_decision': comp['decision'], 'audit_findings': auditlib.findings(comp)[:20], 'tainted_files': tainted,
           'units_used_after': ctrl.state['units_used'], 'final_choice': bool(ctrl.state.get('final_choice'))}
    write_json(ctrl.run / 'sessions' / f'session-{n:03d}.json', rec)
    ws.put(f'sessions/session-{n:03d}.md', f'# Session {n} final message\n\n'
           f'{answer or "(no final message: " + str(error) + ")"}\n\nComputation audit of this session: {comp["decision"]}'
           + (f'; {tainted} delta/vector files written in it can no longer be used.' if tainted else '.') + '\n')
    ctrl.save()
    log('session', session=n, seconds=round(rec['seconds']), audit=comp['decision'], used=ctrl.state['units_used'],
        candidates=len(ctrl.state['candidates']), ended=ctrl.ended(), error=error)
    return error


def run_search(ctrl, server, ws, agent, read_roots, session_timeout=4 * 3600, final_timeout=1800, max_sessions=300,
               sessions_after_spent=3, max_consecutive_failures=8, max_wall_factor=2.0, alive=lambda: True, log=_print_log,
               session_prompt=briefing.session_prompt, final_prompt=briefing.final_prompt):
    """Run sessions until submit/decline or a limit. Returns the stop reason (None if the agent ended the work)."""
    server.start()
    with ctrl.lock:
        ctrl.state['search_started'] = ctrl.state.get('search_started') or time.time()
    ctrl.save()
    server.refresh_status()
    stop = threading.Event()
    heartbeat(ctrl, stop, alive, log)
    fails, after_spent, reason = 0, 0, None
    try:
        while not ctrl.ended():
            left = ctrl.hours_left()
            busy = not server.idle()
            spent = ctrl.state['budget'] - ctrl.state['units_used'] < ctrl.end_share * ctrl.state['budget'] and not busy
            overrun = (ctrl.hours is not None
                       and time.time() - ctrl.state['search_started'] > max_wall_factor * ctrl.hours * 3600)
            if ctrl.submit_rule == 'at_end' and ((left is not None and left <= 0) or spent or overrun):
                break
            if ctrl.state['sessions'] >= max_sessions:
                reason = f'safety stop: {max_sessions} sessions'
                break
            if spent:
                after_spent += 1
                if after_spent > sessions_after_spent:
                    reason = 'the budget is spent and the agent neither submitted nor declined'
                    break
            with ctrl.lock:
                ctrl.state['sessions'] += 1
            ctrl.save()
            server.refresh_status()
            timeout = session_timeout if left is None else min(session_timeout, max(600, left * 3600))
            err = run_session(ctrl, server, ws, agent, read_roots, session_prompt(ctrl.state['sessions'], ctrl.state, left),
                              timeout, log)
            fails = fails + 1 if err else 0
            if err:
                time.sleep(30)
            if fails >= max_consecutive_failures:
                reason = f'{fails} consecutive agent failures'
                break
        if not ctrl.ended() and not reason and ctrl.submit_rule == 'at_end':
            server.cancel_queued()
            while not server.idle():
                time.sleep(5)
            why = 'the time limit is used up' if (ctrl.hours_left() or 1) <= 0 else 'the budget is used up'
            with ctrl.lock:
                ctrl.state['final_choice'] = {'reason': why, 'at': time.time(), 'units_used': ctrl.state['units_used']}
                ctrl.state['sessions'] += 1
            ctrl.save()
            server.refresh_status()
            run_session(ctrl, server, ws, agent, read_roots, final_prompt(ctrl.state['sessions'], ctrl.state, why),
                        final_timeout, log)
            if not ctrl.ended():
                reason = 'no submit or decline in the final-choice session'
    finally:
        stop.set()
        if reason:
            with ctrl.lock:
                ctrl.state['stop_reason'] = reason
            server.cancel_queued()
        ctrl.save()
        server.shutdown()
        ctrl.save()
    log('search_done', submission=ctrl.state['submission'], declined=ctrl.state['declined'], stop_reason=reason,
        sessions=ctrl.state['sessions'], used=ctrl.state['units_used'])
    return reason
