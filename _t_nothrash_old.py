# -*- coding: utf-8 -*-
"""Sanity check: with the OLD need_switch logic the same scene MUST ping-pong."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import app_server, _t_nothrash as T

def old_need_switch(job, win_missing, target):
    if not win_missing:
        return not app_server.gapfill.segments_cover(app_server.job_pending(job), target)
    ps = float(getattr(job, 'pass_start', 0) or 0)
    pe = float(getattr(job, 'pass_end', 0) or 0)
    a0, b0 = win_missing[0]
    return not (a0 >= ps - 0.05 and b0 <= pe + 0.05)

def old_supervise_once():
    global_dummy = None
    path = app_server.CURRENT.get('path')
    if not path: return
    dur = app_server.cur_duration(path)
    if dur <= 1.0: return
    st = app_server.get_state(path)
    job = app_server.JOB
    playing = bool(app_server.PLAY.get('playing'))
    p = float(app_server.PLAY.get('t') or 0.0)
    eff = app_server.effective_coverage(st, job)
    gs = app_server.gapfill.gaps(eff, dur)
    win_missing = []
    if playing:
        w0 = max(0.0, min(p, max(0.0, dur - 0.5)))
        w1 = min(dur, p + app_server.GAP_WINDOW)
        if w1 - w0 > 0.5:
            win_missing = app_server.gapfill.uncovered(eff, (w0, w1))
    target = None
    if win_missing:
        a0, b0 = win_missing[0]
        for g in gs:
            if not (b0 <= g[0] + 0.05 or a0 >= g[1] - 0.05):
                target = g; break
    if target is None and gs:
        target = gs[0]
    if job and not job._finished:
        sw = old_need_switch(job, win_missing, target) if target else False
        if target and sw:
            if not app_server.kill_job(job): return
            new = app_server.start_gap_job(path, dur, target, p)
        return
    if not target:
        app_server.SUP['manual'] = False; return
    if not playing and not app_server.SUP.get('manual'): return
    app_server.start_gap_job(path, dur, target, p)

T.setup([[0.0, 400.86], [401.15, 661.15], [8763.68, 8913.58]])
calls = T.patch_start()
job = T.FakeJob([(51.86, 401.15)], 51.86)
app_server.supervise_once = old_supervise_once
job = T.run_ticks(job, 8906.0, n=80)
print('OLD logic -> job swaps in 80 ticks: %d' % len(calls))
print('targets: %s' % [str(c[0]) for c in calls[:6]])
sys.exit(0 if len(calls) > 3 else 1)
