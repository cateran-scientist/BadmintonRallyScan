# -*- coding: utf-8 -*-
"""Regression test: the detection scheduler must not oscillate.

Background (bug observed 2026-11-29)
-----------------------------------
On a 3-hour long video (video_20261126_090156.mp4) the detection job was
replaced **119 times within one minute** (job generation gen went 0 -> 119),
and the yellow "current scan position" dashed line on the timeline kept
jumping between "current playback position" and "very beginning of the video".

Root cause: the scheduler had **two mutually exclusive target sources**
  (1) the hole inside the observation window (playhead .. playhead+30s)
  (2) "the earliest hole in the whole film"
Every job switch flipped the precondition of the other one:
  window has a hole -> switch to the window hole -> window is now filled
  -> switch back to the earliest hole -> window has a hole again -> ...
Infinite ping-pong.

Fix: only ONE source of truth (the hole list). The observation window only
*prioritises* a hole; while a job is running it is only interrupted when
that job will not fill the hole in the window.

This test drives the real app_server.supervise_once() with a fake job object
and counts how many times the scheduler wants to swap jobs.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import app_server                                            # noqa: E402
from app_server import key_of                                # noqa: E402

VID = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'annot.mp4')
DUR = 10913.67          # length of the 3-hour long video

OK = [0]
BAD = [0]


def check(name, cond, extra=''):
    if cond:
        OK[0] += 1
        print('  [PASS] %s%s' % (name, ('  ' + extra) if extra else ''))
    else:
        BAD[0] += 1
        print('  [FAIL] %s%s' % (name, ('  ' + extra) if extra else ''))


class FakeJob(object):
    """Fake job: only the fields the scheduler actually reads."""

    def __init__(self, passes, vt, cov=None):
        self.passes = list(passes)
        self.vpass = 0
        self.pass_start, self.pass_end = self.passes[0]
        self.video_t = vt
        self.cov = list(cov or [])
        self._finished = False
        self.pause = False
        self.retargeting = False

    def kill(self):
        self._finished = True
        self.retargeting = True


def setup(coverage):
    """Reset globals and stage a fake scene."""
    app_server.STATE.clear()
    app_server.CURRENT['path'] = VID
    app_server._DUR['path'] = key_of(VID)
    app_server._DUR['dur'] = DUR
    st = app_server.get_state(VID)
    st['coverage'] = [list(c) for c in coverage]
    st['auto'] = []
    st['auto_hits'] = []
    st['detectedUntil'] = 0.0
    app_server.PLAY['t'] = 0.0
    app_server.PLAY['playing'] = False
    app_server.SUP['manual'] = False
    app_server.JOB = None


def patch_start():
    """Replace 'start a job' with a recorder (no real ffmpeg)."""
    calls = []

    def fake_start(path, dur, target, playhead, foreground=False):
        calls.append((tuple(target), float(playhead)))
        segs = app_server.gapfill.split_for_playhead(target, playhead,
                                                     app_server.GAP_MARGIN, dur)
        job = FakeJob(segs, segs[0][0])
        job.foreground = bool(foreground)
        app_server.JOB = job
        return job

    app_server.start_gap_job = fake_start
    return calls


def run_ticks(job, playhead0, n=60, dt=0.25, scan_step=2.0):
    """Simulate n ticks of continuous playback: playhead moves, job scans."""
    ph = playhead0
    for _ in range(n):
        app_server.PLAY['t'] = ph
        app_server.PLAY['playing'] = True
        app_server.JOB = job
        app_server.supervise_once()
        job = app_server.JOB
        if job is not None and not job._finished:
            job.video_t = min(job.pass_end, job.video_t + scan_step)
            job.cov = list(job.cov) + [(job.pass_start, job.video_t)]
        ph += dt
    return job


def main():
    print('== case 1: reproduce the ping-pong (hole at the start + hole at the playhead) ==')
    setup([[0.0, 400.86], [401.15, 661.15], [8763.68, 8913.58]])
    calls = patch_start()
    # job is filling the earliest hole (51.86 .. 401.15)
    job = FakeJob([(51.86, 401.15)], 51.86)
    job = run_ticks(job, 8906.0, n=80)
    check('ping-pong: at most 1 job swap in 80 ticks', len(calls) <= 1,
          'actual swaps: %d' % len(calls))
    check('the one swap went to the hole near the playhead',
          bool(calls) and calls[0][0][0] >= 8900,
          'target=%s' % str(calls[0][0] if calls else None))
    check('after the swap the job stays near the playhead',
          job is not None and job.pass_start >= 8900,
          'pass_start=%s' % str(job.pass_start if job else None))

    print()
    print('== case 2: the window hole IS what the job is scanning -> never swap ==')
    setup([[0.0, 400.86], [401.15, 661.15], [8763.68, 8913.58]])
    calls = patch_start()
    job = FakeJob([(8913.58, DUR)], 8913.58)
    job = run_ticks(job, 8906.0, n=60)
    check('no job swap', len(calls) == 0, 'actual swaps: %d' % len(calls))

    print()
    print('== case 3: user seeks to a place that has a hole -> switch there at once ==')
    setup([[0.0, 400.86], [401.15, 661.15], [8763.68, 8913.58]])
    calls = patch_start()
    job = FakeJob([(8913.58, DUR)], 8913.58)
    # 3000s sits inside the hole (661.15, 8763.68) -- no auto data there yet
    app_server.PLAY['t'] = 3000.0
    app_server.PLAY['playing'] = True
    app_server.JOB = job
    app_server.supervise_once()
    check('switched to the hole containing 3000s',
          len(calls) == 1 and calls[0][0][0] <= 3000.0 and calls[0][0][1] > 3000.0,
          'target=%s' % str(calls[0][0] if calls else None))
    check('scanning starts from the playhead side (3000s)',
          app_server.JOB.pass_start <= 3000.0,
          'pass_start=%s' % str(app_server.JOB.pass_start))

    print()
    print('== case 4: whole film already scanned -> no new job ==')
    setup([[0.0, DUR]])
    calls = patch_start()
    app_server.PLAY['t'] = 100.0
    app_server.PLAY['playing'] = True
    app_server.JOB = None
    app_server.supervise_once()
    check('no job started', len(calls) == 0, 'started %d' % len(calls))

    print()
    print('== case 5: no job running -> pick the hole at/after the playhead ==')
    setup([[0.0, 400.86], [401.15, 661.15], [8763.68, 8913.58]])
    calls = patch_start()
    app_server.PLAY['t'] = 8906.0
    app_server.PLAY['playing'] = True
    app_server.JOB = None
    app_server.supervise_once()
    check('a job was started', len(calls) == 1, 'started %d' % len(calls))
    check('target is the hole the playhead is in',
          bool(calls) and calls[0][0][0] >= 8763,
          'target=%s' % str(calls[0][0] if calls else None))

    print()
    print('passed %d, failed %d' % (OK[0], BAD[0]))
    return 0 if BAD[0] == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
