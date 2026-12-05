# -*- coding: utf-8 -*-
"""缺口驱动机标 —— 接口级测试（隔离端口 8832 / 隔离状态文件）。

测的正是这次要的行为：
  1. 播放时上报播放头 → 服务端按「播放头所在的那个缺口」起作业，起点在播放头右边
  2. 用户改播放位置 → 观察窗里有缺口就切到那个缺口（没缺口就不切）
  3. 观察窗（播放头后面 0~30s）里有缺口 → 立刻切到那个缺口
  4. 一个缺口补完 → 自动跳到下一个缺口
  5. 反乒乓：窗口补上后作业代号保持稳定
  6. 整片补齐 → 停（gapfill 变 false）

跑法：venv/Scripts/python.exe _t_gapfill.py
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
PORT = 8846
BASE = 'http://127.0.0.1:%d' % PORT
FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
CLIP_SEC = 120            # 测试素材长度：太短的话机标一扫就完，测不出「不打断」

OK = 0
BAD = 0


def check(name, cond, extra=''):
    global OK, BAD
    if cond:
        OK += 1
        print('  [PASS] %s %s' % (name, extra))
    else:
        BAD += 1
        print('  [FAIL] %s %s' % (name, extra))


def api(path, body=None, method=None):
    url = BASE + path
    data = None
    if body is not None:
        data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method or ('POST' if data else 'GET'),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode('utf-8'))


def make_clip(dur=CLIP_SEC, src=None):
    """截一段短片当测试素材（整片 600s 跑一遍太慢）。"""
    tmp = os.path.join(tempfile.gettempdir(), 'tracknet_gaptest')
    os.makedirs(tmp, exist_ok=True)
    out = os.path.join(tmp, 'clip%d.mp4' % dur)
    if os.path.exists(out):
        os.remove(out)
    src = src or os.path.join(ROOT, 'annot.mp4')
    subprocess.run([FFMPEG, '-y', '-hide_banner', '-loglevel', 'error',
                    '-ss', '30', '-t', str(dur), '-i', src,
                    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '28',
                    '-c:a', 'aac', '-b:a', '96k', out], check=True)
    return out


def wait_status(pred, timeout=30.0, step=0.25, ph=None):
    """轮询状态直到 pred(status) 为真；返回最后一次的状态。

    ph：顺便上报的播放头位置（服务端按它盯「后面 0~30s」的缺口）。
    """
    t0 = time.time()
    s = {}
    while time.time() - t0 < timeout:
        s = api('/api/detect/status' + ('?ph=%s' % ph if ph is not None else ''))
        if pred(s):
            return s
        time.sleep(step)
    return s


def main():
    clip = make_clip()
    print('测试素材：%s' % clip)

    env = dict(os.environ, PORT=str(PORT))
    proc = subprocess.Popen([os.path.join(ROOT, 'venv', 'Scripts', 'python.exe'),
                             os.path.join(ROOT, '_dev_serve_gap.py')],
                            cwd=ROOT, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        up = False
        for _ in range(80):
            if proc.poll() is not None:
                print('★ 测试服务启动就退出了（端口 %d 可能被别的实例占了）' % PORT)
                return 1
            try:
                api('/api/state')
                up = True
                break
            except Exception:
                time.sleep(0.25)
        if not up:
            print('★ 服务没起来')
            return 1

        j = api('/api/open', {'path': clip}, method='POST')
        print('打开视频：%s  时长 %ss' % (j['name'], j['video']['duration']))
        api('/api/auto/clear', {}, method='POST')      # 覆盖账本清零

        # ---- 1. 上报播放头 → 起作业，起点在播放头右边 ----
        print('\n[1] 播放时上报播放头 t=8 → 起作业')
        api('/api/detect/playhead', {'t': 8, 'playing': True}, method='POST')
        s = wait_status(lambda x: x.get('running') is True, 20, ph=8)
        check('作业已启动', s.get('running') is True, 'gen=%s' % s.get('gen'))
        gen1 = s.get('gen')
        start1 = s.get('start')
        check('作业起点≈播放头右边', 4 <= (start1 or -1) <= 10, 'start=%s' % start1)
        check('有缺口信息', isinstance(s.get('gaps'), list), str(s.get('gaps')))

        # ---- 2. 用户改播放位置 → 观察窗里有缺口 → 机标切到那个缺口 ----
        # 新语义：触发切换的不是「用户改了位置」，而是「观察窗里有缺口」。
        # 60s 那一段机标还没扫到 → 有缺口 → 立刻切过去补（但不是从头重扫整片）。
        print('\n[2] 用户把播放位置改到 t=60 → 观察窗 [60,90] 没数据 → 机标切过去')
        api('/api/detect/playhead', {'t': 60, 'playing': True}, method='POST')
        s2 = wait_status(lambda x: x.get('gen') != gen1, 15, ph=60)
        check('作业已切到新缺口（代号变了）', s2.get('gen') != gen1,
              'gen %s → %s' % (gen1, s2.get('gen')))
        st2 = s2.get('start')
        check('新作业起点≈新的播放头', st2 is not None and 50 <= st2 <= 70,
              'start=%s' % st2)
        check('不是从头重扫整片', st2 is not None and st2 > 5, 'start=%s' % st2)

        # ---- 3. 覆盖账本在长 ----
        print('\n[3] 覆盖账本应该随扫描变长')
        s3 = wait_status(lambda x: (x.get('covered') or 0) > 0.03, 30, ph=60)
        check('覆盖率 > 0', (s3.get('covered') or 0) > 0.01,
              'covered=%.3f' % (s3.get('covered') or 0))
        check('缺口列表非空', len(s3.get('gaps') or []) >= 1, str(s3.get('gaps')))

        # ---- 4. 跳回片头 → 观察窗里有缺口 → 立刻切过去 ----
        print('\n[4] 把播放位置跳回 t=1 → 观察窗里有缺口 → 应立刻切到那个缺口')
        gen2 = s2.get('gen')
        api('/api/detect/playhead', {'t': 1, 'playing': True}, method='POST')
        s4 = wait_status(lambda x: x.get('gen') != gen2, 25, ph=1)
        check('作业已切到新缺口（代号变了）', s4.get('gen') != gen2,
              'gen %s → %s' % (gen2, s4.get('gen')))
        st4 = s4.get('start')
        check('新作业起点回到片头附近', st4 is not None and st4 <= 4.0,
              'start=%s' % st4)

        # ---- 5. 反乒乓：窗口补上后，作业代号要保持稳定 ----
        # 旧实现在这里会每 0.5s 换一次作业（缺口 A ↔ 缺口 B 来回弹），
        # 10 秒能换 20 次；修好之后一个缺口扫完之前不会乱换。
        print('\n[5] 观察窗补上后 → 作业要稳定，不再来回换')
        gens = []
        t_end = time.time() + 10.0
        while time.time() < t_end:
            sx = api('/api/detect/status?ph=1')
            gens.append(sx.get('gen'))
            time.sleep(0.5)
        uniq = sorted(set(gens))
        check('10 秒内换作业次数很少（不乒乓）', len(uniq) <= 3,
              '换了 %d 次，gen=%s' % (len(uniq) - 1, uniq))

        # ---- 6. 整片补齐后停 ----
        print('\n[6] 等整片补齐 → gapfill 应变 false')
        s5 = wait_status(lambda x: not x.get('gapfill') and not x.get('running'), 240, 1.0, ph=1)
        check('整片补齐后自动停', (not s5.get('gapfill')) and (not s5.get('running')),
              'covered=%.3f gaps=%s' % (s5.get('covered') or 0, s5.get('gaps')))
        check('覆盖率到 100%', (s5.get('covered') or 0) > 0.99,
              'covered=%.4f' % (s5.get('covered') or 0))
        check('没有剩余缺口', not (s5.get('gaps') or []), str(s5.get('gaps')))

        print('\n结果：%d 通过 / %d 失败' % (OK, BAD))
        return 0 if BAD == 0 else 1
    finally:
        try:
            api('/api/detect/stop', {}, method='POST')
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=6)
        except Exception:
            proc.kill()


if __name__ == '__main__':
    sys.exit(main())
