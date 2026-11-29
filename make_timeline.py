# -*- coding: utf-8 -*-
"""生成时间轴可视化页面 timeline.html（数据内嵌，视频用 annot.mp4）"""
import csv
import json
import os

import rally_detect as rd

OUT = r'P:\tracknet\timeline.html'
FRIEND = r'P:\tracknet\outFriend\rallies.csv'
BALLVIS = r'P:\tracknet\sig\pilot_440.csv'
BALL_T0 = 440.0


def load_friend():
    out = []
    for r in csv.DictReader(open(FRIEND, encoding='utf-8-sig')):
        out.append(dict(start=round(float(r['开始秒']), 2),
                        end=round(float(r['结束秒']), 2),
                        shots=int(r['疑似击球数']),
                        score=float(r['精彩评分']),
                        verdict=r['判断依据']))
    return out


def load_ballvis():
    rows = list(csv.DictReader(open(BALLVIS)))
    return [[round(BALL_T0 + int(r['Frame']) / 30.0, 2), int(r['Visibility'])] for r in rows]


def metrics(S, segs):
    longman = [(s, e) for s, e in S.manual if e - s >= 8]
    ok = 0
    for s, e in longman:
        cov = sum(max(0.0, min(e, g['end']) - max(s, g['start'])) for g in segs) / (e - s)
        if cov >= 0.6:
            ok += 1
    return dict(long_total=len(longman), long_hit=ok,
                total=len(S.manual), segs=len(segs))


def main():
    S = rd.Signals()
    segs = rd.detect(S, hit_gate=0.034, chain_gap=4.2, split_gap=2.0,
                     split_motion=0.034, min_hits=4, min_span=2.0, seg_motion=0.040)
    friend = load_friend()
    ball = load_ballvis()

    rows = list(csv.DictReader(open(rd.MOTION)))
    motion = [[round(float(r['t']), 2), round(float(r['court']), 5),
               round(float(r['air']), 5)] for r in rows]

    data = dict(
        duration=600.0,
        manual=[[round(a, 2), round(b, 2)] for a, b in S.manual],
        friend=friend,
        detected=segs,
        hits=[[round(float(t), 2), round(float(s), 2)] for t, s in S.hits],
        motion=motion,
        ball=ball,
        stats=metrics(S, segs),
    )

    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(HTML.replace('__DATA__', json.dumps(data, ensure_ascii=False)))
    print('wrote', OUT, 'segs', len(segs), 'hits', len(data['hits']))


HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>回合检测 · 信号时间轴</title>
<style>
  :root{--bg:#12161b;--panel:#1a2027;--line:#2a323d;--fg:#e6edf3;--dim:#8b97a6;
        --man:#4a9eff;--alg:#2ecc71;--fr:#f0932b;--hit:#e8c547;--play:#ff4d4d}
  *{box-sizing:border-box}
  html,body{margin:0;height:100%}
  body{background:var(--bg);color:var(--fg);font:13px/1.4 "Segoe UI","Microsoft YaHei",sans-serif;
       display:flex;flex-direction:column;overflow:hidden}
  #top{flex:none;display:flex;align-items:baseline;gap:14px;padding:8px 14px;
       border-bottom:1px solid var(--line);background:var(--panel);flex-wrap:wrap}
  #top h1{font-size:15px;margin:0;font-weight:600}
  #top .k{color:var(--dim);font-size:12.5px}
  #top .k b{color:var(--fg);font-weight:600}
  #stage{flex:1 1 auto;min-height:0;background:#000;display:flex;align-items:center;justify-content:center}
  video{max-width:100%;max-height:100%;display:block}
  #bar{flex:none;display:flex;align-items:center;gap:10px;padding:6px 14px;background:var(--panel);
       border-top:1px solid var(--line)}
  button{background:#252c35;color:var(--fg);border:1px solid var(--line);border-radius:5px;
         padding:4px 10px;cursor:pointer;font-size:12.5px}
  button:hover{background:#2f3844}
  #clock{font-variant-numeric:tabular-nums;font-size:15px;font-weight:600;min-width:130px}
  select{background:#252c35;color:var(--fg);border:1px solid var(--line);border-radius:5px;padding:3px 6px}
  #wrap{flex:none;padding:6px 10px 8px;background:var(--panel);border-top:1px solid var(--line)}
  canvas{width:100%;height:250px;display:block;border-radius:5px;cursor:crosshair}
  #legend{display:flex;gap:16px;color:var(--dim);font-size:12px;padding:2px 4px 4px;flex-wrap:wrap}
  .sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
  #tip{position:fixed;pointer-events:none;background:rgba(0,0,0,.85);border:1px solid var(--line);
       border-radius:4px;padding:4px 8px;font-size:12px;display:none;white-space:nowrap;z-index:9}
</style>
</head>
<body>
<div id="top">
  <h1>回合检测 · 信号时间轴</h1>
  <span class="k">人工 <b>37</b> 段</span>
  <span class="k">长回合(≥8s) 命中 <b id="mLong">-</b></span>
  <span class="k">检测段 <b id="mSeg">-</b></span>
  <span class="k" style="margin-left:auto">左键定位 · 滚轮缩放 · 拖动平移</span>
</div>

<div id="stage"><video id="v" src="annot.mp4" preload="metadata" playsinline></video></div>

<div id="bar">
  <button id="play">播放</button>
  <span id="clock">00:00.00</span>
  <button id="jumpPrev" title="上一段检测结果">◀ 上一回合</button>
  <button id="jumpNext" title="下一段检测结果">下一回合 ▶</button>
  <span style="color:var(--dim)">视图跨度</span>
  <select id="span">
    <option value="600">10 分钟</option>
    <option value="300">5 分钟</option>
    <option value="120">2 分钟</option>
    <option value="60">1 分钟</option>
    <option value="30" selected>30 秒</option>
  </select>
  <span style="color:var(--dim);margin-left:auto">速度</span>
  <select id="speed">
    <option value="0.5">0.5×</option><option value="1" selected>1×</option>
    <option value="1.5">1.5×</option><option value="2">2×</option>
  </select>
</div>

<div id="wrap">
  <div id="legend">
    <span><i class="sw" style="background:#4a9eff"></i>人工标注</span>
    <span><i class="sw" style="background:#2ecc71"></i>本算法 v4</span>
    <span><i class="sw" style="background:transparent;border:1px solid #f0932b"></i>朋友 TwoPass</span>
    <span><i class="sw" style="background:#e8c547"></i>击球声（高度=强度）</span>
    <span><i class="sw" style="background:#9b59b6"></i>球场运动量</span>
    <span><i class="sw" style="background:#5a6572"></i>TrackNet 球可见(440-456s)</span>
  </div>
  <canvas id="cv"></canvas>
</div>
<div id="tip"></div>

<script>
const D = __DATA__;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const video = document.getElementById('v'), tip = document.getElementById('tip');
const clock = document.getElementById('clock');
let W = 0, H = 0, view0 = 0, span = 30, hoverX = null, dragging = false, dragX = 0, dragV0 = 0;

document.getElementById('mLong').textContent = D.stats.long_hit + '/' + D.stats.long_total;
document.getElementById('mSeg').textContent = D.stats.segs;

function fit(){
  const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(r.width*dpr); cv.height = Math.round(r.height*dpr);
  ctx.setTransform(dpr,0,0,dpr,0,0);
  W = r.width; H = r.height; draw();
}
const PADL = 74, PADR = 10;
const xOf = t => PADL + (t - view0) / span * (W - PADL - PADR);
const tOf = x => view0 + (x - PADL) / Math.max(1, W - PADL - PADR) * span;

function clampView(){ view0 = Math.max(0, Math.min(D.duration - span, view0)); }

const lanes = {
  man:  {y: 14,  h: 22},
  alg:  {y: 42,  h: 22},
  fr:   {y: 70,  h: 16},
  hit:  {y: 96,  h: 42},
  mot:  {y: 146, h: 56},
  ball: {y: 208, h: 18},
};
const axisY = 234;

function bar(a, b, lane, fill, stroke){
  const x1 = xOf(a), x2 = xOf(b);
  if (x2 < PADL || x1 > W - PADR) return;
  const xa = Math.max(x1, PADL), xb = Math.min(x2, W - PADR);
  ctx.fillStyle = fill;
  ctx.fillRect(xa, lane.y, Math.max(1, xb - xa), lane.h);
  if (stroke){ ctx.strokeStyle = stroke; ctx.lineWidth = 1;
    ctx.strokeRect(xa + .5, lane.y + .5, Math.max(1, xb - xa - 1), lane.h - 1); }
}

function label(text, lane){
  ctx.font = '11.5px "Segoe UI",sans-serif';
  ctx.fillStyle = '#8b97a6';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 6, lane.y + lane.h/2);
}

function draw(){
  if (!W) return;
  ctx.clearRect(0,0,W,H);
  ctx.fillStyle = '#10141a'; ctx.fillRect(0,0,W,H);

  // 视图外底色
  ctx.fillStyle = '#0c1015';
  if (view0 > 0) ctx.fillRect(PADL, 10, 1, axisY);
  ctx.fillRect(0, 0, PADL, H);

  // 时间刻度
  const steps = [1,2,5,10,15,30,60,120,300];
  const step = steps.find(s => s/span*(W-PADL-PADR) >= 55) || 300;
  ctx.font = '10.5px "Segoe UI",sans-serif';
  ctx.textBaseline = 'top';
  for (let t = Math.ceil(view0/step)*step; t <= view0+span; t += step){
    const x = xOf(t);
    ctx.strokeStyle = '#242c36';
    ctx.beginPath(); ctx.moveTo(Math.round(x)+.5, 10); ctx.lineTo(Math.round(x)+.5, axisY); ctx.stroke();
    ctx.fillStyle = '#7d8896';
    const s = Math.round(t), m = Math.floor(s/60), sec = s%60;
    ctx.fillText((m<10?'0':'')+m+':'+(sec<10?'0':'')+sec, x+3, axisY+3);
  }

  // 人工
  label('人工', lanes.man);
  D.manual.forEach(([a,b]) => bar(a,b,lanes.man,'rgba(74,158,255,.55)','#4a9eff'));

  // 本算法
  label('本算法', lanes.alg);
  D.detected.forEach(g => {
    bar(g.start,g.end,lanes.alg,'rgba(46,204,113,.55)','#2ecc71');
    const w = xOf(g.end)-xOf(g.start);
    if (w > 58){
      ctx.fillStyle = '#0d1a12'; ctx.font = '10.5px "Segoe UI",sans-serif';
      ctx.textBaseline = 'middle';
      ctx.fillText((g.end-g.start).toFixed(1)+'s', xOf(g.start)+4, lanes.alg.y+lanes.alg.h/2);
    }
  });

  // 朋友
  label('朋友', lanes.fr);
  D.friend.forEach(g => bar(g.start,g.end,lanes.fr,'rgba(240,147,43,.20)','rgba(240,147,43,.85)'));

  // 击球声
  label('击球声', lanes.hit);
  const base = lanes.hit.y + lanes.hit.h;
  D.hits.forEach(([t,s]) => {
    if (t < view0-1 || t > view0+span+1) return;
    const x = xOf(t), h = Math.min(lanes.hit.h, s/3*lanes.hit.h);
    ctx.strokeStyle = 'rgba(232,197,71,.85)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(Math.round(x)+.5, base); ctx.lineTo(Math.round(x)+.5, base-h); ctx.stroke();
  });

  // 运动量
  label('运动量', lanes.mot);
  ctx.strokeStyle = 'rgba(155,89,182,.9)'; ctx.lineWidth = 1.4;
  ctx.beginPath();
  let started = false;
  const m = D.motion;
  for (let i=0;i<m.length;i++){
    const t = m[i][0];
    if (t < view0-0.5 || t > view0+span+0.5) continue;
    const x = xOf(t), v = Math.min(1, m[i][1]/0.14);
    const y = lanes.mot.y + lanes.mot.h - v*lanes.mot.h;
    if (!started){ ctx.moveTo(x,y); started = true; } else ctx.lineTo(x,y);
  }
  ctx.stroke();

  // 球可见（仅 440-456s 试点）
  label('球可见', lanes.ball);
  ctx.fillStyle = 'rgba(90,101,114,.35)';
  ctx.fillRect(PADL, lanes.ball.y, W-PADL-PADR, lanes.ball.h);
  let runStart = null, prev = null;
  D.ball.forEach(([t,v]) => {
    if (v && runStart === null) runStart = t;
    if (!v && runStart !== null){ bar(runStart, prev, lanes.ball, 'rgba(150,170,190,.75)'); runStart = null; }
    prev = t;
  });
  if (runStart !== null) bar(runStart, prev, lanes.ball, 'rgba(150,170,190,.75)');

  // 悬停
  if (hoverX !== null && hoverX > PADL && hoverX < W-PADR){
    ctx.strokeStyle = 'rgba(255,255,255,.22)';
    ctx.beginPath(); ctx.moveTo(Math.round(hoverX)+.5, 8); ctx.lineTo(Math.round(hoverX)+.5, axisY); ctx.stroke();
  }

  // 播放头
  const t = video.currentTime || 0;
  if (t >= view0 && t <= view0+span){
    const x = xOf(t);
    ctx.strokeStyle = 'var(--play)'; ctx.strokeStyle = '#ff4d4d'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x, 6); ctx.lineTo(x, axisY); ctx.stroke();
    ctx.fillStyle = '#ff4d4d';
    ctx.beginPath(); ctx.moveTo(x-4,3); ctx.lineTo(x+4,3); ctx.lineTo(x,10); ctx.fill();
  }
  clock.textContent = fmt(t) + ' / ' + fmt(D.duration);
}

function fmt(t){
  t = Math.max(0,t); const cs = Math.round(t*100);
  const m = Math.floor(cs/6000), s = Math.floor(cs/100)%60, c = cs%100;
  return (m<10?'0':'')+m+':'+(s<10?'0':'')+s+'.'+(c<10?'0':'')+c;
}

// 播放
document.getElementById('play').onclick = () => { video.paused ? video.play() : video.pause(); };
video.onplay = () => document.getElementById('play').textContent = '暂停';
video.onpause = () => document.getElementById('play').textContent = '播放';
video.ontimeupdate = () => {
  if (video.currentTime < view0 || video.currentTime > view0+span){
    view0 = Math.max(0, Math.min(D.duration-span, video.currentTime - span*0.25));
  }
  draw();
};
document.getElementById('span').onchange = e => {
  span = +e.target.value;
  view0 = Math.max(0, Math.min(D.duration-span, video.currentTime - span/2));
  draw();
};
document.getElementById('speed').onchange = e => video.playbackRate = +e.target.value;

document.getElementById('jumpPrev').onclick = () => {
  const t = video.currentTime;
  const prev = D.detected.filter(g => g.start < t - 0.5).pop();
  if (prev) video.currentTime = prev.start;
};
document.getElementById('jumpNext').onclick = () => {
  const t = video.currentTime;
  const next = D.detected.find(g => g.start > t + 0.2);
  if (next) video.currentTime = next.start;
};

// 画布交互
cv.addEventListener('pointerdown', e => {
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left;
  if (x < PADL) return;
  dragging = true; dragX = e.clientX; dragV0 = view0;
  cv.setPointerCapture(e.pointerId);
});
cv.addEventListener('pointermove', e => {
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left;
  hoverX = x;
  if (dragging){
    const dx = e.clientX - dragX;
    view0 = dragV0 - dx / (W-PADL-PADR) * span;
    clampView();
  }
  draw();
  if (x > PADL && x < W-PADR){
    const t = tOf(x);
    tip.style.display = 'block';
    tip.style.left = Math.min(e.clientX+12, window.innerWidth-150)+'px';
    tip.style.top = (e.clientY-28)+'px';
    tip.textContent = fmt(t);
  } else tip.style.display = 'none';
});
cv.addEventListener('pointerup', e => {
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left;
  const moved = Math.abs(e.clientX - dragX);
  dragging = false;
  try { cv.releasePointerCapture(e.pointerId); } catch(_) {}
  if (moved < 4 && x > PADL) video.currentTime = Math.max(0, Math.min(D.duration, tOf(x)));
});
cv.addEventListener('pointerleave', () => { hoverX = null; tip.style.display='none'; draw(); });
cv.addEventListener('wheel', e => {
  e.preventDefault();
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left;
  const anchor = tOf(x);
  const factor = e.deltaY > 0 ? 1.35 : 0.74;
  span = Math.max(5, Math.min(D.duration, span*factor));
  view0 = anchor - (x-PADL)/(W-PADL-PADR)*span;
  clampView(); draw();
}, {passive:false});

document.addEventListener('keydown', e => {
  const tag = (e.target.tagName||'').toLowerCase();
  if (tag === 'select' || tag === 'input') return;
  if (e.code === 'Space'){ e.preventDefault(); video.paused ? video.play() : video.pause(); }
  if (e.key === 'ArrowLeft'){ e.preventDefault(); video.currentTime = Math.max(0, video.currentTime - (e.shiftKey?5:1)); }
  if (e.key === 'ArrowRight'){ e.preventDefault(); video.currentTime = Math.min(D.duration, video.currentTime + (e.shiftKey?5:1)); }
});

video.addEventListener('loadedmetadata', () => {
  view0 = 0; fit();
  if (D.detected.length) video.currentTime = D.detected[0].start;
});
window.addEventListener('resize', fit);
new ResizeObserver(fit).observe(cv);
fit();
</script>
</body>
</html>
'''

if __name__ == '__main__':
    main()
