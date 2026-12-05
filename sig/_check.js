
'use strict';

const $ = id => document.getElementById(id);
const video = $('v'), cv = $('cv'), ctx = cv.getContext('2d');
const D = {
  path: null, name: '', duration: 0, token: null, proxyToken: null,
  fps: 30, rate: 1,
  manual: [], auto: [], pending: null, marking: false, hitMode: false, landMode: false,
  audMode: false,
  view0: 0, span: 600, showSig: false,
  det: null,          // {start,end,processed,progress,running,paused,in_rally}
  detectedUntil: 0,   // 自动检测已处理到的位置（用于续测）
  follow: true,       // 检测时画面是否跟随进度
  playTo: null,       // 点列表播放时，到达该时间自动暂停
  playingKey: null,   // 正在播放的回合标识
  selected: new Set(),// 列表里勾选的回合（rallyKey）
  batch: null,        // 批量连续播放 {list, i}
  nav: 'timeline',    // 方向键的跳转上下文：'timeline' 时间轴 / 'list' 回合列表
  seen: {seg: 0, hit: 0, mot: 0},
  hits: [], motion: [],      // 检测过程中回传的击球声/运动量曲线
  mhits: [],                 // 人工标记的击球瞬间（秒，升序）
  nhits: [],                 // 人工标记的「不是近场击球」（邻场击球/杂音，负样本）
  lands: [],                 // 人工标记的球落地瞬间（秒，升序）
  audhits: [],               // 人工标记的「能听见声音的击球」瞬间（秒，升序）
  ahits: [],                 // 自动检测到的击球瞬间（秒）
  fhits: [],                 // 朋友的 badminton.audio_hits 识别出的击球瞬间（参考）
  useManual: false,          // 回合列表 / 跳过：人工标注优先于自动检测
  skipIdle: false,           // 播放时跳过没有回合的部分
  skipShort: false,          // 列表与跳过都忽略 <5s 的回合
  viewAuto: true,            // 时间轴自动跟随播放头（用户手动平移/缩放后置 false）
  bgFrom: null,              // 上次启动后台检测的位置
  lastSeekAt: 0,             // 上一次用户主动定位的时间戳（用于抑制跳过）
  autoSeekTo: null,          // 程序自己发起的定位目标（跟随检测/跳过回合间）→ 不算用户改位置
  detGen: 0,                 // 服务端检测作业的代号；变了说明作业被换过，增量计数要归零
  lastSave: 0, clipPaths: {}, sharing: false
};

/* ---------- 通用 ---------- */
function toast(msg, ms = 2200){
  const t = $('toast'); t.textContent = msg; t.style.display = 'block';
  clearTimeout(t._tm); t._tm = setTimeout(() => t.style.display = 'none', ms);
}
const pad = n => String(n).padStart(2, '0');
function fmt(t, hours){
  if (!isFinite(t) || t < 0) t = 0;
  const cs = Math.round(t * 100), m = Math.floor(cs / 6000), s = Math.floor(cs / 100) % 60, c = cs % 100;
  return (m >= 60 && hours ? Math.floor(m / 60) + ':' : '') + pad(m % 60) + ':' + pad(s) + '.' + pad(c);
}
const fmtShort = t => fmt(t).replace(/\.\d+$/, '');
const sleep = ms => new Promise(r => setTimeout(r, ms));

/* ---------- 视频 ---------- */
let dragTime = null;   // 拖动进度条时的预览时间，避免 timeupdate 把滑块拽回去
function syncTimeBar(){
  const t = dragTime != null ? dragTime : (video.currentTime || 0);
  const dur = D.duration || 0;
  $('vtime').textContent = fmtShort(t);
  $('vremain').textContent = '-' + fmtShort(Math.max(0, dur - t));
  const bar = $('seekbar');
  bar.value = dur > 0 ? Math.round(Math.max(0, Math.min(1, t / dur)) * 1000) : 0;
  bar.style.setProperty('--pct', (bar.value / 10).toFixed(1) + '%');
}
const rallyKey = g => g.start.toFixed(2) + '|' + g.end.toFixed(2);

function rallyAt(t){
  return D.auto.find(g => t >= g.start - 0.06 && t <= g.end + 0.06);
}
function manualAt(t){
  return D.manual.find(([a, b]) => t >= a - 0.02 && t <= b + 0.02);
}
/* 生效的回合列表：勾选「使用人工标注」时人工回合优先，
   与人工回合时间上重叠的自动检测段整段丢弃，自动只填补剩下的空档 */
function manualMerged(){
  const src = D.manual.slice().sort((a, b) => a[0] - b[0]);
  const out = [];
  for (const [a, b] of src){
    const last = out[out.length - 1];
    if (last && a <= last[1] + 0.05) last[1] = Math.max(last[1], b);   // 同一回合标了两次
    else out.push([a, b]);
  }
  return out;
}
/* 列表与「跳过回合间」用的时间：在标注时间上开头 +1s、结尾 +1s。
   相邻回合如果因此贴上，就在两者原来空档的中点处切开，互不侵占。 */
const RALLY_PAD = 1.0;
const SHORT_RALLY = 5.0;
/* 时间轴配色：人标一律红、机标一律黄（与图例统一）；
   同一色系里短回合用深色、长回合用浅色，黑底上长回合更醒目。
   阈值与「长回合」筛选一致；边框跟填色同色系，深块用亮一档的边勾出轮廓。 */
function rallyColor(src, dur){
  const long = dur >= SHORT_RALLY;
  if (src === 'manual') return long
    ? ['rgba(255,104,104,.9)', '#ffd2d2']    // 浅红
    : ['rgba(116,20,28,.94)', '#b8414b'];    // 深红
  return long
    ? ['rgba(255,206,84,.9)', '#ffeec0']     // 浅黄
    : ['rgba(112,80,8,.94)', '#a87c15'];     // 深黄
}
function padRallies(list){
  const dur = D.duration || Infinity;
  const raw = list.map(g => ({a: g.start, b: g.end}));
  list.forEach((g, i) => {
    let a = Math.max(0, g.start - RALLY_PAD);
    let b = Math.min(dur, g.end + RALLY_PAD);
    if (i > 0){
      const m = (raw[i - 1].b + raw[i].a) / 2;
      a = Math.min(Math.max(a, m), g.start);
    }
    if (i < list.length - 1){
      const m = (raw[i].b + raw[i + 1].a) / 2;
      b = Math.max(Math.min(b, m), g.end);
    }
    g.start = +Math.max(0, a).toFixed(2);
    g.end = +Math.min(dur, b).toFixed(2);
    g.duration = +(g.end - g.start).toFixed(2);
  });
  return list;
}
function effectiveRallies(){
  const man = manualMerged().map(([a, b]) => ({
    start: a, end: b, duration: +(b - a).toFixed(2), src: 'manual'
  }));
  let out;
  if (!D.useManual){
    out = D.auto.map(g => Object.assign({}, g, {src: 'auto'}));
  } else {
    const clash = (a, b) => man.some(m => Math.min(m.end, b) - Math.max(m.start, a) > 0.12);
    out = man.concat(D.auto.filter(g => !clash(g.start, g.end))
      .map(g => Object.assign({}, g, {src: 'auto'})));
  }
  out.sort((x, y) => x.start - y.start);
  const keep = D.skipShort ? out.filter(g => g.end - g.start >= SHORT_RALLY) : out;
  D.hiddenShort = out.length - keep.length;
  return padRallies(keep);
}
function listSorted(){ return effectiveRallies().sort((a, b) => rallyScore(b) - rallyScore(a)); }
/* 左键命中判定：位置落在 [start-0.05, end-0.05] 视为"在这一回合里" */
function idxForStart(t){
  return D.manual.findIndex(([a, b]) => t >= a - 0.05 && t <= b - 0.05);
}
/* 右键命中判定：位置落在 [start+0.05, end+0.05] 视为"在这一回合里" */
function idxForEnd(t){
  return D.manual.findIndex(([a, b]) => t >= a + 0.05 && t <= b + 0.05);
}
/* 最近一次击球是否落在 [t-win, t+0.02] 内（列表升序，倒着找最快） */
function lastHitWithin(list, t, win){
  if (!list || !list.length) return null;
  for (let i = list.length - 1; i >= 0; i--){
    const h = list[i];
    if (h > t + 0.02) continue;
    return (t - h) <= win ? h : null;
  }
  return null;
}
/* 同一拍只播一次动画；换了一拍就强制重排再播，短间隔也不会卡住 */
const _racketOn = {man: null, auto: null};
function flashRacket(el, list, t, win, key){
  const h = lastHitWithin(list, t, win);
  if (h == null){
    if (_racketOn[key] !== null){ el.classList.remove('show'); _racketOn[key] = null; }
    return;
  }
  if (_racketOn[key] === h) return;
  _racketOn[key] = h;
  el.classList.remove('show');
  void el.offsetWidth;
  el.classList.add('show');
}
function updateLive(){
  const t = video.currentTime || 0;
  const autoOn = !!(D.det && D.det.running && D.det.in_rally) || !!(D.path && rallyAt(t));
  const manOn = !!(D.path && manualAt(t));
  // 两个标签常驻，只有打开视频后才出现
  $('lives').style.display = D.path ? 'flex' : 'none';
  $('liveAuto').classList.toggle('on', autoOn);
  $('liveMan').classList.toggle('on', manOn);
  // 击球瞬间让球拍图标闪一下（0.30s 窗口，够两次 timeupdate 抓到）
  const w = 0.30;
  flashRacket($('manRacket'), manOn ? D.mhits : null, t, w, 'man');
  flashRacket($('autoRacket'), autoOn ? D.ahits : null, t, w, 'auto');
}

/* 红线（播放头）自己走出视口时，把时间轴平移过去。
   用户手动拖过 / 缩放过时间轴后 viewAuto=false，不再自动追；
   等红线重新出现在视口里（用户把它带回来了）再恢复跟随。 */
function ensurePlayheadVisible(){
  if (!D.path || !W || !D.duration) return;
  const t = video.currentTime || 0;
  const v0 = D.view0, v1 = v0 + D.span;
  if (t >= v0 && t <= v1){ D.viewAuto = true; return; }
  if (!D.viewAuto) return;
  if (D.span >= D.duration - 0.01){ D.view0 = 0; return; }
  const frac = t < v0 ? 0.08 : 0.92;
  D.view0 = Math.max(0, Math.min(D.duration - D.span, t - D.span * frac));
}

/* 播放/暂停图标切换 */
function syncPlayBtn(){
  const paused = video.paused;
  $('playIcon').style.display = paused ? 'block' : 'none';
  $('pauseIcon').style.display = paused ? 'none' : 'block';
  $('playBtn').title = (paused ? '播放' : '暂停') + ' (空格)';
  $('playBtn').setAttribute('aria-label', paused ? '播放' : '暂停');
}
function togglePlay(){
  D.playTo = null; D.playingKey = null; D.batch = null;
  if (video.paused) video.play().catch(() => {}); else video.pause();
}
$('playBtn').onclick = togglePlay;
video.onplay  = () => syncPlayBtn();
video.onpause = () => { syncPlayBtn(); saveSoon(); };
syncPlayBtn();

/* 进度条：拖动时先预览，松开再真正 seek */
$('seekbar').addEventListener('input', e => {
  if (!D.duration) return;
  dragTime = Math.max(0, Math.min(D.duration, +e.target.value / 1000 * D.duration));
  syncTimeBar();
});
$('seekbar').addEventListener('change', () => {
  if (dragTime == null) return;
  D.playTo = null; D.playingKey = null; D.batch = null;
  D.nav = 'timeline';
  video.currentTime = dragTime;
  dragTime = null; syncTimeBar();
});

/* 音量 / 速度弹出层 */
function closeVbPops(except){
  for (const id of ['volWrap', 'speedWrap']) if (id !== except) $(id).classList.remove('open');
}
$('volBtn').onclick = e => {
  e.stopPropagation();
  const w = $('volWrap'), open = !w.classList.contains('open');
  closeVbPops(); w.classList.toggle('open', open);
};
$('speedBtn').onclick = e => {
  e.stopPropagation();
  const w = $('speedWrap'), open = !w.classList.contains('open');
  closeVbPops(); w.classList.toggle('open', open);
};
document.addEventListener('click', e => { if (!e.target.closest('.vb-wrap')) closeVbPops(); });

function syncVolIcon(){
  const muted = video.muted || video.volume === 0;
  $('volIcon').style.display = muted ? 'none' : 'block';
  $('muteIcon').style.display = muted ? 'block' : 'none';
  $('volBtn').title = muted ? '取消静音' : '音量';
}
$('vol').oninput = e => {
  video.volume = +e.target.value;
  video.muted = video.volume === 0;
  syncVolIcon();
};
$('muteBtn').onclick = () => { video.muted = !video.muted; syncVolIcon(); };
video.addEventListener('volumechange', syncVolIcon);
syncVolIcon();
/* ---------- 0.5× 平滑慢放：相邻帧交叉混合 ----------
   浏览器在 0.5× 时会把每个源帧重复显示两次，30fps 视频实际只有 15fps 的视觉更新。
   这里用三个离屏 canvas 轮流保存相邻源帧，在每个显示帧里按时间做交叉淡化，
   让输出仍有 60fps 的连续变化；快速挥拍会有轻微拖影，但比逐帧跳动顺滑。 */
const slowCv = $('smoothCv');
const slowCtx = slowCv.getContext('2d', {alpha: false});
const slow = {
  on: false, raf: 0, vfc: 0, cw: 0, ch: 0,
  old: null, neu: null, spare: null, start: 0
};
function slowSupported(){ return typeof video.requestVideoFrameCallback === 'function'; }
function slowContext(cv){ return cv.getContext('2d', {alpha: false}); }
function slowMakeBuffers(){
  if (slow.old) return;
  slow.old = document.createElement('canvas');
  slow.neu = document.createElement('canvas');
  slow.spare = document.createElement('canvas');
}
function slowDraw(w){
  if (!slow.on || !slow.cw || !slow.old || !slow.neu) return;
  slowCtx.globalAlpha = 1;
  if (w >= 0.995){
    slowCtx.drawImage(slow.neu, 0, 0, slow.cw, slow.ch);
    return;
  }
  slowCtx.drawImage(slow.old, 0, 0, slow.cw, slow.ch);
  if (w > 0){
    slowCtx.globalAlpha = w;
    slowCtx.drawImage(slow.neu, 0, 0, slow.cw, slow.ch);
    slowCtx.globalAlpha = 1;
  }
}
function slowLayout(){
  if (!slow.on) return;
  const vr = video.getBoundingClientRect(), sr = $('stage').getBoundingClientRect();
  if (vr.width < 2 || vr.height < 2) return;
  slowCv.style.left = (vr.left - sr.left) + 'px';
  slowCv.style.top = (vr.top - sr.top) + 'px';
  slowCv.style.width = vr.width + 'px';
  slowCv.style.height = vr.height + 'px';
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cw = Math.max(1, Math.round(vr.width * dpr));
  const ch = Math.max(1, Math.round(vr.height * dpr));
  if (cw !== slow.cw || ch !== slow.ch){
    slow.cw = cw; slow.ch = ch;
    slowCv.width = cw; slowCv.height = ch;
    slowMakeBuffers();
    for (const c of [slow.old, slow.neu, slow.spare]){ c.width = cw; c.height = ch; }
  }
}
function slowReset(){
  if (!slow.on || !slow.cw || video.readyState < 2) return;
  slowMakeBuffers();
  for (const c of [slow.old, slow.neu, slow.spare]){
    if (c.width !== slow.cw || c.height !== slow.ch){ c.width = slow.cw; c.height = slow.ch; }
  }
  slowContext(slow.old).drawImage(video, 0, 0, slow.cw, slow.ch);
  slowContext(slow.neu).drawImage(video, 0, 0, slow.cw, slow.ch);
  slow.start = performance.now();
  slowDraw(1);
}
function slowFrame(){
  if (!slow.on) return;
  if (!slow.old || !slow.cw){ slowReset(); }
  if (slow.old && slow.cw){
    slowContext(slow.spare).drawImage(video, 0, 0, slow.cw, slow.ch);
    const t = slow.old;
    slow.old = slow.neu;
    slow.neu = slow.spare;
    slow.spare = t;
    slow.start = performance.now();
  }
  slow.vfc = video.paused ? 0 : video.requestVideoFrameCallback(slowFrame);
}
function slowTick(){
  slow.raf = 0;
  if (!slow.on) return;
  if (!video.paused && slow.old && slow.neu){
    const fps = Math.max(1, D.fps || 30);
    const dur = 1000 / (fps * Math.max(0.05, video.playbackRate || 1));
    const w = Math.min(1, Math.max(0, (performance.now() - slow.start) / dur));
    slowDraw(w);
  }
  slow.raf = requestAnimationFrame(slowTick);
}
function slowStartLoop(){
  if (!slow.raf) slow.raf = requestAnimationFrame(slowTick);
}
function slowStopLoop(){
  if (slow.raf) cancelAnimationFrame(slow.raf);
  slow.raf = 0;
}
function slowScheduleFrame(){
  if (slow.vfc && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(slow.vfc);
  slow.vfc = 0;
  if (slow.on && !video.paused) slow.vfc = video.requestVideoFrameCallback(slowFrame);
}
function smoothEnable(){
  if (!slowSupported() || !D.path) return;
  if (slow.on){ slowLayout(); return; }
  if (video.readyState < 2){ return; }
  slow.on = true;
  slowCv.style.display = 'block';
  video.style.opacity = '0';
  slowLayout();
  if (!slow.cw){ smoothDisable(); return; }
  slowReset();
  if (!video.paused){ slowStartLoop(); slowScheduleFrame(); }
}
function smoothDisable(){
  slow.on = false;
  slowStopLoop();
  if (slow.vfc && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(slow.vfc);
  slow.vfc = 0;
  slowCv.style.display = 'none';
  video.style.opacity = '1';
}
/* 速度档位：与弹出菜单一致，+/- 在这个序列里前后跳一档 */
const RATES = [0.25, 0.5, 0.75, 1, 1.5, 2];
function setRate(rate){
  D.rate = rate;
  video.playbackRate = rate;
  $('speedLabel').textContent = String(rate) + '×';
  document.querySelectorAll('.vb-pop.speedpop button')
    .forEach(b => b.classList.toggle('on', Math.abs(+b.dataset.rate - rate) < 1e-3));
  // 慢于 1× 时浏览器会重复显示同一源帧，统一开交叉淡化补帧
  if (rate < 1) smoothEnable(); else smoothDisable();
}
function stepRate(dir){
  const cur = video.playbackRate || 1;
  let i = 0, best = Infinity;
  RATES.forEach((r, k) => { const d = Math.abs(r - cur); if (d < best){ best = d; i = k; } });
  const j = Math.max(0, Math.min(RATES.length - 1, i + dir));
  if (j === i && Math.abs(RATES[i] - cur) < 1e-3){
    toast('已经是最' + (dir > 0 ? '快' : '慢') + '速度 ' + RATES[i] + '×', 1000);
    return;
  }
  setRate(RATES[j]);
  toast('速度 ' + RATES[j] + '×', 900);
}
document.querySelectorAll('.vb-pop.speedpop button').forEach(b => {
  b.onclick = () => { setRate(+b.dataset.rate); closeVbPops(); };
});
/* 音量：↑↓ 每次 5%，到 0 视为静音，从 0 往上会取消静音 */
function applyVolume(v, quiet){
  v = Math.max(0, Math.min(1, Math.round(v * 100) / 100));
  if (v > 0) video.muted = false;
  video.volume = v;
  $('vol').value = v;
  syncVolIcon();
  if (!quiet) toast(v <= 0 ? '静音' : '音量 ' + Math.round(v * 100) + '%', 900);
}
function stepVolume(dir){
  if (video.muted || video.volume === 0){
    if (dir > 0){ video.muted = false; applyVolume(video.volume || 0.05); }
    else toast('静音', 900);
    return;
  }
  applyVolume(video.volume + dir * 0.05);
}
video.addEventListener('play', () => {
  if (!slow.on) return;
  slowLayout(); slowReset(); slowStartLoop(); slowScheduleFrame();
});
video.addEventListener('pause', () => {
  slowStopLoop();
  if (slow.on) slowDraw(1);
});
video.addEventListener('seeked', () => {
  if (!slow.on) return;
  slowReset();
  if (!video.paused){ slowStartLoop(); slowScheduleFrame(); }
});
video.addEventListener('loadeddata', () => {
  if (D.rate < 1) smoothEnable();
});
window.addEventListener('resize', () => { if (slow.on) slowLayout(); });

video.ontimeupdate = () => {
  syncTimeBar();
  checkPlayTo();
  ensurePlayheadVisible();
  updateLive(); markPlayingRow(); draw();
  if (D.skipIdle) maybeSkipIdle();
};
video.onloadedmetadata = () => {
  D.duration = Math.round(video.duration * 100) / 100;
  if (!D.span || D.span > D.duration) D.span = D.duration;
  if (D.span >= D.duration) D.view0 = 0;
  syncTimeBar(); fitCanvas();
};
video.addEventListener('durationchange', syncTimeBar);
video.addEventListener('seeked', () => {
  const t = video.currentTime || 0;
  // 判断这次定位是不是程序自己发起的（跟随检测进度 / 跳过回合间）：
  // 是的话不打扰机标；不是的话说明用户自己改了播放位置。
  const auto = D.autoSeekTo != null && Math.abs(t - D.autoSeekTo) < 0.4;
  D.autoSeekTo = null;
  seeking = false; D.lastSeekAt = Date.now(); pumpSeek(); syncTimeBar();
  if (!auto) onUserSeek(t);
});

/* 检测进度驱动的画面跟随：一次只发一个 seek，完成后才发下一个，
   避免解码器被连续 seek 打断导致画面完全不动 */
let seekTarget = null, seeking = false, seekTimer = null;
function followSeek(t){
  if (t == null || !isFinite(t)) return;
  seekTarget = Math.max(0, Math.min(D.duration - 0.03, t));
  if (!seeking) pumpSeek();
}
function pumpSeek(){
  if (seekTarget == null) return;
  const t = seekTarget; seekTarget = null;
  seeking = true;
  D.autoSeekTo = t;                 // 程序自己发起的定位：不算用户改位置
  try { video.currentTime = t; } catch(_) { seeking = false; }
  clearTimeout(seekTimer);
  seekTimer = setTimeout(() => { seeking = false; pumpSeek(); }, 900);  // 兜底
}

// 视频区点击：人标回合模式 左键=发球/右键=死球；人标击球模式 左键记一拍/右键记干扰；
// 人标球落模式 左键记一次球落/右键删最近的球落；否则左键播放暂停
$('stage').addEventListener('mousedown', e => {
  if (e.target.closest('#videobar') || e.target.closest('button')) return;
  if (D.marking){
    e.preventDefault();
    if (e.button === 0) markStart();
    else if (e.button === 2) markEnd();
  } else if (D.hitMode){
    e.preventDefault();
    if (e.button === 0) markHitNow();
    else if (e.button === 2) markNegNow();
  } else if (D.landMode){
    e.preventDefault();
    if (e.button === 0) markLandNow();
    else if (e.button === 2){
      const tol = 1.5;                       // 右键：删掉 1.5 秒内最近的那个球落
      const t = video.currentTime || 0;
      if (removeLandNear(t, tol)) toast('已删掉这个球落，剩 ' + D.lands.length + ' 个', 1100);
      else toast('附近没有球落标记', 1100);
    }
  } else if (D.audMode){
    e.preventDefault();
    if (e.button === 0) markAudNow();
    else if (e.button === 2){
      const t = video.currentTime || 0;
      if (removeAudNear(t, 1.5)) toast('已删掉这个可闻击球，剩 ' + D.audhits.length + ' 个', 1100);
      else toast('附近没有可闻击球标记', 1100);
    }
  } else if (e.button === 0){
    e.preventDefault();
    togglePlay();
  }
});
$('stage').addEventListener('contextmenu', e => e.preventDefault());

/* ---------- 方向键导航 ----------
   「当前播放列表」分两种上下文，规则互不串：
   - 时间进度（正常播放视频）：未勾「回合」前后 10 秒；勾了「回合」但未勾「长回合」
     跳上/下一个回合；勾了「长回合」只跳 ≥5 秒的回合。
   - 回合列表（点列表某行 / 列表批量播放）：始终按列表当前顺序跳上/下一个回合，
     列表本身已按「人工 / 长回合」筛选；「回合」复选框不影响这里。 */
function navTakeover(){
  D.playTo = null; D.playingKey = null;
  if (D.det && D.det.running && D.follow) D.follow = false;   // 用户接管画面
}
function goTime(t){
  navTakeover();
  D.batch = null;
  video.currentTime = Math.max(0, Math.min(D.duration || 0, t));
  D.viewAuto = true;
  markPlayingRow(); draw();
}
function navTimelineStep(dir){
  // 只在「正常播放视频」的时间轴上下文里：未勾「回合」退化为前后 10 秒
  if (!D.skipIdle){ goTime((video.currentTime || 0) + dir * 10); return; }
  // 勾了「回合」：按时间顺序跳回合；再勾「长回合」时 effectiveRallies() 只留 ≥5s 的
  const longOnly = D.skipShort;
  const rs = effectiveRallies();
  const word = longOnly ? '长回合' : '回合';
  if (!rs.length){ toast('还没有' + word, 1200); return; }
  const t = video.currentTime || 0;
  let g = null;
  if (dir > 0) g = rs.find(x => x.start > t + 0.12);
  else for (let i = rs.length - 1; i >= 0; i--) if (rs[i].end < t - 0.12){ g = rs[i]; break; }
  if (!g){ toast(dir > 0 ? '已经是最后一个' + word : '已经是第一个' + word, 1100); return; }
  goTime(g.start);
  toast((dir > 0 ? '下一个' : '上一个') + word + ' @ ' + fmt(g.start), 950);
}
function navListStep(dir){
  const list = D.batch ? D.batch.list : listSorted();
  if (!list.length){ toast('还没有回合', 1200); return; }
  const t = video.currentTime || 0;
  let i = -1;
  if (D.playingKey) i = list.findIndex(g => rallyKey(g) === D.playingKey);
  if (i < 0) i = list.findIndex(g => t >= g.start - 0.1 && t <= g.end + 0.1);
  if (i < 0){
    // 不在任何回合里：按时间找最近的下一/上一个，再退一格让 i+dir 落到它上面
    let near = -1, nd = Infinity;
    list.forEach((g, k) => {
      const d = dir > 0 ? g.start - t : t - g.end;
      if (d >= 0 && d < nd){ nd = d; near = k; }
    });
    i = near < 0 ? (dir > 0 ? list.length : -1) : near - dir;
  }
  const j = i + dir;
  if (j < 0 || j >= list.length){
    toast(dir > 0 ? '已经是列表最后一个回合' : '已经是列表第一个回合', 1200);
    return;
  }
  const g = list[j];
  navTakeover();
  if (D.batch) D.batch.i = j;               // 批量播放接上新位置，播完继续往后
  if (!video.paused){
    D.playTo = Math.min(D.duration, g.end);
    D.playingKey = rallyKey(g);
  }
  video.currentTime = Math.max(0, g.start);
  D.viewAuto = true;
  markPlayingRow(); draw();
  toast('第 ' + (j + 1) + '/' + list.length + ' 个回合 @ ' + fmt(g.start), 900);
}
function navStep(dir){
  if (!D.path) return;
  // 先分上下文：列表模式永远按列表顺序跳，「回合」复选框不参与
  if (D.nav === 'list') navListStep(dir); else navTimelineStep(dir);
}

/* 快捷键归播放窗口所有：即使焦点落在复选框/按钮/滑块上，
   空格、H、方向键、+- 也只作用于视频，不让控件自己响应 */
document.addEventListener('keydown', e => {
  if (!D.path) return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;   // 保留浏览器快捷键（如 Ctrl +/- 缩放）
  if (e.code === 'Space'){ e.preventDefault(); togglePlay(); return; }
  if (e.key === 'ArrowLeft'){ e.preventDefault(); navStep(-1); return; }
  if (e.key === 'ArrowRight'){ e.preventDefault(); navStep(1); return; }
  if (e.key === 'ArrowUp'){ e.preventDefault(); stepVolume(1); return; }
  if (e.key === 'ArrowDown'){ e.preventDefault(); stepVolume(-1); return; }
  if (e.key === '+' || e.key === '=' || e.code === 'NumpadAdd'){ e.preventDefault(); stepRate(1); return; }
  if (e.key === '-' || e.key === '_' || e.code === 'NumpadSubtract'){ e.preventDefault(); stepRate(-1); return; }
  if (e.key === 'h' || e.key === 'H'){ e.preventDefault(); markHitNow(); return; }
  if (e.key === 'v' || e.key === 'V'){ e.preventDefault(); markAudNow(); return; }
  if (e.key === 'l' || e.key === 'L'){ e.preventDefault(); markLandNow(); return; }
  if (e.key === 'Escape'){ menu.style.display = 'none'; closeVbPops(); }
});
// 某些浏览器在 keyup 才触发 checkbox/button 的 click，这里再挡一道
document.addEventListener('keyup', e => { if (D.path && e.code === 'Space') e.preventDefault(); });

/* 播放到回合结束自动暂停（timeupdate + rAF 双重检查，误差更小）；
   批量播放时接着放下一个，播完最后一段才提示 */
function checkPlayTo(){
  if (D.playTo == null) return;
  if (video.currentTime >= D.playTo - 0.02){
    D.playTo = null;
    D.playingKey = null;
    video.pause();
    markPlayingRow();
    const batch = D.batch;
    if (batch){
      batch.i++;
      if (batch.i < batch.list.length){
        setTimeout(() => { if (D.batch === batch) playBatchCurrent(); }, 320);
        return;
      }
      D.batch = null;
      toast('批量播放完成：' + batch.list.length + ' 个回合');
    } else {
      toast('本回合播放结束');
    }
  }
}
(function loop(){
  if (D.playTo != null) checkPlayTo();
  requestAnimationFrame(loop);
})();

/* ---------- 人工标记 ----------
   两个模式用 checkbox 表示，互斥：勾「人标回合」点画面标回合边界，
   勾「人标击球」点画面记一拍；都不勾时点画面=播放/暂停。 */
function updateMarkTip(){
  const el = $('markTip');
  if (D.marking){
    el.textContent = '人标回合：左键=发球　右键=死球（点回合内改边界，点回合外改相邻回合）';
    el.style.display = 'block';
  } else if (D.hitMode){
    el.textContent = '人标击球：点画面记一拍（同位置再点=撤销）　右键=干扰';
    el.style.display = 'block';
  } else if (D.landMode){
    el.textContent = '人标球落：点画面记一次球落地（同位置再点=撤销）　右键=删掉最近的球落';
    el.style.display = 'block';
  } else if (D.audMode){
    el.textContent = '人标可闻击球：只标「听得见响声」的拍（发球/网前小球太轻就别标）　点画面记一拍，同位置再点=撤销';
    el.style.display = 'block';
  } else {
    el.style.display = 'none';
  }
}
function setMarkMode(on){
  D.marking = !!on;
  $('markMode').checked = D.marking;
  $('markModeWrap').classList.toggle('on', D.marking);
  if (!D.marking && D.pending !== null){ D.pending = null; draw(); renderManualInfo(); }
  updateMarkTip();
}
function setHitMode(on){
  D.hitMode = !!on;
  $('hitMode').checked = D.hitMode;
  $('hitModeWrap').classList.toggle('on', D.hitMode);
  updateMarkTip();
}
function setLandMode(on){
  D.landMode = !!on;
  $('landMode').checked = D.landMode;
  $('landModeWrap').classList.toggle('on', D.landMode);
  updateMarkTip();
}
function setAudMode(on){
  D.audMode = !!on;
  $('audMode').checked = D.audMode;
  $('audModeWrap').classList.toggle('on', D.audMode);
  updateMarkTip();
}
$('markMode').onchange = e => {
  if (e.target.checked && !D.path){ e.target.checked = false; return toast('先打开视频'); }
  if (e.target.checked){ setHitMode(false); setLandMode(false); setAudMode(false); }
  setMarkMode(e.target.checked);
};
$('hitMode').onchange = e => {
  if (e.target.checked && !D.path){ e.target.checked = false; return toast('先打开视频'); }
  if (e.target.checked){ setMarkMode(false); setLandMode(false); setAudMode(false); }
  setHitMode(e.target.checked);
};
$('landMode').onchange = e => {
  if (e.target.checked && !D.path){ e.target.checked = false; return toast('先打开视频'); }
  if (e.target.checked){ setMarkMode(false); setHitMode(false); setAudMode(false); }
  setLandMode(e.target.checked);
};
$('audMode').onchange = e => {
  if (e.target.checked && !D.path){ e.target.checked = false; return toast('先打开视频'); }
  if (e.target.checked){ setMarkMode(false); setHitMode(false); setLandMode(false); }
  setAudMode(e.target.checked);
};
/* 人标清除：只动人标数据，机标结果不受影响；清空前确认一次 */
$('clearManBtn').onclick = () => {
  if (!D.path) return toast('先打开视频');
  const n = D.manual.length;
  if (!n) return toast('没有要清除的人标回合');
  if (!confirm('确定清除全部 ' + n + ' 个人标回合？此操作不可恢复。')) return;
  D.manual = [];
  D.pending = null;
  setMarkMode(false);
  renderManualInfo(); renderList(); draw();
  saveManual(['manual']);
  toast('已清除 ' + n + ' 个人标回合');
};
$('clearHitsBtn').onclick = () => {
  if (!D.path) return toast('先打开视频');
  const n = D.mhits.length, neg = D.nhits.length;
  if (!n && !neg) return toast('没有要清除的人标击球');
  if (!confirm('确定清除全部 ' + n + ' 拍人标击球' +
      (neg ? '（含 ' + neg + ' 个干扰标记）' : '') + '？此操作不可恢复。')) return;
  D.mhits = []; D.nhits = [];
  setHitMode(false);
  renderHitInfo(); renderList(); draw();
  saveManual(['hits', 'neg_hits']);
  toast('已清除 ' + n + ' 拍' + (neg ? '（含 ' + neg + ' 个干扰标记）' : ''));
};
$('clearAudBtn').onclick = () => {
  if (!D.path) return toast('先打开视频');
  const n = D.audhits.length;
  if (!n) return toast('没有要清除的人标可闻击球');
  if (!confirm('确定清除全部 ' + n + ' 拍人标可闻击球？此操作不可恢复。')) return;
  D.audhits = [];
  setAudMode(false);
  renderAudInfo(); renderList(); draw();
  saveManual(['hits_audible']);
  toast('已清除 ' + n + ' 拍可闻击球');
};
$('clearLandBtn').onclick = () => {
  if (!D.path) return toast('先打开视频');
  const n = D.lands.length;
  if (!n) return toast('没有要清除的人标球落');
  if (!confirm('确定清除全部 ' + n + ' 个人标球落？此操作不可恢复。')) return;
  D.lands = [];
  setLandMode(false);
  renderLandInfo(); draw();
  saveManual(['landings']);
  toast('已清除 ' + n + ' 个人标球落');
};

function rallyNo(i){ return '第 ' + (i + 1) + ' 回合'; }

/* 改某个回合的开始时间（左键）：夹在上一回合结束与自身结束之间 */
function setRallyStart(i, t){
  const r = D.manual[i];
  const prev = D.manual[i - 1];
  const lo = prev ? prev[1] + 0.05 : 0;
  const hi = r[1] - 0.3;
  const v = +Math.max(lo, Math.min(t, hi)).toFixed(2);
  if (Math.abs(v - r[0]) < 0.005) return;
  const old = r[0];
  r[0] = v;
  draw(); renderManualInfo(); saveManual();
  toast(rallyNo(i) + ' 开始：' + fmt(old) + ' → ' + fmt(v) +
        (v !== +t.toFixed(2) ? '（已限制在合法范围）' : ''));
}
/* 改某个回合的结束时间（右键） */
function setRallyEnd(i, t){
  const r = D.manual[i];
  const next = D.manual[i + 1];
  const hi = next ? next[0] - 0.05 : Infinity;
  const lo = r[0] + 0.3;
  const v = +Math.min(hi, Math.max(t, lo)).toFixed(2);
  if (Math.abs(v - r[1]) < 0.005) return;
  const old = r[1];
  r[1] = v;
  draw(); renderManualInfo(); saveManual();
  toast(rallyNo(i) + ' 结束：' + fmt(old) + ' → ' + fmt(v) +
        (v !== +t.toFixed(2) ? '（已限制在合法范围）' : ''));
}

/* 左键：回合内 → 改该回合开始；回合外 → 改下一回合开始；没有下一回合 → 新建 */
function markStart(){
  const t = +video.currentTime.toFixed(2);
  const inside = idxForStart(t);
  if (inside >= 0) return setRallyStart(inside, t);
  const next = D.manual.findIndex(([a]) => a > t + 0.001);
  if (next >= 0) return setRallyStart(next, t);
  D.pending = t;
  draw(); renderManualInfo();
  toast('新回合发球 @ ' + fmt(t) + '，右键标死球');
}

/* 右键：回合内 → 改该回合结束；回合外 → 改上一回合结束 */
function markEnd(){
  const t = +video.currentTime.toFixed(2);
  if (D.pending !== null){
    if (t - D.pending < 0.3) return toast('区间太短，已忽略');
    const s0 = D.pending;
    D.pending = null;
    D.manual.push([s0, t]);
    D.manual.sort((a, b) => a[0] - b[0]);
    draw(); renderManualInfo(); saveManual();
    toast('已新增回合 ' + fmt(s0) + '–' + fmt(t));
    return;
  }
  const inside = idxForEnd(t);
  if (inside >= 0) return setRallyEnd(inside, t);
  let prev = -1;
  for (let k = 0; k < D.manual.length; k++) if (D.manual[k][1] < t - 0.001) prev = k;
  if (prev >= 0) return setRallyEnd(prev, t);
  toast('此位置之前还没有回合，无法设置死球');
}
function renderManualInfo(){
  const n = D.manual.length;
  let s = n + ' 个';
  if (n) s += '，最后一个 ' + fmt(D.manual[n - 1][0]) + '–' + fmt(D.manual[n - 1][1]);
  if (D.pending !== null) s += '（新回合 ' + fmt(D.pending) + ' 开始，右键标死球）';
  $('manualInfo').textContent = s;
}
function renderDetMemo(){
  const el = $('detMemo');
  if (!el) return;
  if (D.det && D.det.running) return;
  const parts = [];
  if (D.detectedUntil > 0.5) parts.push('已检测到 ' + fmt(D.detectedUntil));
  parts.push('累计 ' + D.auto.length + ' 个回合');
  if (D.detectedUntil >= D.duration - 1 && D.duration > 0) parts.push('（整片已完成）');
  el.textContent = parts.join('，');
}
function saveManual(forceKeys){
  // forceKeys：需要豁免「骤降保护」的类别（数组，如 ['landings']）。
  // 清空某一类时只豁免那一类，免得标签页一旧就连别的标注一起覆盖回去。
  if (!D.path) return;
  fetch('/api/manual', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({manual: D.manual, hits: D.mhits, neg_hits: D.nhits,
                           landings: D.lands, hits_audible: D.audhits,
                           force_keys: forceKeys || []})}).catch(() => {});
}

/* ---------- 标记击球 ---------- */
const hitTime = h => (typeof h === 'number' ? h : (Array.isArray(h) ? h[0] : (h && h.t)));
function normHits(list){
  return (list || []).map(hitTime).filter(v => typeof v === 'number' && isFinite(v))
    .sort((a, b) => a - b);
}
/* 起点晚于终点的旧标注（误点造成）统一纠正过来，否则列表里会出现负长度回合 */
function normPairs(list){
  return (list || []).map(x => (x[1] < x[0] ? [x[1], x[0]] : [x[0], x[1]]))
    .sort((a, b) => a[0] - b[0]);
}
function renderHitInfo(){
  let s = D.mhits.length + ' 拍';
  if (D.mhits.length) s += '，最后一拍 ' + fmt(D.mhits[D.mhits.length - 1]);
  if (D.nhits.length) s += '；干扰 ' + D.nhits.length + ' 个';
  if (D.ahits.length) s += '（自动 ' + D.ahits.length + ' 拍）';
  if (D.fhits.length) s += '（朋友 ' + D.fhits.length + ' 拍）';
  $('hitInfo').textContent = s;
}
let friendLoading = false;
async function loadFriendHits(){
  if (!D.path || friendLoading) return;
  friendLoading = true;
  try{
    const j = await (await fetch('/api/friend')).json();
    if (j.hits){ D.fhits = normHits(j.hits); renderHitInfo(); draw(); }
    if (j.error) toast('朋友击球识别失败：' + j.error, 3200);
  }catch(e){}
  finally{ friendLoading = false; }
}
/* 拉回服务端存的信号轨道（击球声强度 / 画面运动量）。
   检测时这两条曲线是浏览器增量拿的，刷新一下就没了；
   服务端按视频存了一份，这里读回来，时间轴上照样能看。 */
async function loadSignalTrack(){
  if (!D.path) return;
  try{
    const j = await (await fetch('/api/signal')).json();
    if (!j) return;
    D.hits = j.hits || [];
    D.motion = j.motion || [];
    if (D.showSig) draw();
  }catch(e){}
}
function addHit(t){
  const v = +Math.max(0, Math.min(D.duration || t, t)).toFixed(2);
  if (D.mhits.some(x => Math.abs(x - v) < 0.06)) return false;
  D.mhits.push(v);
  D.mhits.sort((a, b) => a - b);
  D.nhits = D.nhits.filter(x => Math.abs(x - v) > 0.06);   // 同一拍只留一个标签
  saveManual(); draw(); renderHitInfo();
  return true;
}
function addNeg(t){
  const v = +Math.max(0, Math.min(D.duration || t, t)).toFixed(2);
  if (D.nhits.some(x => Math.abs(x - v) < 0.06)) return false;
  D.nhits.push(v);
  D.nhits.sort((a, b) => a - b);
  D.mhits = D.mhits.filter(x => Math.abs(x - v) > 0.06);
  saveManual(); draw(); renderHitInfo();
  return true;
}
function removeHitNear(t, tol){
  let best = -1, bd = tol, kind = '';
  D.mhits.forEach((x, i) => {
    const d = Math.abs(x - t);
    if (d < bd){ bd = d; best = i; kind = 'hit'; }
  });
  D.nhits.forEach((x, i) => {
    const d = Math.abs(x - t);
    if (d < bd){ bd = d; best = i; kind = 'neg'; }
  });
  if (!kind) return false;
  if (kind === 'hit') D.mhits.splice(best, 1); else D.nhits.splice(best, 1);
  saveManual(); draw(); renderHitInfo();
  return true;
}
/* 在播放头处记一拍（同一位置再记一次 = 撤销） */
function markHitNow(){
  if (!D.path) return toast('先打开视频');
  const t = video.currentTime || 0;
  const v = +Math.max(0, Math.min(D.duration || t, t)).toFixed(2);
  // 当前时刻已有标记 → 删掉（H 键是开关：标错了原地再按一次即可撤销）
  const i = D.mhits.findIndex(x => Math.abs(x - v) < 0.25);
  if (i >= 0){
    const old = D.mhits[i];
    D.mhits.splice(i, 1);
    saveManual(); draw(); renderHitInfo();
    toast('已撤销 ' + fmt(old) + ' 这一拍，剩 ' + D.mhits.length + ' 拍', 1200);
    return;
  }
  if (addHit(v)) toast('击球 @ ' + fmt(v) + '，共 ' + D.mhits.length + ' 拍', 1100);
  else toast('这个位置已经标过了', 1200);
}
/* 在播放头处标一个干扰点（邻场击球/杂音），当负样本 */
function markNegNow(){
  if (!D.path) return toast('先打开视频');
  const t = video.currentTime || 0;
  if (addNeg(t)) toast('干扰 @ ' + fmt(t) + '，共 ' + D.nhits.length + ' 个', 1200);
  else toast('这个位置已经标过了', 1200);
}
// 右键「人标击球」标签 = 把当前位置标成干扰
$('hitModeWrap').oncontextmenu = e => { e.preventDefault(); markNegNow(); };

/* ---------- 标记球落 ---------- */
function addLand(t){
  const v = +Math.max(0, Math.min(D.duration || t, t)).toFixed(2);
  if (D.lands.some(x => Math.abs(x - v) < 0.06)) return false;
  D.lands.push(v);
  D.lands.sort((a, b) => a - b);
  saveManual(); draw(); renderLandInfo();
  return true;
}
function removeLandNear(t, tol){
  let best = -1, bd = tol;
  D.lands.forEach((x, i) => {
    const d = Math.abs(x - t);
    if (d < bd){ bd = d; best = i; }
  });
  if (best < 0) return false;
  D.lands.splice(best, 1);
  saveManual(); draw(); renderLandInfo();
  return true;
}
/* 在播放头处记一次球落（同一位置再记一次 = 撤销） */
function markLandNow(){
  if (!D.path) return toast('先打开视频');
  const t = video.currentTime || 0;
  const v = +Math.max(0, Math.min(D.duration || t, t)).toFixed(2);
  const i = D.lands.findIndex(x => Math.abs(x - v) < 0.25);
  if (i >= 0){
    const old = D.lands[i];
    D.lands.splice(i, 1);
    saveManual(); draw(); renderLandInfo();
    toast('已撤销 ' + fmt(old) + ' 这一次球落，剩 ' + D.lands.length + ' 个', 1200);
    return;
  }
  if (addLand(v)) toast('球落 @ ' + fmt(v) + '，共 ' + D.lands.length + ' 个', 1100);
  else toast('这个位置已经标过了', 1200);
}
function renderLandInfo(){
  let s = D.lands.length + ' 个球落';
  if (D.lands.length) s += '，最后一次 ' + fmt(D.lands[D.lands.length - 1]);
  $('landInfo').textContent = s;
}

/* ---------- 标记「可闻击球」 ----------
   与「人标击球」（所有击球，含很轻的）并存的一套独立标注：
   只标「听得见响声」的拍。两套一减，就知道哪些拍声音太轻、机器不可能靠音频找到。 */
function addAud(t){
  const v = +Math.max(0, Math.min(D.duration || t, t)).toFixed(2);
  if (D.audhits.some(x => Math.abs(x - v) < 0.06)) return false;
  D.audhits.push(v);
  D.audhits.sort((a, b) => a - b);
  saveManual(); draw(); renderAudInfo();
  return true;
}
function removeAudNear(t, tol){
  let best = -1, bd = tol;
  D.audhits.forEach((x, i) => {
    const d = Math.abs(x - t);
    if (d < bd){ bd = d; best = i; }
  });
  if (best < 0) return false;
  D.audhits.splice(best, 1);
  saveManual(); draw(); renderAudInfo();
  return true;
}
/* 在播放头处记一拍可闻击球（同一位置再记一次 = 撤销） */
function markAudNow(){
  if (!D.path) return toast('先打开视频');
  const t = video.currentTime || 0;
  const v = +Math.max(0, Math.min(D.duration || t, t)).toFixed(2);
  const i = D.audhits.findIndex(x => Math.abs(x - v) < 0.25);
  if (i >= 0){
    const old = D.audhits[i];
    D.audhits.splice(i, 1);
    saveManual(); draw(); renderAudInfo();
    toast('已撤销 ' + fmt(old) + ' 这一拍，剩 ' + D.audhits.length + ' 拍', 1200);
    return;
  }
  if (addAud(v)) toast('可闻击球 @ ' + fmt(v) + '，共 ' + D.audhits.length + ' 拍', 1100);
  else toast('这个位置已经标过了', 1200);
}
function renderAudInfo(){
  let s = D.audhits.length + ' 拍可闻';
  if (D.audhits.length) s += '，最后一拍 ' + fmt(D.audhits[D.audhits.length - 1]);
  // 顺带报一下「所有击球里没被标成可闻」的数量，提醒用户还没标完
  const all = D.mhits.length;
  if (all) s += '（所有击球 ' + all + ' 拍）';
  $('audInfo').textContent = s;
}

/* ---------- 打开视频 ---------- */
$('openBtn').onclick = async () => {
  if (D.det && D.det.running) return toast('检测进行中，先终止检测');
  $('openBtn').textContent = '请在弹窗中选择…';
  $('openBtn').disabled = true;
  try{
    const r = await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
      body: '{}'});
    const j = await r.json();
    if (j.cancelled){ if (j.error) toast(j.error); return; }
    applyOpen(j);
  }catch(e){ toast('打开失败：' + e.message); }
  finally{ $('openBtn').textContent = '打开视频'; $('openBtn').disabled = false; }
};

function applyOpen(j){
  D.path = j.path; D.name = j.name; D.duration = j.video.duration;
  D.fps = j.video.fps > 1 ? j.video.fps : 30;
  D.token = j.token; D.proxyToken = j.proxyToken || null;
  D.nav = 'timeline';
  smoothDisable();
  D.resumeTime = j.state.time || 0;
  D.manual = normPairs(j.state.manual);
  D.auto = j.state.auto || [];
  D.detectedUntil = j.state.detectedUntil || 0;
  D.mhits = normHits(j.state.hits);
  D.nhits = normHits(j.state.neg_hits);
  D.ahits = normHits(j.state.auto_hits);
  D.lands = normHits(j.state.landings || []);
  D.audhits = normHits(j.state.hits_audible || []);
  D.playTo = null; D.playingKey = null; D.follow = true;
  D.pending = null; D.marking = false;
  D.hits = []; D.motion = []; D.det = null;
  D.fhits = []; D.bgFrom = null;
  D.seen = {seg: 0, hit: 0, mot: 0};
  _racketOn.man = null; _racketOn.auto = null;   // 换视频后允许同一时刻重新闪
  setMarkMode(false); setHitMode(false); setLandMode(false); setAudMode(false);
  $('markTip').style.display = 'none';
  $('empty').style.display = 'none';
  $('vname').innerHTML = '<b>' + escapeHtml(j.name) + '</b> · ' + fmt(j.video.duration) +
    ' · ' + (j.video.width || '?') + '×' + (j.video.height || '?') + ' · ' + (j.video.vcodec || '');
  renderManualInfo(); renderHitInfo(); renderLandInfo(); renderAudInfo(); renderList(); renderDetMemo(); showProgress(false);
  updateLive();
  loadFriendHits();
  loadSignalTrack();

  const src = j.playable ? ('/video?token=' + D.token) : (D.proxyToken ? ('/video?token=' + D.proxyToken) : null);
  if (src){
    video.src = src;
    D.span = (j.state.viewSpan > 0 ? j.state.viewSpan : j.video.duration);
    if (D.span >= j.video.duration) D.view0 = 0; else D.view0 = j.state.viewStart || 0;
    video.addEventListener('loadedmetadata', () => {
      video.playbackRate = D.rate;
      const t0 = Math.min(j.state.time || 0, Math.max(0, j.video.duration - 0.1));
      D.autoSeekTo = t0;                    // 恢复上次的播放位置：不是用户改位置
      video.currentTime = t0;
      fitCanvas();
    }, {once: true});
    video.addEventListener('loadeddata', () => {
      if (D.rate === 0.5) smoothEnable();
    }, {once: true});
    syncTimeBar();
  } else {
    toast('该编码浏览器不能直接播放，正在生成可播放副本…', 4000);
    buildProxy();
  }
  saveSoon();
}

async function buildProxy(){
  await fetch('/api/proxy/build', {method:'POST'});
  const timer = setInterval(async () => {
    const p = await (await fetch('/api/proxy/status')).json();
    if (p.running){
      $('scanBadge').style.display = 'block';
      $('scanBadge').textContent = '生成可播放副本 ' + Math.round((p.progress || 0) * 100) + '%';
      return;
    }
    clearInterval(timer);
    $('scanBadge').style.display = 'none';
    if (p.token){
      D.proxyToken = p.token;
      video.src = '/video?token=' + p.token;
      video.addEventListener('loadedmetadata', () => {
        const t0 = Math.min(D.resumeTime || 0, Math.max(0, D.duration - 0.1));
        D.autoSeekTo = t0;                    // 恢复上次播放位置：不是用户改位置
        video.currentTime = t0;
        fitCanvas();
      }, {once: true});
      toast('已生成可播放副本');
    } else {
      toast('副本生成失败：' + (p.error || '未知错误'), 5000);
    }
  }, 800);
}

/* ---------- 自动检测 ---------- */
async function startDetect(opts){
  const bg = !!(opts && opts.bg);          // 后台模式：不打断播放、不跟随画面
  if (!D.path) return toast('先打开视频');
  if (D.det && D.det.running) return toast('检测已在进行中');
  const from = +(video.currentTime || 0).toFixed(2);
  try{
    const r = await fetch('/api/detect/start', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({from})});
    const j = await r.json();
    if (!r.ok) return toast(j.error || '启动失败');
    if (j.gen != null) D.detGen = j.gen;
    D.det = {start: j.start, end: j.end, processed: j.start, progress: 0,
             running: true, paused: false, in_rally: false, live: null,
             wrap: j.start > 2.0, pass_i: 0};
    D.seen = {seg: 0, hit: 0, mot: 0};
    D.hits = []; D.motion = [];
    if (bg){
      D.follow = false;                    // 画面交给用户，检测在后台跑
    } else {
      D.playTo = null; D.playingKey = null;
      D.follow = true;
      video.pause();                       // 检测时由进度驱动画面
      followSeek(j.start);
    }
    showProgress(true); updateProgress();
    draw();
    toast(bg ? '后台检测：从 ' + fmt(j.start) + ' 往后扫' : '从 ' + fmt(j.start) + ' 开始检测', 1800);
    pollDetect();
  }catch(e){ toast('启动失败：' + e.message); }
}
$('detectBtn').onclick = () => startDetect();

/* ---------- 用户改播放位置 → 机标跟着切过去 ----------
   拖进度条、按方向键跳回合、点列表行，都是「用户改位置」。
   这时正在跑的机标要立刻从新位置继续扫，而不是接着扫它原来那一段。
   画面同时交给用户（不再被检测进度拖走），跟点时间轴时的老行为一致。 */
function onUserSeek(t){
  if (!D.det || !D.det.running) return;
  if (D.follow){ D.follow = false; toast('已暂停画面跟随（检测仍在继续）', 1600); }
  retargetDetect(t);
}
let retargetPending = null, retargetBusy = false;
function retargetDetect(t){
  retargetPending = t;
  if (retargetBusy) return;
  retargetBusy = true;
  (async () => {
    try{
      while (retargetPending != null){
        const want = retargetPending; retargetPending = null;
        const r = await fetch('/api/detect/retarget', {method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({t: want})});
        const j = await r.json();
        if (j.gen != null && j.gen !== D.detGen){
          D.detGen = j.gen;
          D.seen = {seg: 0, hit: 0, mot: 0};
          D.hits = []; D.motion = [];
        }
        if (j.running && !j.skip) toast('机标已切到 ' + fmtShort(want), 1200);
      }
    }catch(e){}
    finally{ retargetBusy = false; }
  })();
}

let pollTimer = null;
function pollDetect(){
  clearTimeout(pollTimer);
  const q = '?after_seg=' + D.seen.seg + '&after_hit=' + D.seen.hit + '&after_mot=' + D.seen.mot;
  pollTimer = setTimeout(async () => {
    try{
      const s = await (await fetch('/api/detect/status' + q)).json();
      if (!s.exists){ showProgress(false); return; }
      // 作业被换过（用户改位置后重新起扫）：增量计数要归零，
      // 否则新作业的曲线会按旧下标去取，前半段永远取不到。
      if (s.gen != null && s.gen !== D.detGen){
        D.detGen = s.gen;
        D.seen = {seg: 0, hit: 0, mot: 0};
        D.hits = []; D.motion = [];
      } else {
        if (s.hits.length) D.hits.push(...s.hits);
        if (s.motion.length) D.motion.push(...s.motion);
        D.seen.hit += s.hits.length; D.seen.mot += s.motion.length;
      }
      D.det = {start: s.start, end: s.end, processed: s.processed, progress: s.progress,
               running: s.running, paused: s.paused, in_rally: !!s.in_rally,
               live: s.live || null, wrap: !!s.wrap, pass_i: s.pass_i || 0};
      applyAuto(s.auto || []);
      if (s.auto_hits) D.ahits = normHits(s.auto_hits);
      D.detectedUntil = Math.max(D.detectedUntil, s.processed);

      // 画面跟随检测进度（到片尾后自动回到开头继续）
      if (s.running && !s.paused && D.follow){
        followSeek(Math.min(D.duration - 0.03, s.processed));
        if (s.processed < D.view0 - 0.5)
          D.view0 = Math.max(0, Math.min(D.duration - D.span, s.processed - D.span * 0.15));
        else if (s.processed > D.view0 + D.span * 0.92)
          D.view0 = Math.max(0, Math.min(D.duration - D.span, s.processed - D.span * 0.72));
      }

      updateProgress(); renderList(); renderDetMemo(); renderHitInfo(); updateLive(); draw();
      if (s.running){
        $('scan').style.display = 'block';
        $('scanBadge').style.display = 'block';
        $('scanBadge').textContent = (s.paused ? '已暂停 ' : '机标中 ') +
          Math.round(s.progress * 100) + '%';
        pollDetect();
      } else {
        $('scan').style.display = 'none';
        $('scanBadge').style.display = 'none';
        $('pauseBtn').textContent = '暂停';
        showProgress(false);
        await refreshAuto();            // 取服务端合并后的最终结果
        D.det = null; renderDetMemo(); draw();
        toast('检测完成：共 ' + D.auto.length + ' 个回合' + (s.error ? '（' + s.error + '）' : ''));
        saveSoon(true);
      }
    }catch(e){ pollTimer = setTimeout(pollDetect, 1200); }
  }, 380);
}

/* 用服务端的权威列表整体替换（检测中每 0.4s 一次），只给真正新增的片段打高亮 */
function applyAuto(list){
  const old = D.auto || [];
  const isNew = g => !old.some(o => Math.min(o.end, g.end) - Math.max(o.start, g.start) > 0.01);
  D.auto = list.map(g => Object.assign({}, g, {_new: isNew(g)}));
  renderList();
}

async function refreshAuto(){
  try{
    const st = await (await fetch('/api/state')).json();
    if (!st.open) return;
    D.auto = st.auto || [];
    D.detectedUntil = st.detectedUntil || 0;
    renderList(); renderDetMemo(); draw();
  }catch(e){}
}

$('pauseBtn').onclick = async () => {
  if (!D.det || !D.det.running) return;
  const paused = !D.det.paused;
  await fetch('/api/detect/pause', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({paused})});
  D.det.paused = paused;
  $('pauseBtn').textContent = paused ? '继续' : '暂停';
  toast(paused ? '已暂停' : '继续检测');
};
$('stopBtn').onclick = async () => {
  await fetch('/api/detect/stop', {method:'POST'});
  toast('已终止检测，保留已得到的结果');
  D.follow = true;
  setTimeout(refreshAuto, 900);
  saveSoon(true);
};
$('clearAutoBtn').onclick = async () => {
  if (!D.path) return toast('先打开视频');
  try{
    const r = await fetch('/api/auto/clear', {method:'POST'});
    const j = await r.json();
    if (!r.ok) return toast(j.error || '清除失败');
    clearTimeout(pollTimer);
    D.auto = []; D.ahits = []; D.detectedUntil = 0;
    D.det = null; D.hits = []; D.motion = [];
    D.seen = {seg: 0, hit: 0, mot: 0};
    D.follow = true;
    D.bgFrom = null; D.bgStarting = false;   // 清空后重新播放要能再次自动起扫
    showProgress(false);
    $('scan').style.display = 'none'; $('scanBadge').style.display = 'none';
    $('pauseBtn').textContent = '暂停';
    renderList(); renderDetMemo(); renderHitInfo(); updateLive(); draw();
    toast('已清除机标结果（人标保留）');
    saveSoon(true);
  }catch(e){ toast('清除失败：' + e.message); }
};

function showProgress(on){
  $('prog').style.display = on ? 'flex' : 'none';
  $('lgProg').style.display = on ? '' : 'none';
}
function updateProgress(){
  if (!D.det) return;
  const p = D.det.progress || 0;
  $('progBar').style.width = (p * 100).toFixed(1) + '%';
  $('progText').textContent = (D.det.running
      ? (D.det.paused ? '已暂停 ' : (D.det.pass_i > 0 ? '回到开头继续 ' : '检测中 '))
      : '已结束 ') +
    Math.round(p * 100) + '% · 已处理 ' + fmt(D.det.processed) + ' / ' + fmt(D.det.end) +
    ' · ' + D.auto.length + ' 个回合';
  $('scan').querySelector('i').style.width = (p * 100).toFixed(1) + '%';
}

/* ---------- 回合列表 ---------- */
/* 拍数：机标回合自带 hits；人标回合按时间区间内的击球标记统计。
   完全没有击球数据时按 1 拍兜底，避免所有回合分数都变成 0。 */
function rallyHits(g){
  if (Number.isFinite(g.hits)) return g.hits;
  const src = g.src === 'manual' ? D.mhits : D.ahits;
  return (src || []).filter(t => t >= g.start - 0.05 && t <= g.end + 0.05).length;
}
function rallyScore(g){
  const dur = g.duration != null ? g.duration : g.end - g.start;
  return dur * Math.max(1, rallyHits(g));
}

function syncSelectAll(list){
  const n = list.filter(g => D.selected.has(rallyKey(g))).length;
  const all = $('selectAll');
  all.checked = list.length > 0 && n === list.length;
  all.indeterminate = n > 0 && n < list.length;
  $('selInfo').textContent = !list.length ? '' : (n ? '已选 ' + n : '未选中则播放/共享全部');
}
function selectedRallies(){
  return listSorted().filter(g => D.selected.has(rallyKey(g)));
}
function renderList(){
  const box = $('rallies');
  const list = listSorted();
  // 过滤/检测更新后丢掉已不在列表里的勾选项
  const visible = new Set(list.map(rallyKey));
  for (const k of Array.from(D.selected)) if (!visible.has(k)) D.selected.delete(k);
  syncSelectAll(list);
  $('listCount').textContent = list.length || D.hiddenShort
    ? '(' + list.length + (D.hiddenShort ? '，隐藏 ' + D.hiddenShort + ' 个<5s' : '') + ')'
    : '';
  if (!list.length){
    box.innerHTML = '<div id="listEmpty">' + (D.hiddenShort
      ? '全部 ' + D.hiddenShort + ' 个回合都短于 5 秒，已被「长回合」隐藏。'
      : '还没有机标结果。<br>点「机标」开始。') + '</div>';
    return;
  }
  box.innerHTML = '';
  list.forEach((g, i) => {
    const dur = g.duration != null ? g.duration : g.end - g.start;
    const heat = g.intensity != null ? g.intensity : 1;
    const hits = rallyHits(g);
    const key = rallyKey(g);
    const el = document.createElement('div');
    el.className = 'item' + (g._new ? ' new' : '') + (g.src === 'manual' ? ' man' : '') +
      (D.playingKey && D.playingKey === key ? ' playing' : '');
    g._new = false;
    el.innerHTML = '<input type="checkbox" class="pick" aria-label="选中该回合">' +
      '<div class="rk">' + (i + 1) + '</div><div class="main">' +
      '<div class="tr">' + fmt(g.start) + ' – ' + fmt(g.end) + '</div>' +
      '<div class="meta">' + (g.src === 'manual' ? '<span class="badge">人工</span>' : '') +
      '<span class="dur">' + dur.toFixed(1) + 's</span>' +
      (g.src === 'manual' ? '' : '<span class="heat">激烈 ' + heat.toFixed(2) + '</span>') +
      '<span>' + hits + ' 拍</span></div></div>' +
      '<div class="share">分享</div>';
    const pick = el.querySelector('.pick');
    pick.checked = D.selected.has(key);
    pick.onclick = ev => ev.stopPropagation();
    pick.onchange = () => {
      if (pick.checked) D.selected.add(key); else D.selected.delete(key);
      syncSelectAll(listSorted());
    };
    el.onclick = () => playRally(g);
    el.oncontextmenu = ev => { ev.preventDefault(); openMenu(ev.clientX, ev.clientY, g); };
    el.querySelector('.share').onclick = ev => { ev.stopPropagation(); shareRally(g); };
    box.appendChild(el);
  });
}

$('selectAll').onchange = e => {
  const list = listSorted();
  if (e.target.checked) list.forEach(g => D.selected.add(rallyKey(g)));
  else D.selected.clear();
  renderList();
};
$('playSelBtn').onclick = () => {
  const chosen = selectedRallies();
  playBatch(chosen.length ? chosen : listSorted());
};
$('shareSelBtn').onclick = () => {
  const chosen = selectedRallies();
  shareBatch(chosen.length ? chosen : listSorted());
};

function cancelBatch(){ D.batch = null; }
function playRally(g){
  D.batch = null;                               // 单击回合 = 退出批量播放
  playOne(g);
}
function playOne(g){
  if (!D.path) return;
  if (D.det && D.det.running) D.follow = false;   // 用户接管画面，不再跟随检测
  D.nav = 'list';                                 // 从列表播放 = 列表上下文
  // g.start / g.end 已经是「标注时间前后各 +1s」的结果，这里不再额外加余量
  const a = Math.max(0, g.start);
  const b = Math.min(D.duration, g.end);
  D.playTo = b;
  D.playingKey = rallyKey(g);
  seeking = false; seekTarget = null; clearTimeout(seekTimer);
  if (Math.abs(video.currentTime - a) > 0.06) video.currentTime = a;
  video.play().catch(() => {});
  if (D.view0 + D.span < g.start || D.view0 > g.end)
    D.view0 = Math.max(0, Math.min(Math.max(0, D.duration - D.span), g.start - D.span * 0.3));
  markPlayingRow(); draw();
}
function playBatch(list){
  if (!D.path) return toast('先打开视频');
  if (!list.length) return toast('没有可播放的回合');
  D.batch = {list: list.slice(), i: 0};
  playBatchCurrent();
}
function playBatchCurrent(){
  const b = D.batch;
  if (!b) return;
  if (b.i >= b.list.length){
    D.batch = null; D.playTo = null; D.playingKey = null;
    video.pause(); markPlayingRow();
    toast('批量播放完成');
    return;
  }
  playOne(b.list[b.i]);
}

function markPlayingRow(){
  const rows = document.querySelectorAll('.item');
  if (!rows.length) return;
  const list = listSorted();
  rows.forEach((el, i) => {
    const g = list[i];
    if (!g) return;
    const on = D.playingKey === rallyKey(g) && D.playTo != null;
    el.classList.toggle('playing', on);
  });
}

/* ---------- 右键菜单 ---------- */
const menu = $('menu');
function openMenu(x, y, g){
  menu.innerHTML = '';
  const add = (text, fn, sub) => {
    const d = document.createElement('div');
    d.innerHTML = text + (sub ? ' <small>' + sub + '</small>' : '');
    d.onclick = ev => { ev.stopPropagation(); menu.style.display = 'none'; fn(); };
    menu.appendChild(d);
  };
  add('▶ 播放该回合', () => playRally(g), fmt(g.start) + '–' + fmt(g.end));
  add('分享到微信（导出并复制）', () => shareRally(g), '自动导出，直接 Ctrl+V');
  add('复制时间码', () => copyText(fmtShort(g.start) + ' - ' + fmtShort(g.end)));
  const sep = document.createElement('div'); sep.className = 'sep'; menu.appendChild(sep);
  add('导出该回合片段 (720p)', async () => {
    toast('正在导出片段…', 60000);
    const r = await fetch('/api/clip/start', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({start: g.start, end: g.end})});
    const j = await r.json();
    if (!j.ok) return toast('导出失败：' + (j.error || ''));
    const p = j.cached ? j.path : await pollClip();
    if (!p) return;
    D.clipPaths[g.start] = p;
    toast('已导出：' + p.split(/[\\/]/).pop());
  });
  add('打开片段所在文件夹', () => {
    const p = D.clipPaths[g.start];
    if (!p) return toast('请先导出片段');
    fetch('/api/reveal', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path: p})});
  });
  menu.style.display = 'block';
  const rect = menu.getBoundingClientRect();
  menu.style.left = Math.min(x, window.innerWidth - rect.width - 8) + 'px';
  menu.style.top = Math.min(y, window.innerHeight - rect.height - 8) + 'px';
}
document.addEventListener('click', () => menu.style.display = 'none');
document.addEventListener('contextmenu', e => { if (!e.target.closest('.item')) menu.style.display = 'none'; });

async function pollClip(){
  const t0 = Date.now();
  for(;;){
    await sleep(350);
    let s;
    try{ s = await (await fetch('/api/clip/status')).json(); }catch(e){ continue; }
    if (s.running){
      toast('正在导出片段 ' + Math.round((s.progress || 0) * 100) + '% …', 60000);
      if (Date.now() - t0 > 180000){ toast('导出超时', 4000); return null; }
      continue;
    }
    if (s.error){ toast('导出失败：' + s.error, 5000); return null; }
    if (s.path) return s.path;
    toast('导出失败', 4000); return null;
  }
}

async function shareRally(g){
  if (!D.path) return;
  if (D.sharing) return toast('正在导出，请稍候…');
  D.sharing = true;
  try{
    toast('正在导出 ' + fmt(g.start) + '–' + fmt(g.end) + ' …', 60000);
    const r = await fetch('/api/clip/start', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({start: g.start, end: g.end})});
    const j = await r.json();
    if (!j.ok) return toast('导出失败：' + (j.error || ''), 4000);
    const path = j.cached ? j.path : await pollClip();
    if (!path) return;
    D.clipPaths[g.start] = path;
    const c = await (await fetch('/api/clipboard', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path})})).json();
    if (c.ok) toast('已导出并复制：' + path.split(/[\\/]/).pop() + '，在微信里 Ctrl+V 即可发送', 6000);
    else toast('已导出到 ' + path + '，但复制失败：' + (c.error || ''), 6000);
  }catch(e){ toast('分享失败：' + e.message, 4000); }
  finally{ D.sharing = false; }
}

async function shareBatch(list){
  if (!D.path) return toast('先打开视频');
  if (!list.length) return toast('没有可共享的回合');
  if (D.sharing) return toast('正在导出，请稍候…');
  D.sharing = true;
  const paths = [];
  try{
    toast('正在导出 ' + list.length + ' 个回合…', 60000);
    for (let i = 0; i < list.length; i++){
      const g = list[i];
      try{
        const r = await fetch('/api/clip/start', {method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({start: g.start, end: g.end})});
        const j = await r.json();
        if (!j.ok){ toast('第 ' + (i + 1) + ' 个导出失败：' + (j.error || ''), 4000); continue; }
        const p = j.cached ? j.path : await pollClip();
        if (p){ paths.push(p); D.clipPaths[g.start] = p; }
      }catch(e){ toast('第 ' + (i + 1) + ' 个导出失败：' + e.message, 4000); }
    }
    if (!paths.length) return toast('没有导出成功的文件', 4000);
    const c = await (await fetch('/api/clipboard', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({paths})})).json();
    if (c.ok) toast('已导出并复制 ' + paths.length + ' 个片段，微信里 Ctrl+V 即可发送', 6000);
    else toast('已导出 ' + paths.length + ' 个片段，但复制失败：' + (c.error || ''), 6000);
  }finally{ D.sharing = false; }
}

async function copyText(t){
  try { await navigator.clipboard.writeText(t); toast('已复制：' + t); }
  catch(e){
    const ta = document.createElement('textarea');
    ta.value = t; document.body.appendChild(ta); ta.select();
    document.execCommand('copy'); ta.remove(); toast('已复制');
  }
}

/* ---------- 时间轴 ---------- */
let W = 0, H = 0, hoverX = null, dragging = false, dragX = 0, dragV0 = 0;
const PADL = 78, PADR = 10;
const xOf = t => PADL + (t - D.view0) / D.span * (W - PADL - PADR);
const tOf = x => D.view0 + (x - PADL) / Math.max(1, W - PADL - PADR) * D.span;

function geom(){
  return D.showSig
    ? {man: {y: 14, h: 22}, alg: {y: 40, h: 22},
       mhit: {y: 68, h: 12}, ahit: {y: 82, h: 12}, aud: {y: 96, h: 12}, land: {y: 110, h: 12},
       hits: {y: 128, h: 20}, mot: {y: 152, h: 24}, axis: 184}
    : {man: {y: 26, h: 32}, alg: {y: 64, h: 32},
       mhit: {y: 104, h: 14}, ahit: {y: 120, h: 14}, aud: {y: 136, h: 14}, land: {y: 152, h: 14},
       axis: 184};
}

function fitCanvas(){
  const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  cv.width = Math.max(1, Math.round(r.width * dpr));
  cv.height = Math.max(1, Math.round(r.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  W = r.width; H = r.height;
  draw();
}

function laneBar(a, b, lane, fill, stroke){
  const x1 = xOf(a), x2 = xOf(b);
  if (x2 < PADL || x1 > W - PADR) return;
  const xa = Math.max(x1, PADL), xb = Math.min(x2, W - PADR);
  ctx.fillStyle = fill;
  ctx.fillRect(xa, lane.y, Math.max(1, xb - xa), lane.h);
  if (stroke){
    ctx.strokeStyle = stroke; ctx.lineWidth = 1;
    ctx.strokeRect(xa + .5, lane.y + .5, Math.max(1, xb - xa - 1), lane.h - 1);
  }
}

function drawHitLane(lane, list, label, color, capColor, negList){
  ctx.fillStyle = '#8b97a6'; ctx.font = '10.5px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
  ctx.fillText(label, 4, lane.y + lane.h / 2);
  ctx.fillStyle = 'rgba(255,255,255,.04)';
  ctx.fillRect(PADL, lane.y, Math.max(0, W - PADL - PADR), lane.h);
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  // 负样本（不是近场击球）：紫色 ×，避开人标红/机标黄
  if (negList && negList.length){
    ctx.strokeStyle = 'rgba(190,140,255,.95)'; ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (const h of negList){
      const t = hitTime(h);
      if (typeof t !== 'number' || !isFinite(t) || t < t0 || t > t1) continue;
      const x = Math.round(xOf(t)) + .5, r = Math.min(4, lane.h * 0.42);
      ctx.moveTo(x - r, lane.y + lane.h / 2 - r); ctx.lineTo(x + r, lane.y + lane.h / 2 + r);
      ctx.moveTo(x + r, lane.y + lane.h / 2 - r); ctx.lineTo(x - r, lane.y + lane.h / 2 + r);
    }
    ctx.stroke();
  }
  if (!list || !list.length) return;
  ctx.strokeStyle = color; ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (const h of list){
    const t = hitTime(h);
    if (typeof t !== 'number' || !isFinite(t) || t < t0 || t > t1) continue;
    const x = Math.round(xOf(t)) + .5;
    ctx.moveTo(x, lane.y + 1);
    ctx.lineTo(x, lane.y + lane.h - 1);
  }
  ctx.stroke();
  // 叠一层亮头，缩得很小时也看得见
  ctx.strokeStyle = capColor; ctx.lineWidth = 2.6;
  ctx.beginPath();
  for (const h of list){
    const t = hitTime(h);
    if (typeof t !== 'number' || !isFinite(t) || t < t0 || t > t1) continue;
    const x = Math.round(xOf(t)) + .5;
    ctx.moveTo(x, lane.y + lane.h * 0.35);
    ctx.lineTo(x, lane.y + lane.h * 0.65);
  }
  ctx.stroke();
}

/* 球落轨道：倒三角（球往下落），橙色，和人标击球的红、机标击球的黄都分得开 */
function drawLandLane(lane, list){
  ctx.fillStyle = '#8b97a6'; ctx.font = '10.5px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
  ctx.fillText('人标球落', 4, lane.y + lane.h / 2);
  ctx.fillStyle = 'rgba(255,255,255,.04)';
  ctx.fillRect(PADL, lane.y, Math.max(0, W - PADL - PADR), lane.h);
  if (!list || !list.length) return;
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  const r = Math.min(4.5, lane.h * 0.42);
  ctx.fillStyle = 'rgba(255,159,67,.95)';
  for (const t of list){
    if (typeof t !== 'number' || !isFinite(t) || t < t0 || t > t1) continue;
    const x = Math.round(xOf(t)) + .5, y = lane.y + lane.h * 0.16;
    ctx.beginPath();
    ctx.moveTo(x - r, y); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r * 1.7);
    ctx.closePath(); ctx.fill();
  }
}

function draw(){
  if (!W) return;
  const G = geom();
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#10141a'; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = '#0c1015'; ctx.fillRect(0, 0, PADL, H);

  // 刻度
  const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300];
  const step = steps.find(s => s / D.span * (W - PADL - PADR) >= 55) || 600;
  ctx.font = '10.5px "Segoe UI",sans-serif'; ctx.textBaseline = 'top';
  for (let t = Math.ceil(D.view0 / step) * step; t <= D.view0 + D.span; t += step){
    const x = xOf(t);
    if (x < PADL) continue;
    ctx.strokeStyle = '#232b35';
    ctx.beginPath(); ctx.moveTo(Math.round(x) + .5, 8); ctx.lineTo(Math.round(x) + .5, G.axis); ctx.stroke();
    ctx.fillStyle = '#7d8896';
    const s = Math.round(t);
    const label = pad(Math.floor(s / 60) % 60) + ':' + pad(s % 60);
    const tw = ctx.measureText(label).width;
    let lx = x + 3;
    if (lx + tw > W - 2) lx = W - tw - 2;
    ctx.fillText(label, lx, G.axis + 3);
  }

  // 检测进度区（只在检测进行中显示）：扫过的区间都打斜纹。
  // 检测先扫 [起点,片尾] 再回片头补扫，第二遍开始时不能把第一遍的斜纹抹掉。
  if (D.det && D.det.running){
    const pr = D.det.processed;
    const ranges = (D.det.pass_i || 0) >= 1
      ? [[D.det.start, D.det.end], [0, pr]]
      : [[D.det.start, pr]];
    ctx.strokeStyle = 'rgba(245,197,24,.14)'; ctx.lineWidth = 6;
    for (const [a0, b0] of ranges){
      const a = Math.max(a0, D.view0), b = Math.min(b0, D.view0 + D.span);
      if (!(b > a)) continue;
      const xa = xOf(a), xb = xOf(b);
      ctx.save();
      ctx.beginPath(); ctx.rect(xa, 8, xb - xa, G.axis - 8); ctx.clip();
      for (let x = xa - 40; x < xb + 40; x += 12){
        ctx.beginPath(); ctx.moveTo(x, G.axis); ctx.lineTo(x + 60, 8); ctx.stroke();
      }
      ctx.restore();
    }
    // 当前扫描位置
    if (pr >= D.view0 - 0.5 && pr <= D.view0 + D.span + 0.5){
      const xe = xOf(pr);
      ctx.strokeStyle = '#f5c518'; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(xe, 8); ctx.lineTo(xe, G.axis); ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // 人工
  ctx.font = '11.5px "Segoe UI",sans-serif'; ctx.fillStyle = '#8b97a6'; ctx.textBaseline = 'middle';
  ctx.fillText('人标回合', 4, G.man.y + G.man.h / 2);
  D.manual.forEach(([a, b]) => {
    const [fill, stroke] = rallyColor('manual', b - a);
    laneBar(a, b, G.man, fill, stroke);
  });
  if (D.pending !== null){
    const x = xOf(D.pending);
    if (x >= PADL && x <= W - PADR){
      ctx.strokeStyle = '#ff6b6b'; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(x, G.man.y - 4); ctx.lineTo(x, G.man.y + G.man.h + 4); ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // 自动
  ctx.fillStyle = '#8b97a6';
  ctx.fillText('机标回合', 4, G.alg.y + G.alg.h / 2);
  // 检测中还没成为正式片段的进行中回合：浅黄底 + 虚线边（浅色在黑底上更醒目）
  const live = (D.det && D.det.running) ? D.det.live : null;
  if (live){
    const covered = D.auto.some(g => Math.min(g.end, live.end) - Math.max(g.start, live.start) > 0.15);
    if (!covered && live.end > live.start){
      const xa = Math.max(xOf(live.start), PADL), xb = Math.min(xOf(live.end), W - PADR);
      if (xb > xa){
        const [liveFill, liveStroke] = rallyColor('auto', SHORT_RALLY);
        ctx.fillStyle = liveFill;
        ctx.fillRect(xa, G.alg.y, Math.max(1, xb - xa), G.alg.h);
        ctx.strokeStyle = liveStroke; ctx.lineWidth = 1; ctx.setLineDash([4, 3]);
        ctx.strokeRect(xa + .5, G.alg.y + .5, Math.max(1, xb - xa - 1), G.alg.h - 1);
        ctx.setLineDash([]);
      }
    }
  }
  D.auto.forEach(g => {
    const dur = g.end - g.start;
    const [fill, stroke] = rallyColor('auto', dur);
    laneBar(g.start, g.end, G.alg, fill, stroke);
    const w = xOf(g.end) - xOf(g.start);
    if (w > 54){
      ctx.fillStyle = dur >= SHORT_RALLY ? '#2a1c00' : '#ffe9b0';
      ctx.font = '10.5px "Segoe UI",sans-serif';
      ctx.fillText(dur.toFixed(1) + 's', xOf(g.start) + 4, G.alg.y + G.alg.h / 2);
      ctx.fillStyle = '#8b97a6'; ctx.font = '11.5px "Segoe UI",sans-serif';
    }
  });

  // 击球点：人标 / 机标（红 / 黄，与图例统一）
  drawHitLane(G.mhit, D.mhits, '人标击球', 'rgba(255,92,92,.95)', '#ff7a7a', D.nhits);
  drawHitLane(G.ahit, D.ahits, '机标击球', 'rgba(255,205,70,.95)', '#ffd24a');
  // 人标可闻击球（青）：只标听得见响声的拍
  drawHitLane(G.aud, D.audhits, '可闻击球', 'rgba(80,220,220,.95)', '#5ce0e0');
  // 球落：人标球落（橙）。「朋友击球」不再上时间轴，只在右侧文字里给个数量
  drawLandLane(G.land, D.lands);

  // 信号轨道
  if (D.showSig && G.hits){
    ctx.fillStyle = '#8b97a6'; ctx.font = '11.5px "Segoe UI",sans-serif';
    ctx.fillText('击球声', 4, G.hits.y + G.hits.h / 2);
    const base = G.hits.y + G.hits.h;
    D.hits.forEach(([t, s]) => {
      if (t < D.view0 - 0.5 || t > D.view0 + D.span + 0.5) return;
      const x = xOf(t), h = Math.min(G.hits.h, s / 3 * G.hits.h);
      ctx.strokeStyle = 'rgba(232,197,71,.85)';
      ctx.beginPath(); ctx.moveTo(Math.round(x) + .5, base); ctx.lineTo(Math.round(x) + .5, base - h); ctx.stroke();
    });
    ctx.fillStyle = '#8b97a6'; ctx.fillText('运动量', 4, G.mot.y + G.mot.h / 2);
    if (D.motion.length){
      ctx.strokeStyle = 'rgba(155,89,182,.9)'; ctx.lineWidth = 1.4; ctx.beginPath();
      let st = false, prev = -1;
      D.motion.forEach(([t, v]) => {
        if (t < D.view0 - 0.2 || t > D.view0 + D.span + 0.2) { prev = -1; return; }
        if (prev >= 0 && t < prev){ st = false; }   // 检测绕回开头：断开折线
        const x = xOf(t), y = G.mot.y + G.mot.h - Math.min(1, v / 0.14) * G.mot.h;
        st ? ctx.lineTo(x, y) : (ctx.moveTo(x, y), st = true);
        prev = t;
      });
      ctx.stroke();
    }
  }

  // 悬停
  if (hoverX !== null && hoverX > PADL && hoverX < W - PADR){
    ctx.strokeStyle = 'rgba(255,255,255,.2)';
    ctx.beginPath(); ctx.moveTo(Math.round(hoverX) + .5, 6); ctx.lineTo(Math.round(hoverX) + .5, G.axis); ctx.stroke();
  }

  // 播放头
  const t = video.currentTime || 0;
  if (t >= D.view0 && t <= D.view0 + D.span){
    const x = xOf(t);
    // 播放头用冷白色（红色已留给「人标」），先垫一层暗边，压过浅色回合条也看得清
    ctx.strokeStyle = 'rgba(0,0,0,.55)'; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.moveTo(x, 4); ctx.lineTo(x, G.axis); ctx.stroke();
    ctx.strokeStyle = '#eaf2ff'; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(x, 4); ctx.lineTo(x, G.axis); ctx.stroke();
    ctx.fillStyle = '#eaf2ff';
    ctx.beginPath(); ctx.moveTo(x - 4, 2); ctx.lineTo(x + 4, 2); ctx.lineTo(x, 8); ctx.fill();
  }
}

cv.addEventListener('pointerdown', e => {
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left;
  if (x < PADL) return;
  if (e.button === 2) return;              // 右键留给「标记干扰」
  dragging = true; dragX = e.clientX; dragV0 = D.view0;
  cv.setPointerCapture(e.pointerId);
});
cv.addEventListener('pointermove', e => {
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left;
  hoverX = x;
  if (dragging){
    D.viewAuto = false;                       // 用户手动平移：不再自动跟随红线
    D.view0 = dragV0 - (e.clientX - dragX) / (W - PADL - PADR) * D.span;
    D.view0 = Math.max(0, Math.min(Math.max(0, D.duration - D.span), D.view0));
  }
  draw();
});
cv.addEventListener('pointerup', e => {
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  const moved = Math.abs(e.clientX - dragX);
  dragging = false;
  try { cv.releasePointerCapture(e.pointerId); } catch(_) {}
  if (e.button === 2){
    // 右键点「标记击球」行：记一个「不是近场击球」的干扰点（负样本）
    const G = geom();
    if (D.path && x > PADL && y >= G.mhit.y - 4 && y <= G.mhit.y + G.mhit.h + 4){
      const t = tOf(x);
      if (removeHitNear(t, (W - PADL - PADR) > 0 ? 5 / (W - PADL - PADR) * D.span : 0.2)){
        toast('已删除这个标记', 1100);
      } else if (addNeg(t)){
        toast('干扰 @ ' + fmt(t) + '，共 ' + D.nhits.length + ' 个', 1200);
      }
      return;
    }
    // 右键点「人标球落」行：删掉最近的那个球落
    if (D.path && x > PADL && y >= G.land.y - 4 && y <= G.land.y + G.land.h + 4){
      const t = tOf(x);
      if (removeLandNear(t, (W - PADL - PADR) > 0 ? 5 / (W - PADL - PADR) * D.span : 0.2))
        toast('已删除这个球落，剩 ' + D.lands.length + ' 个', 1100);
      return;
    }
    // 右键点「可闻击球」行：删掉最近的那个可闻击球
    if (D.path && x > PADL && y >= G.aud.y - 4 && y <= G.aud.y + G.aud.h + 4){
      const t = tOf(x);
      if (removeAudNear(t, (W - PADL - PADR) > 0 ? 5 / (W - PADL - PADR) * D.span : 0.2))
        toast('已删除这个可闻击球，剩 ' + D.audhits.length + ' 个', 1100);
      return;
    }
    return;
  }
  if (moved < 4 && x > PADL && D.path){
    // 点在「标记击球」行：左键加一拍 / 点已有标记删除；不影响播放位置
    const G = geom();
    if (y >= G.mhit.y - 4 && y <= G.mhit.y + G.mhit.h + 4){
      const t = tOf(x);
      if (removeHitNear(t, (W - PADL - PADR) > 0 ? 5 / (W - PADL - PADR) * D.span : 0.2)){
        toast('已删除这个标记', 1100);
      } else if (addHit(t)){
        toast('击球 @ ' + fmt(t) + '，共 ' + D.mhits.length + ' 拍', 1100);
      }
      return;
    }
    // 点在「人标球落」行：左键记一次球落 / 点已有球落删除
    if (y >= G.land.y - 4 && y <= G.land.y + G.land.h + 4){
      const t = tOf(x);
      if (removeLandNear(t, (W - PADL - PADR) > 0 ? 5 / (W - PADL - PADR) * D.span : 0.2)){
        toast('已删除这个球落，剩 ' + D.lands.length + ' 个', 1100);
      } else if (addLand(t)){
        toast('球落 @ ' + fmt(t) + '，共 ' + D.lands.length + ' 个', 1100);
      }
      return;
    }
    // 点在「可闻击球」行：左键记一拍可闻 / 点已有标记删除
    if (y >= G.aud.y - 4 && y <= G.aud.y + G.aud.h + 4){
      const t = tOf(x);
      if (removeAudNear(t, (W - PADL - PADR) > 0 ? 5 / (W - PADL - PADR) * D.span : 0.2)){
        toast('已删除这个可闻击球，剩 ' + D.audhits.length + ' 个', 1100);
      } else if (addAud(t)){
        toast('可闻击球 @ ' + fmt(t) + '，共 ' + D.audhits.length + ' 拍', 1100);
      }
      return;
    }
    D.playTo = null;
    D.nav = 'timeline';
    if (D.det && D.det.running && D.follow){
      D.follow = false;
      toast('已暂停画面跟随（检测仍在继续）', 2000);
    }
    video.currentTime = Math.max(0, Math.min(D.duration, tOf(x)));
  }
});
cv.addEventListener('pointerleave', () => { hoverX = null; draw(); });
cv.addEventListener('wheel', e => {
  e.preventDefault();
  if (!D.path) return;
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left;
  const anchor = tOf(x);
  D.viewAuto = false;                         // 用户手动缩放：不再自动跟随红线
  D.span = Math.max(5, Math.min(D.duration, D.span * (e.deltaY > 0 ? 1.35 : 0.74)));
  D.view0 = anchor - (x - PADL) / (W - PADL - PADR) * D.span;
  D.view0 = Math.max(0, Math.min(Math.max(0, D.duration - D.span), D.view0));
  draw();
}, {passive: false});

$('showSig').onchange = async e => {
  D.showSig = e.target.checked;
  draw();
  if (D.showSig && !D.hits.length && !D.motion.length){
    await loadSignalTrack();               // 服务端存着一份（刷新页面也还在）
    if (!D.hits.length && !D.motion.length)
      toast('还没有信号数据：跑一次「机标」检测就会采集（击球声 + 运动量）', 3200);
  }
};

/* ---------- 播放时跳过回合间 / 后台检测 ---------- */
function inAnyRally(t, rs){
  return rs.some(g => t >= g.start - 0.05 && t <= g.end + 0.02);
}
function maybeSkipIdle(force){
  if (!D.path || !D.skipIdle) return;
  if (!force && video.paused) return;
  if (D.playTo != null) return;                  // 点列表「播完这一回合」时不打扰
  if (Date.now() - D.lastSeekAt < 700) return;   // 刚手动拖过，先顺着用户
  const rs = effectiveRallies();
  if (!rs.length) return;
  const t = video.currentTime || 0;
  if (inAnyRally(t, rs)) return;
  const next = rs.find(g => g.start > t + 0.02);
  if (!next) return;                             // 后面没有回合了，正常播完
  if (next.start - t < 0.2) return;
  D.lastSeekAt = Date.now();
  D.autoSeekTo = Math.max(0, next.start - 0.02);   // 跳过回合间是程序行为，不算用户改位置
  video.currentTime = D.autoSeekTo;
  if (t < D.view0 || t > D.view0 + D.span)
    D.view0 = Math.max(0, Math.min(Math.max(0, D.duration - D.span), next.start - D.span * 0.1));
  syncTimeBar(); draw();
}
function maybeStartBgDetect(){
  if (!D.path) return;
  if (D.det && D.det.running) return;
  if (D.bgStarting) return;
  if (D.detectedUntil >= D.duration - 1) return;   // 整片已经扫过
  const t = video.currentTime || 0;
  if (D.bgFrom != null && Math.abs(t - D.bgFrom) < 20) return;
  D.bgFrom = t;
  D.bgStarting = true;
  startDetect({bg: true}).finally(() => { D.bgStarting = false; });
}
video.addEventListener('play', () => { maybeSkipIdle(true); maybeStartBgDetect(); });
/* 播放条上的三个筛选复选框：
   回合 = 只播回合（跳过回合间），长回合 = 只播 ≥5s 的回合，人工 = 人工标注优先 */
function savePlayFilters(){
  try{
    localStorage.setItem('tl.playRally', D.skipIdle ? '1' : '0');
    localStorage.setItem('tl.playLong', D.skipShort ? '1' : '0');
    localStorage.setItem('tl.playManual', D.useManual ? '1' : '0');
  }catch(_) {}
}
$('playRally').onchange = e => {
  D.skipIdle = e.target.checked;
  // 长回合是回合的子集：取消「回合」时一并取消「长回合」
  if (!D.skipIdle && D.skipShort){ D.skipShort = false; $('playLong').checked = false; }
  savePlayFilters(); renderList(); draw();
  if (D.skipIdle) maybeSkipIdle(true);
};
$('playLong').onchange = e => {
  D.skipShort = e.target.checked;
  // 勾选「长回合」自动勾选「回合」
  if (D.skipShort && !D.skipIdle){ D.skipIdle = true; $('playRally').checked = true; }
  savePlayFilters(); renderList(); draw();
  if (D.skipIdle) maybeSkipIdle(true);
};
$('playManual').onchange = e => {
  D.useManual = e.target.checked;
  savePlayFilters(); renderList(); draw();
};
try{
  D.skipIdle   = localStorage.getItem('tl.playRally') !== '0';
  D.skipShort  = localStorage.getItem('tl.playLong') !== '0';
  D.useManual  = localStorage.getItem('tl.playManual') === '1';
}catch(_){ D.skipIdle = true; D.skipShort = true; D.useManual = false; }
$('playRally').checked = D.skipIdle;
$('playLong').checked = D.skipShort;
$('playManual').checked = D.useManual;
renderList();

/* ---------- 位置记忆 ---------- */
function saveSoon(force){
  const now = Date.now();
  if (!force && now - D.lastSave < 2500) return;
  D.lastSave = now;
  if (!D.path) return;
  // auto / detectedUntil 由服务端维护（检测作业与清空接口），前端只记播放位置，
  // 避免多个标签页互相覆盖检测结果
  fetch('/api/state', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({time: video.currentTime || 0, viewStart: D.view0, viewSpan: D.span})})
    .catch(() => {});
}
setInterval(() => saveSoon(), 3000);
video.addEventListener('seeked', () => { if (!(D.det && D.det.running)) saveSoon(true); });
window.addEventListener('beforeunload', () => {
  if (!D.path) return;
  try{
    navigator.sendBeacon('/api/state', new Blob([JSON.stringify({
      time: video.currentTime || 0, viewStart: D.view0, viewSpan: D.span
    })], {type: 'application/json'}));
  }catch(e){}
});

function escapeHtml(s){
  return String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}

/* ---------- 启动 ---------- */
window.addEventListener('resize', fitCanvas);
new ResizeObserver(fitCanvas).observe(cv);
fitCanvas();
(async () => {
  try{
    const s = await (await fetch('/api/state')).json();
    if (s.open && s.path){
      const info = await (await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({path: s.path})})).json();
      if (!info.cancelled) applyOpen(info); else if (info.error) toast(info.error);
    } else if (s.last){
      const info = await (await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({path: s.last})})).json();
      if (!info.cancelled) applyOpen(info);
    }
  }catch(e){}
})();
