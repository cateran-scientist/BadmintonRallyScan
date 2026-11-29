
'use strict';

const $ = id => document.getElementById(id);
const video = $('v'), cv = $('cv'), ctx = cv.getContext('2d');
const D = {
  path: null, name: '', duration: 0, token: null, proxyToken: null,
  manual: [], auto: [], pending: null, marking: false,
  view0: 0, span: 600, showSig: false,
  det: null,          // {start,end,processed,progress,running,paused,in_rally}
  detectedUntil: 0,   // 自动检测已处理到的位置（用于续测）
  follow: true,       // 检测时画面是否跟随进度
  playTo: null,       // 点列表播放时，到达该时间自动暂停
  playingKey: null,   // 正在播放的回合标识
  seen: {seg: 0, hit: 0, mot: 0},
  hits: [], motion: [],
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
function syncTimeBar(){
  $('vtime').innerHTML = fmt(video.currentTime) + ' <small>/ ' + fmt(D.duration) + '</small>';
}
const rallyKey = g => g.start.toFixed(2) + '|' + g.end.toFixed(2);

function rallyAt(t){
  return D.auto.find(g => t >= g.start - 0.06 && t <= g.end + 0.06);
}
function manualAt(t){
  return D.manual.find(([a, b]) => t >= a - 0.02 && t <= b + 0.02);
}
/* 左键命中判定：位置落在 [start-0.05, end-0.05] 视为"在这一回合里" */
function idxForStart(t){
  return D.manual.findIndex(([a, b]) => t >= a - 0.05 && t <= b - 0.05);
}
/* 右键命中判定：位置落在 [start+0.05, end+0.05] 视为"在这一回合里" */
function idxForEnd(t){
  return D.manual.findIndex(([a, b]) => t >= a + 0.05 && t <= b + 0.05);
}
function updateLive(){
  const t = video.currentTime || 0;
  const autoOn = !!(D.det && D.det.running && D.det.in_rally) || !!(D.path && rallyAt(t));
  const manOn = !!(D.path && manualAt(t));
  $('liveAuto').style.display = autoOn ? 'block' : 'none';
  $('liveMan').style.display = manOn ? 'block' : 'none';
}

$('playBtn').onclick = () => video.paused ? video.play() : video.pause();
video.onplay  = () => { $('playBtn').textContent = '暂停'; };
video.onpause = () => { $('playBtn').textContent = '播放'; saveSoon(); };

video.ontimeupdate = () => {
  syncTimeBar();
  checkPlayTo();
  // 检测过程中时间轴跟着检测进度滚动（绕回开头时也跟着回零）
  if (D.det && D.det.running){
    if (D.det.processed < D.view0 - 0.5)
      D.view0 = Math.max(0, Math.min(D.duration - D.span, D.det.processed - D.span * 0.15));
    else if (D.det.processed > D.view0 + D.span)
      D.view0 = Math.max(0, Math.min(D.duration - D.span, D.det.processed - D.span * 0.8));
  }
  updateLive(); markPlayingRow(); draw();
};
video.onloadedmetadata = () => {
  D.duration = Math.round(video.duration * 100) / 100;
  if (!D.span || D.span > D.duration) D.span = D.duration;
  if (D.span >= D.duration) D.view0 = 0;
  syncTimeBar(); fitCanvas();
};
video.addEventListener('seeked', () => { seeking = false; pumpSeek(); });
$('speed').onchange = e => video.playbackRate = +e.target.value;
$('vol').oninput = e => video.volume = +e.target.value;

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
  try { video.currentTime = t; } catch(_) { seeking = false; }
  clearTimeout(seekTimer);
  seekTimer = setTimeout(() => { seeking = false; pumpSeek(); }, 900);  // 兜底
}

// 视频区点击：人工标记模式 左键=发球/右键=死球；普通模式左键播放暂停
$('stage').addEventListener('mousedown', e => {
  if (e.target.closest('#videobar') || e.target.closest('button')) return;
  if (D.marking){
    e.preventDefault();
    if (e.button === 0) markStart();
    else if (e.button === 2) markEnd();
  } else if (e.button === 0){
    e.preventDefault();
    D.playTo = null; D.playingKey = null;
    video.paused ? video.play() : video.pause();
  }
});
$('stage').addEventListener('contextmenu', e => e.preventDefault());

document.addEventListener('keydown', e => {
  const tag = (e.target.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'select' || tag === 'textarea') return;
  if (!D.path) return;
  if (e.code === 'Space'){ e.preventDefault(); D.playTo = null; video.paused ? video.play() : video.pause(); }
  if (e.key === 'ArrowLeft'){ e.preventDefault(); D.playTo = null; video.currentTime = Math.max(0, video.currentTime - (e.shiftKey ? 5 : 1)); }
  if (e.key === 'ArrowRight'){ e.preventDefault(); D.playTo = null; video.currentTime = Math.min(D.duration, video.currentTime + (e.shiftKey ? 5 : 1)); }
  if (e.key === 'Escape'){ menu.style.display = 'none'; }
});

/* 播放到回合结束自动暂停（timeupdate + rAF 双重检查，误差更小） */
function checkPlayTo(){
  if (D.playTo == null) return;
  if (video.currentTime >= D.playTo - 0.02){
    D.playTo = null;
    D.playingKey = null;
    video.pause();
    markPlayingRow();
    toast('本回合播放结束');
  }
}
(function loop(){
  if (D.playTo != null) checkPlayTo();
  requestAnimationFrame(loop);
})();

/* ---------- 人工标记 ---------- */
$('markBtn').onclick = () => {
  if (!D.path) return toast('先打开视频');
  D.marking = !D.marking;
  $('markBtn').textContent = D.marking ? '结束人工标记' : '开始人工标记';
  $('markBtn').classList.toggle('on', D.marking);
  $('markTip').style.display = D.marking ? 'block' : 'none';
  if (!D.marking && D.pending !== null){ D.pending = null; draw(); renderManualInfo(); }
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
function saveManual(){
  if (!D.path) return;
  fetch('/api/manual', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({manual: D.manual})}).catch(() => {});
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
  D.token = j.token; D.proxyToken = j.proxyToken || null;
  D.resumeTime = j.state.time || 0;
  D.manual = (j.state.manual || []).map(x => [x[0], x[1]]);
  D.auto = j.state.auto || [];
  D.detectedUntil = j.state.detectedUntil || 0;
  D.playTo = null; D.playingKey = null; D.follow = true;
  D.pending = null; D.marking = false;
  D.hits = []; D.motion = []; D.det = null;
  D.seen = {seg: 0, hit: 0, mot: 0};
  $('markBtn').textContent = '开始人工标记'; $('markBtn').classList.remove('on');
  $('markTip').style.display = 'none';
  $('empty').style.display = 'none';
  $('vname').innerHTML = '<b>' + escapeHtml(j.name) + '</b> · ' + fmt(j.video.duration) +
    ' · ' + (j.video.width || '?') + '×' + (j.video.height || '?') + ' · ' + (j.video.vcodec || '');
  renderManualInfo(); renderList(); renderDetMemo(); showProgress(false);

  const src = j.playable ? ('/video?token=' + D.token) : (D.proxyToken ? ('/video?token=' + D.proxyToken) : null);
  if (src){
    video.src = src;
    D.span = (j.state.viewSpan > 0 ? j.state.viewSpan : j.video.duration);
    if (D.span >= j.video.duration) D.view0 = 0; else D.view0 = j.state.viewStart || 0;
    video.addEventListener('loadedmetadata', () => {
      video.currentTime = Math.min(j.state.time || 0, Math.max(0, j.video.duration - 0.1));
      fitCanvas();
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
        video.currentTime = Math.min(D.resumeTime || 0, Math.max(0, D.duration - 0.1));
        fitCanvas();
      }, {once: true});
      toast('已生成可播放副本');
    } else {
      toast('副本生成失败：' + (p.error || '未知错误'), 5000);
    }
  }, 800);
}

/* ---------- 自动检测 ---------- */
async function startDetect(){
  if (!D.path) return toast('先打开视频');
  if (D.det && D.det.running) return toast('检测已在进行中');
  const from = +(video.currentTime || 0).toFixed(2);
  try{
    const r = await fetch('/api/detect/start', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({from})});
    const j = await r.json();
    if (!r.ok) return toast(j.error || '启动失败');
    D.det = {start: j.start, end: j.end, processed: j.start, progress: 0,
             running: true, paused: false, in_rally: false, live: null,
             wrap: j.start > 2.0, pass_i: 0};
    D.seen = {seg: 0, hit: 0, mot: 0};
    D.hits = []; D.motion = [];
    D.playTo = null; D.playingKey = null;
    D.follow = true;
    video.pause();                       // 检测时由进度驱动画面
    followSeek(j.start);
    showProgress(true); updateProgress();
    draw();
    toast('从 ' + fmt(j.start) + ' 开始检测');
    pollDetect();
  }catch(e){ toast('启动失败：' + e.message); }
}
$('detectBtn').onclick = () => startDetect();

let pollTimer = null;
function pollDetect(){
  clearTimeout(pollTimer);
  const q = '?after_seg=' + D.seen.seg + '&after_hit=' + D.seen.hit + '&after_mot=' + D.seen.mot;
  pollTimer = setTimeout(async () => {
    try{
      const s = await (await fetch('/api/detect/status' + q)).json();
      if (!s.exists){ showProgress(false); return; }
      D.det = {start: s.start, end: s.end, processed: s.processed, progress: s.progress,
               running: s.running, paused: s.paused, in_rally: !!s.in_rally,
               live: s.live || null, wrap: !!s.wrap, pass_i: s.pass_i || 0};
      applyAuto(s.auto || []);
      if (s.hits.length) D.hits.push(...s.hits);
      if (s.motion.length) D.motion.push(...s.motion);
      D.seen.hit += s.hits.length; D.seen.mot += s.motion.length;
      D.detectedUntil = Math.max(D.detectedUntil, s.processed);

      // 画面跟随检测进度（到片尾后自动回到开头继续）
      if (s.running && !s.paused && D.follow){
        followSeek(Math.min(D.duration - 0.03, s.processed));
        if (s.processed < D.view0 - 0.5)
          D.view0 = Math.max(0, Math.min(D.duration - D.span, s.processed - D.span * 0.15));
        else if (s.processed > D.view0 + D.span * 0.92)
          D.view0 = Math.max(0, Math.min(D.duration - D.span, s.processed - D.span * 0.72));
      }

      updateProgress(); renderList(); renderDetMemo(); updateLive(); draw();
      if (s.running){
        $('scan').style.display = 'block';
        $('scanBadge').style.display = 'block';
        $('scanBadge').textContent = (s.paused ? '已暂停 ' : '自动检测中 ') +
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
function rallyScore(g){ return (g.duration != null ? g.duration : g.end - g.start) * (g.intensity || 1); }

function renderList(){
  const box = $('rallies');
  const list = D.auto.slice().sort((a, b) => rallyScore(b) - rallyScore(a));
  $('listCount').textContent = list.length ? '(' + list.length + ')' : '';
  if (!list.length){
    box.innerHTML = '<div id="listEmpty">还没有自动检测结果。<br>点「自动检测」开始。</div>';
    return;
  }
  box.innerHTML = '';
  list.forEach((g, i) => {
    const dur = g.duration != null ? g.duration : g.end - g.start;
    const heat = g.intensity != null ? g.intensity : 1;
    const el = document.createElement('div');
    el.className = 'item' + (g._new ? ' new' : '') +
      (D.playingKey && D.playingKey === rallyKey(g) ? ' playing' : '');
    g._new = false;
    el.innerHTML = '<div class="rk">' + (i + 1) + '</div><div class="main">' +
      '<div class="tr">' + fmt(g.start) + ' – ' + fmt(g.end) + '</div>' +
      '<div class="meta"><span class="dur">' + dur.toFixed(1) + 's</span>' +
      '<span class="heat">激烈 ' + heat.toFixed(2) + '</span>' +
      (g.hits ? '<span>' + g.hits + ' 拍</span>' : '') + '</div></div>' +
      '<div class="share">分享</div>';
    el.onclick = () => playRally(g);
    el.oncontextmenu = ev => { ev.preventDefault(); openMenu(ev.clientX, ev.clientY, g); };
    el.querySelector('.share').onclick = ev => { ev.stopPropagation(); shareRally(g); };
    box.appendChild(el);
  });
}

function playRally(g){
  if (!D.path) return;
  if (D.det && D.det.running) D.follow = false;   // 用户接管画面，不再跟随检测
  const a = Math.max(0, g.start - 0.25);
  const b = Math.min(D.duration, g.end + 0.12);
  D.playTo = b;
  D.playingKey = rallyKey(g);
  seeking = false; seekTarget = null; clearTimeout(seekTimer);
  if (Math.abs(video.currentTime - a) > 0.06) video.currentTime = a;
  video.play().catch(() => {});
  if (D.view0 + D.span < g.start || D.view0 > g.end)
    D.view0 = Math.max(0, Math.min(Math.max(0, D.duration - D.span), g.start - D.span * 0.3));
  markPlayingRow(); draw();
}

function markPlayingRow(){
  const rows = document.querySelectorAll('.item');
  if (!rows.length) return;
  const list = D.auto.slice().sort((a, b) => rallyScore(b) - rallyScore(a));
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
const PADL = 58, PADR = 10;
const xOf = t => PADL + (t - D.view0) / D.span * (W - PADL - PADR);
const tOf = x => D.view0 + (x - PADL) / Math.max(1, W - PADL - PADR) * D.span;

function geom(){
  return D.showSig
    ? {man: {y: 20, h: 28}, alg: {y: 56, h: 28}, hits: {y: 92, h: 30},
       mot: {y: 130, h: 38}, axis: 178}
    : {man: {y: 22, h: 32}, alg: {y: 62, h: 32}, axis: 110};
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

  // 检测进度区（只在检测进行中显示）
  if (D.det && D.det.running){
    const a = Math.max(D.det.start, D.view0), b = Math.min(D.det.processed, D.view0 + D.span);
    if (b > a){
      const xa = xOf(a), xb = xOf(b);
      ctx.save();
      ctx.beginPath(); ctx.rect(xa, 8, xb - xa, G.axis - 8); ctx.clip();
      ctx.strokeStyle = 'rgba(240,160,32,.13)'; ctx.lineWidth = 6;
      for (let x = xa - 40; x < xb + 40; x += 12){
        ctx.beginPath(); ctx.moveTo(x, G.axis); ctx.lineTo(x + 60, 8); ctx.stroke();
      }
      ctx.restore();
      if (D.det.running){
        ctx.strokeStyle = '#f0a020'; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(xb, 8); ctx.lineTo(xb, G.axis); ctx.stroke();
        ctx.setLineDash([]);
      }
    }
  }

  // 人工
  ctx.font = '11.5px "Segoe UI",sans-serif'; ctx.fillStyle = '#8b97a6'; ctx.textBaseline = 'middle';
  ctx.fillText('人工标记', 4, G.man.y + G.man.h / 2);
  D.manual.forEach(([a, b]) => laneBar(a, b, G.man, 'rgba(74,158,255,.5)', '#4a9eff'));
  if (D.pending !== null){
    const x = xOf(D.pending);
    if (x >= PADL && x <= W - PADR){
      ctx.strokeStyle = '#f0a020'; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(x, G.man.y - 4); ctx.lineTo(x, G.man.y + G.man.h + 4); ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // 自动
  ctx.fillStyle = '#8b97a6';
  ctx.fillText('自动检测', 4, G.alg.y + G.alg.h / 2);
  // 检测中还没成为正式片段的进行中回合：浅绿底 + 虚线边
  const live = (D.det && D.det.running) ? D.det.live : null;
  if (live){
    const covered = D.auto.some(g => Math.min(g.end, live.end) - Math.max(g.start, live.start) > 0.15);
    if (!covered && live.end > live.start){
      const xa = Math.max(xOf(live.start), PADL), xb = Math.min(xOf(live.end), W - PADR);
      if (xb > xa){
        ctx.fillStyle = 'rgba(46,204,113,.22)';
        ctx.fillRect(xa, G.alg.y, Math.max(1, xb - xa), G.alg.h);
        ctx.strokeStyle = 'rgba(46,204,113,.75)'; ctx.lineWidth = 1; ctx.setLineDash([4, 3]);
        ctx.strokeRect(xa + .5, G.alg.y + .5, Math.max(1, xb - xa - 1), G.alg.h - 1);
        ctx.setLineDash([]);
      }
    }
  }
  D.auto.forEach(g => {
    laneBar(g.start, g.end, G.alg, 'rgba(46,204,113,.5)', '#2ecc71');
    const w = xOf(g.end) - xOf(g.start);
    if (w > 54){
      ctx.fillStyle = '#0d1a12'; ctx.font = '10.5px "Segoe UI",sans-serif';
      ctx.fillText((g.end - g.start).toFixed(1) + 's', xOf(g.start) + 4, G.alg.y + G.alg.h / 2);
      ctx.fillStyle = '#8b97a6'; ctx.font = '11.5px "Segoe UI",sans-serif';
    }
  });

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
    ctx.strokeStyle = '#ff4d4d'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x, 4); ctx.lineTo(x, G.axis); ctx.stroke();
    ctx.fillStyle = '#ff4d4d';
    ctx.beginPath(); ctx.moveTo(x - 4, 2); ctx.lineTo(x + 4, 2); ctx.lineTo(x, 8); ctx.fill();
  }
}

cv.addEventListener('pointerdown', e => {
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left;
  if (x < PADL) return;
  dragging = true; dragX = e.clientX; dragV0 = D.view0;
  cv.setPointerCapture(e.pointerId);
});
cv.addEventListener('pointermove', e => {
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left;
  hoverX = x;
  if (dragging){
    D.view0 = dragV0 - (e.clientX - dragX) / (W - PADL - PADR) * D.span;
    D.view0 = Math.max(0, Math.min(Math.max(0, D.duration - D.span), D.view0));
  }
  draw();
});
cv.addEventListener('pointerup', e => {
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left;
  const moved = Math.abs(e.clientX - dragX);
  dragging = false;
  try { cv.releasePointerCapture(e.pointerId); } catch(_) {}
  if (moved < 4 && x > PADL && D.path){
    D.playTo = null;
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
  D.span = Math.max(5, Math.min(D.duration, D.span * (e.deltaY > 0 ? 1.35 : 0.74)));
  D.view0 = anchor - (x - PADL) / (W - PADL - PADR) * D.span;
  D.view0 = Math.max(0, Math.min(Math.max(0, D.duration - D.span), D.view0));
  draw();
}, {passive: false});

$('showSig').onchange = e => { D.showSig = e.target.checked; draw(); };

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
