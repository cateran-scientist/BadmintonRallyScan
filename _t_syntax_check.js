
'use strict';

const $ = id => document.getElementById(id);
const video = $('v'), cv = $('cv');
let ctx = cv.getContext('2d');
/* 0.25× 保音高慢放音轨（声明放前面：音量初始化会用到 slowAudActive） */
const slowAud = $('slowAudio');
const SLOW_RATE = 0.25;
const SLOW_FACTOR = 1 / SLOW_RATE;      // 慢放文件长度 = 原片 × 4
let slowAudActive = false, slowAudUrl = '', slowAudTimer = null;
const D = {
  path: null, name: '', duration: 0, token: null, proxyToken: null,
  fps: 30, rate: 1,
  fpsMode: false,     // 速度档「1fps」：不是倍速，而是每秒推进一帧（见 setFpsMode）
  fpsPlay: false,     // 1fps 模式下是否正在推进（视频元素本身是暂停的）
  manual: [], auto: [], manEvents: [], showMan: false,
  view0: 0, span: 600,
  det: null,          // {start,end,processed,progress,running,paused,in_rally,other}
  detStopped: false,  // 用户点过「终止」→ 结束提示不要写成「检测完成」
  detectedUntil: 0,   // 自动检测已处理到的位置（用于续测）
  follow: false,      // 画面是否跟随机标进度（默认关：机标在后台跑，不该抢用户的画面）
  selfPause: false,   // 程序自己发的 pause（前台机标会主动暂停画面）
  playTo: null,       // 点列表播放时，到达该时间自动暂停
  playingKey: null,   // 正在播放的回合标识
  selected: new Set(),// 列表里勾选的回合（rallyKey）
  listFollowKey: null,// 列表联动的虚线框条目（避免同一回合重复滚动）
  listActiveKey: null,// 列表高亮（正在播放）的条目（变化时滚进视口）
  batch: null,        // 批量连续播放 {list, i}
  /* 当前列表：只由播放窗口播放键 / 列表播放键 / 点回合条目确定（见 README）。
     curKind：'whole' 整片 / 'time' 按回合播放且进度看播放条 / 'list' 列表播放且进度看条目竖线 */
  curList: null, curI: -1, curKind: 'time',
  seen: {seg: 0, hit: 0, mot: 0},
  hits: [], motion: [],      // 检测过程中回传的击球声/运动量曲线
  vscore: [], vevents: [],   // 「击球画」：机标扫描实时算出的挥拍速度曲线与画面峰
  ahitsS: [],                // 机标击球（声音）原始 [时间, 强度]；信心与合并轨都从这里算
  ahitsConf: [], veventsConf: [], comboEvents: [],   // 带信心的竖线：[时间, 0~1]
  vhits: [],                 // 「击球画」轨道的下半部人标点（与旧的「人标击球」分开）
  specImg: null, specCols: 0, specDur: 0, specRev: 0,   // 时间轴「声音频谱」轨道（整段频谱大图）
  mhits: [],                 // 人工标记的击球瞬间（秒，升序）
  nhits: [],                 // 人工标记的「不是近场击球」（邻场击球/杂音，负样本）
  practice: [],              // 人标练球区间 [[起, 止], ...]（练球开始 → 练球结束）
  lands: [],                 // 人工标记的球落地瞬间（秒，升序）
  autoLands: [],             // 机标球落（声音）瞬间（秒，升序）
  shoeC: [], shoeB: [], foot: [],   // 人标：球鞋·持续 / 球鞋·短促 / 脚步（点击轨道标注）
  autoShoeC: [], autoShoeB: [], autoFoot: [],   // 机标：同一批轨道上的算法结果（暗色）
  galgo: 'people',           // 人员调试算法：people=人形检测 / ground=场地地面活动
  gmov: [],                  // 场地活动分采样 [[时间, 0~1], ...]（服务端俯视光流）
  gdiff: [],                 // 俯视灰度差分 [[时间, 0~1], ...]（发球检测用）
  gpeople: [],               // 人形检测 [[时间, [[x1,y1,x2,y2,概率], ...]], ...]
  gpeopleRaw: [],            // 服务端第一步原始人形数据（第二步精修会覆盖 gpeople）
  pexp: null,                // 10s 姿态实验数据（pose_exp_results.json）
  vtracks: null,             // 姿态实验各变体的脚点追踪缓存 {key: {tracks, foot}}
  gonsets: [],               // 场地活动发球：[[时间, 分数, 活动强度], ...]
  gdeads: [],                // 死球画：[[时间, 安静度, 1], ...]（地面活动连续安静 ≥1 s）
  autoRaw: [],               // 服务端原始机标回合（门控前，用于每次重建）
  gscore: null,              // 最近一次场地活动分
  audhits: [],               // 人工标记的「能听见声音的击球」瞬间（秒，升序）
  ahits: [],                 // 自动检测到的击球瞬间（秒）
  fhits: [],                 // 朋友的 badminton.audio_hits 识别出的击球瞬间（参考）
  frallies: [],              // 「朋友机标回合」：朋友算法独立切出的回合区间 [{start,end,...}]
  friendMode: 'classic',     // 朋友算法模式：classic=经典声画 / two=两轮精修
  friendInfo: '',            // 「朋友机标回合」状态文字（计算中/回合数/失败原因）
  listAlgo: 'auto',          // 回合列表用哪套算法：auto=本程序机标 / friend-classic / friend-two
  useManual: true,           // 回合列表 / 跳过：人工标注优先于自动检测（缺省选中）
  skipIdle: false,           // 播放时跳过没有回合的部分
  skipShort: false,          // 列表与跳过都忽略 <5s 的回合
  viewAuto: true,            // 时间轴自动跟随播放头（用户手动平移/缩放后置 false）
  bgFrom: null,              // 上次启动后台检测的位置
  lastSeekAt: 0,             // 上一次用户主动定位的时间戳（用于抑制跳过）
  userSeekHold: false,       // 用户手动定位到回合间后先顺着用户播，进入回合再恢复「跳过回合间」
  autoSeekTo: null,          // 程序自己发起的定位目标（跟随检测/跳过回合间）→ 不算用户改位置
  detGen: 0,                 // 服务端检测作业的代号；变了说明作业被换过，增量计数要归零
  covered: 0,                // 机标覆盖率 0~1（服务端按「已完整扫过的区间」算）
  gaps: [],                  // 还没有机标数据的缺口区间 [[起, 止], ...]
  lastSave: 0, clipPaths: {}, sharing: false,
  userMuted: false,          // 用户是否静音（0.25× 时会临时静音视频、改用慢放音轨）
  preservePitch: true,       // 播放控件「保音高」勾选状态
  slowAudioReady: false, slowAudioBuilding: false,   // 0.25× 保音高慢放音频
  slowVariant: 'crisp'       // 慢放音色（rubberband 参数）：crisp/mixed/smooth/long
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
  // 超过 1 小时必须带上小时：否则 3 小时 1 分会被显示成 "01:53"（分钟对 60 取模），
  // 看着就像「只剩 2 分钟」。
  return (m >= 60 ? Math.floor(m / 60) + ':' : '') + pad(m % 60) + ':' + pad(s) + '.' + pad(c);
}
const fmtShort = t => fmt(t).replace(/\.\d+$/, '');
/* 播放条上的时间：固定 HH:MM:SS.cc（百分秒），播放时连续变化 */
function fmtHMSC(t){
  if (!isFinite(t) || t < 0) t = 0;
  const cs = Math.max(0, Math.round(t * 100));
  const h = Math.floor(cs / 360000), m = Math.floor(cs / 6000) % 60;
  const s = Math.floor(cs / 100) % 60, c = cs % 100;
  return pad(h) + ':' + pad(m) + ':' + pad(s) + '.' + pad(c);
}
const sleep = ms => new Promise(r => setTimeout(r, ms));

/* ---------- 视频 ---------- */
let dragTime = null;   // 拖动进度条时的预览时间，避免 timeupdate 把滑块拽回去
function syncTimeBar(){
  const t = dragTime != null ? dragTime : (video.currentTime || 0);
  const dur = D.duration || 0;
  $('vtime').textContent = fmtHMSC(t);
  $('vremain').textContent = '-' + fmtHMSC(Math.max(0, dur - t));
  const bar = $('seekbar');
  bar.value = dur > 0 ? Math.round(Math.max(0, Math.min(1, t / dur)) * 1000) : 0;
  bar.style.setProperty('--pct', (bar.value / 10).toFixed(1) + '%');
  updateListPlayMarker();      // 回合条目里的进度竖线跟着播放头走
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
/* 练球区间合并：开始→结束配对后，相邻/重叠的段并成一段，便于背景绘制与过滤 */
function practiceMerged(){
  const src = (D.practice || []).slice().sort((a, b) => a[0] - b[0]);
  const out = [];
  for (const [a, b] of src){
    const last = out[out.length - 1];
    if (last && a <= last[1] + 0.05) last[1] = Math.max(last[1], b);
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
  // 列表算法选择了朋友的两套之一：列表只显示朋友结果（不掺人标/本程序机标）
  if (D.listAlgo !== 'auto'){
    const out = (D.frallies || []).map(g => Object.assign({}, g, {src: 'friend'}));
    out.sort((x, y) => x.start - y.start);
    const keep = D.skipShort ? out.filter(g => g.end - g.start >= SHORT_RALLY) : out;
    D.hiddenShort = out.length - keep.length;
    return padRallies(keep);
  }
  const man = manualMerged().map(([a, b]) => ({
    start: a, end: b, duration: +(b - a).toFixed(2), src: 'manual'
  }));
  let out;
  if (!D.useManual){
    out = D.auto.map(g => Object.assign({}, g, {src: 'auto'}));
  } else {
    const clash = (a, b) => man.some(m => Math.min(m.end, b) - Math.max(m.start, a) > 0.12);
    // 勾选「人工」时，练球时间里的机标回合一律不采纳
    const practice = practiceMerged();
    const inPractice = (a, b) => practice.some(([p0, p1]) =>
      Math.min(p1, b) - Math.max(p0, a) > 0.12);
    out = man.concat(D.auto.filter(g => !clash(g.start, g.end) && !inPractice(g.start, g.end))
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
  // 融合击球轨已去掉，球拍图标直接用击球声的信心
  const w = 0.30;
  const hitTimes = (D.ahitsConf || []).map(e => e[0]);
  flashRacket($('manRacket'), manOn ? hitTimes : null, t, w, 'man');
  flashRacket($('autoRacket'), autoOn ? hitTimes : null, t, w, 'auto');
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
  // 1fps 模式下视频元素本身是暂停的，按钮要跟「是否在逐帧推进」走
  const paused = D.fpsMode ? !D.fpsPlay : video.paused;
  $('playIcon').style.display = paused ? 'block' : 'none';
  $('pauseIcon').style.display = paused ? 'none' : 'block';
  $('playBtn').title = (paused ? '播放' : '暂停') + ' (空格)';
  $('playBtn').setAttribute('aria-label', paused ? '播放' : '暂停');
}
/* 播放窗口的播放键开始播放时，按「回合 / 长回合」复选框确定当前列表：
   未勾「回合」= 整片一条；勾了 = 全部（长）条目，按时间排序（没有就是空列表）。 */
function beginOverlayPlayback(){
  if (!D.path) return;
  const p = video.currentTime || 0;
  D.batch = null;
  let kind = 'whole';
  let list = [{start: 0, end: D.duration || 0, duration: D.duration || 0, _whole: true}];
  if (D.skipIdle){
    kind = 'time';
    list = effectiveRallies().map(g => Object.assign({}, g));
  }
  // 尽量维持原当前视频与原进度
  const m = remapCurrentVideo(list, p);
  D.curKind = kind; D.curList = list; D.curI = m.i;
  D.playTo = null;
  if (Math.abs(m.t - p) > 0.03){
    D.autoSeekTo = m.t;              // 程序自己夹紧进度，不算用户改位置
    video.currentTime = m.t;
  }
  D.playingKey = curRallyKey();
  D.listActiveKey = null;          // 主动播放：把高亮条目滚回视口
  markPlayingRow(); saveCurState();
}
/* 空格 / 点击画面：只做播放、暂停，绝不改变当前列表（规则里唯一会改变列表的
   是「点击播放窗口下方 overlay 的播放键」这个动作本身）。 */
function togglePlay(){
  // 1fps：不用 video.play()（那会按倍速跑），开关逐帧定时器
  if (D.fpsMode){ fpsToggle(); return; }
  if (video.paused) video.play().catch(() => {});
  else video.pause();
}
/* overlay 播放键：开始播放时按「回合 / 长回合」复选框确定当前列表，
   再把原当前视频与原进度尽量映射过去；暂停时只暂停，不改变列表。 */
function overlayPlayToggle(){
  if (D.fpsMode){ fpsToggle(); return; }
  if (video.paused){
    beginOverlayPlayback();
    video.play().catch(() => {});
  }
  else video.pause();
}
$('playBtn').onclick = overlayPlayToggle;
$('prevBtn').onclick = () => switchVideo(-1);
$('nextBtn').onclick = () => switchVideo(1);
video.onplay  = () => syncPlayBtn();
video.onpause = () => { syncPlayBtn(); saveSoon(); };
syncPlayBtn();

/* 进度条：拖动时先预览，松开再真正 seek */
/* 媒体是不是真的能定位了（可播放副本还在转码时是 false，
   这时候点进度条必须给个说法，不能让 video.currentTime 悄悄被钳到片尾） */
const mediaReady = () => video.readyState >= 1 && isFinite(video.duration) && video.duration > 0;
$('seekbar').addEventListener('input', e => {
  if (!D.duration) return;
  dragTime = Math.max(0, Math.min(D.duration, +e.target.value / 1000 * D.duration));
  syncTimeBar();
});
$('seekbar').addEventListener('change', () => {
  if (dragTime == null) return;
  D.playTo = null; D.playingKey = null; D.batch = null;
  // 拖动进度条不改变当前列表（见 README），只按新位置更新条目里的竖线
  const t = dragTime;
  dragTime = null;
  if (!mediaReady()){
    toast('视频还没加载好（正在生成可播放副本？），暂时不能定位', 2400);
    syncTimeBar();
    return;
  }
  video.currentTime = t;
  D.userSeekHold = true;     // 用户手动定位：先停/播在用户选的位置，别被「跳过回合间」立刻抢走
  syncTimeBar();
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
  // 0.25× 慢放音轨激活时，视频本身被强制静音，界面要按「用户是否静音」显示
  const muted = slowAudActive ? !!D.userMuted : (video.muted || video.volume === 0);
  $('volIcon').style.display = muted ? 'none' : 'block';
  $('muteIcon').style.display = muted ? 'block' : 'none';
  $('volBtn').title = muted ? '取消静音' : '音量';
  // 静音时音量条显示 0；取消静音后恢复实际音量
  const volEl = $('vol');
  if (volEl){
    const shown = muted ? 0 : video.volume;
    if (Math.abs(+volEl.value - shown) > 0.005) volEl.value = shown;
  }
  // 弹出层里的静音按钮同步切换图标
  const mbV = $('muteBtnVolIcon'), mbM = $('muteBtnMuteIcon');
  if (mbV) mbV.style.display = muted ? 'none' : 'block';
  if (mbM) mbM.style.display = muted ? 'block' : 'none';
  $('muteBtn').title = muted ? '取消静音' : '静音';
}
/* 记住音量与静音状态（localStorage，跨视频、跨刷新生效） */
function saveVolState(){
  try{
    localStorage.setItem('tl.volume', String(video.volume));
    localStorage.setItem('tl.muted', D.userMuted ? '1' : '0');
  }catch(_){}
}
$('vol').oninput = e => {
  video.volume = +e.target.value;
  video.muted = video.volume === 0;
  D.userMuted = video.muted;
  if (slowAudActive){ slowAud.volume = video.volume; slowAud.muted = video.muted; }
  syncVolIcon();
  saveVolState();
};
$('muteBtn').onclick = () => {
  const m = !(slowAudActive ? !!D.userMuted : video.muted);
  D.userMuted = m;
  if (m){
    video.muted = true;
  } else {
    if (video.volume === 0) video.volume = 0.5;   // 从 0 取消静音时给一个可用音量
    video.muted = false;
  }
  if (slowAudActive) slowAud.muted = m;
  syncVolIcon();
  saveVolState();
};
video.addEventListener('volumechange', syncVolIcon);
syncVolIcon();

/* ---------- 全屏 ----------
   全屏的是整个画面区 #stage（不是 video 元素），这样播放条、进度条、
   回合/长回合/人工筛选这些控件都留在屏幕上，不会变成"只有画面、没法操作"。
   F 键 = 切换全屏，Esc 由浏览器自己退出。 */
function fsCur(){ return document.fullscreenElement || document.webkitFullscreenElement || null; }
function fsCall(fn, self){
  if (!fn) return null;
  try { const p = fn.call(self); return (p && typeof p.catch === 'function') ? p.catch(() => {}) : p; }
  catch(e){ return null; }
}
function syncFsBtn(){
  const on = !!fsCur();
  $('fsIcon').style.display = on ? 'none' : 'block';
  $('fsExitIcon').style.display = on ? 'block' : 'none';
  $('fsBtn').title = (on ? '退出全屏' : '全屏') + ' (F)';
  $('fsBtn').setAttribute('aria-label', on ? '退出全屏' : '全屏');
}
function toggleFullscreen(){
  if (fsCur()){ fsCall(document.exitFullscreen || document.webkitExitFullscreen, document); return; }
  if (!(document.fullscreenEnabled || document.webkitFullscreenEnabled)){
    toast('这个浏览器不支持全屏', 2000); return;
  }
  const st = $('stage');
  if (!st) return;
  const p = fsCall(st.requestFullscreen || st.webkitRequestFullscreen, st);
  if (!p) toast('全屏失败：浏览器拒绝了请求', 2000);
}
$('fsBtn').onclick = e => { e.stopPropagation(); toggleFullscreen(); };
document.addEventListener('fullscreenchange', () => { syncFsBtn(); if (slow.on) slowLayout(); });
document.addEventListener('webkitfullscreenchange', () => { syncFsBtn(); if (slow.on) slowLayout(); });
syncFsBtn();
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
const RATES = [0.25, 0.5, 0.75, 1, 1.5, 2, 4, 8];
function setRate(rate){
  fpsModeExit();                       // 选任何倍速都退出「1fps 逐帧」
  D.rate = rate;
  video.playbackRate = rate;
  try{ localStorage.setItem('tl.rate', String(rate)); }catch(_){}
  // 只有勾选「保音高」才做音高保持：≥0.5× 用浏览器自带（可用），
  // 0.25× 用服务端生成的 rubberband 慢放音轨（浏览器自带在 4× 拉伸下会吞样本）。
  const pp = !!D.preservePitch;
  try { video.preservesPitch = pp && rate >= 0.5; } catch(e){}
  try { video.webkitPreservesPitch = pp && rate >= 0.5; } catch(e){}
  $('speedLabel').textContent = String(rate) + '×';
  document.querySelectorAll('.vb-pop.speedpop button')
    .forEach(b => b.classList.toggle('on', Math.abs(+b.dataset.rate - rate) < 1e-3));
  // 慢于 1× 时浏览器会重复显示同一源帧，统一开交叉淡化补帧
  if (rate < 1) smoothEnable(); else smoothDisable();
  // 0.25×：勾选保音高时后台生成/使用慢放音轨；未勾选就用视频自带声音（连贯但降调）
  if (rate === SLOW_RATE && pp && slowAudioSupported()) ensureSlowAudio();
  else stopSlowAudio();
}

/* ---------- 1fps 逐帧播放 ----------
   浏览器把 playbackRate 钳在 [0.0625, 16]（Chrome）/ [0.25, 5]（Firefox），
   30 fps 视频的「1 帧/秒」= 0.033× 根本到不了（会被钳到约 2 帧/秒）。
   所以 1fps 不是一个倍速档：视频保持暂停，用 1 秒的定时器按帧号推进
   currentTime，每秒只显示一帧、没有声音。 */
const FPS_MODE_PERIOD = 1000;          // 每秒推进一帧
let fpsTimer = null;
function fpsModeTick(){
  const fps = Math.max(1, D.fps || 30);
  const dur = D.duration || video.duration || 0;
  const f = Math.round((video.currentTime || 0) * fps);
  const next = (f + 1) / fps;
  if (!(next < dur - 1e-3)){ fpsModeStopTimer(); return; }   // 到片尾就停
  video.currentTime = next;
}
function fpsModeStopTimer(){
  if (fpsTimer){ clearInterval(fpsTimer); fpsTimer = null; }
  D.fpsPlay = false;
  syncPlayBtn();
}
function fpsModeExit(){
  if (!D.fpsMode) return;
  fpsModeStopTimer();
  D.fpsMode = false;
}
function fpsModeStartTimer(){
  if (!D.fpsMode) return;
  if (fpsTimer) clearInterval(fpsTimer);
  D.fpsPlay = true;
  fpsTimer = setInterval(fpsModeTick, FPS_MODE_PERIOD);
  syncPlayBtn();
}
function fpsToggle(){
  if (fpsTimer) fpsModeStopTimer(); else fpsModeStartTimer();
}
function setFpsMode(on){
  if (!on){ if (D.fpsMode) setRate(D.rate || 1); return; }
  if (!D.path) return toast('先打开视频');
  fpsModeExit();
  stopSlowAudio();
  if (!video.paused) video.pause();      // 正常播放会一直往前跑，先停下
  smoothDisable();                       // 逐帧看不需要相邻帧交叉淡化
  D.fpsMode = true;
  try{ video.playbackRate = 1; }catch(_){}
  $('speedLabel').textContent = '1fps';
  document.querySelectorAll('.vb-pop.speedpop button')
    .forEach(b => b.classList.toggle('on', b.dataset.rate === '1fps'));
  fpsModeStartTimer();
  toast('1fps：每秒推进一帧（无声），空格暂停/继续', 2600);
}

/* ---------- 0.25× 保音高慢放 ----------
   浏览器自带的保持音高在 0.25× 会吞样本（断续），关掉又降调。
   这里让服务端用 ffmpeg atempo 在后台生成一份「慢放但音高不变」的音频
   （全片长度的 4 倍），前端静音视频、用 <audio> 按位置同步播放。
   生成期间照常播放（视频自带声音），生成好后无缝切过去，无需等待。 */
function slowAudioSupported(){ return !!slowAud; }

function syncSlowAudio(force){
  if (!slowAudActive) return;
  const target = Math.max(0, (video.currentTime || 0) * SLOW_FACTOR);
  if (force || Math.abs((slowAud.currentTime || 0) - target) > 0.35){
    try { slowAud.currentTime = target; } catch(e){}
  }
}

function applySlowAudio(){
  if (!slowAudUrl || D.rate !== SLOW_RATE) return;
  if (slowAud.getAttribute('src') !== slowAudUrl) slowAud.src = slowAudUrl;
  slowAud.playbackRate = 1;
  slowAud.volume = video.volume;
  slowAud.muted = !!D.userMuted;
  slowAudActive = true;                // 先置位，syncVolIcon 才会按「用户静音状态」显示
  video.muted = true;                  // 视频自身声音静音，避免双声
  syncSlowAudio(true);
  if (!video.paused){
    slowAud.play().catch(() => {
      // 自动播放被浏览器拦住：退回视频自带声音（保持有声），别让用户突然听不到
      slowAudActive = false;
      if (slowAudTimer){ clearInterval(slowAudTimer); slowAudTimer = null; }
      video.muted = !!D.userMuted;
      syncVolIcon();
    });
  }
  if (slowAudTimer) clearInterval(slowAudTimer);
  slowAudTimer = setInterval(() => { if (slowAudActive) syncSlowAudio(false); }, 700);
}

function stopSlowAudio(){
  if (!slowAudActive && !slowAudTimer) return;
  slowAudActive = false;
  if (slowAudTimer){ clearInterval(slowAudTimer); slowAudTimer = null; }
  try { slowAud.pause(); } catch(e){}
  video.muted = !!D.userMuted;         // 恢复视频自身声音
  syncVolIcon();
}

async function pollSlowAudio(variant){
  if (!D.token) return;
  variant = variant || D.slowVariant || 'crisp';
  if (variant !== D.slowVariant) return;      // 用户已切换音色，旧轮询作废
  try{
    const s = await (await fetch('/api/slowaudio/status?token=' +
      encodeURIComponent(D.token) + '&rate=' + SLOW_RATE +
      '&variant=' + encodeURIComponent(variant))).json();
    if (variant !== D.slowVariant) return;
    if (s.ready && s.url){
      slowAudUrl = s.url; D.slowAudioReady = true; D.slowAudioBuilding = false;
      if (D.rate === SLOW_RATE && D.preservePitch) applySlowAudio();
      return;
    }
    if (s.running){
      D.slowAudioBuilding = true;
      setTimeout(() => pollSlowAudio(variant), 1500);
      return;
    }
    if (s.error){ D.slowAudioBuilding = false; toast('慢放音频生成失败：' + s.error, 4000); }
  }catch(e){ setTimeout(() => pollSlowAudio(variant), 2000); }
}

async function ensureSlowAudio(){
  if (!D.token || !slowAudioSupported()) return;
  if (D.slowAudioReady && slowAudUrl){ applySlowAudio(); return; }
  const variant = D.slowVariant || 'crisp';
  try{
    await fetch('/api/slowaudio/build', {method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({token: D.token, rate: SLOW_RATE, variant})});
  }catch(e){}
  pollSlowAudio(variant);
}

video.addEventListener('play', () => { if (slowAudActive) slowAud.play().catch(() => {}); });
video.addEventListener('pause', () => { if (slowAudActive) slowAud.pause(); });
video.addEventListener('seeked', () => { if (slowAudActive) syncSlowAudio(true); });

function stepRate(dir){
  if (D.fpsMode){
    if (dir > 0){ setRate(0.25); toast('速度 0.25×', 900); }
    else toast('已经是最慢速度 1fps', 1000);
    return;
  }
  const cur = video.playbackRate || 1;
  if (dir < 0 && cur <= RATES[0] + 1e-3){ setFpsMode(true); return; }   // 最慢再往下 = 1fps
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
  b.onclick = () => {
    if (b.dataset.rate === '1fps') setFpsMode(true);
    else setRate(+b.dataset.rate);
    closeVbPops();
  };
});
/* 「保音高」开关：勾选=保持音高（0.25× 走慢放音轨）；取消=允许降调（视频原声） */
$('pitchChk').onchange = e => {
  D.preservePitch = e.target.checked;
  try{ localStorage.setItem('tl.preservePitch', D.preservePitch ? '1' : '0'); }catch(_){}
  setRate(D.rate);
};
/* 慢放音色切换：旧音轨先继续播，新音色生成好后再无缝换上 */
$('slowVariant').value = D.slowVariant;
$('slowVariant').onchange = e => {
  D.slowVariant = e.target.value;
  try{ localStorage.setItem('tl.slowVariant', D.slowVariant); }catch(_){}
  D.slowAudioReady = false; D.slowAudioBuilding = false; slowAudUrl = '';
  if (D.rate === SLOW_RATE && D.preservePitch) ensureSlowAudio();
};
/* 音量：↑↓ 每次 5%，到 0 视为静音，从 0 往上会取消静音 */
function applyVolume(v, quiet){
  v = Math.max(0, Math.min(1, Math.round(v * 100) / 100));
  if (v > 0) video.muted = false;
  video.volume = v;
  D.userMuted = video.muted || v === 0;
  if (slowAudActive){ slowAud.volume = v; slowAud.muted = D.userMuted; }
  $('vol').value = v;
  syncVolIcon();
  saveVolState();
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
  if (D.rate < 1 && !D.fpsMode) smoothEnable();
});
window.addEventListener('resize', () => { if (slow.on) slowLayout(); });

video.ontimeupdate = () => {
  syncTimeBar();
  checkPlayTo();
  ensurePlayheadVisible();
  updateLive(); markPlayingRow(); draw();
  if (D.skipIdle) maybeSkipIdle();
};

/* 播放时用 rAF 连续重画：timeupdate 只有约 4 Hz，播放头看着一跳一跳，
   对不准时间码。这里 30 fps 跟随 video.currentTime。 */
let _lastRaf = 0;
function tickPlayhead(){
  const now = performance.now();
  if (now - _lastRaf >= 33){
    _lastRaf = now;
    if (dragTime != null || !video.paused || D.fpsMode){
      syncTimeBar();
      draw();
    }
  }
  requestAnimationFrame(tickPlayhead);
}
requestAnimationFrame(tickPlayhead);
video.onloadedmetadata = () => {
  // 媒体时长只作参考：半截/损坏的副本可能给出离谱的时长（比如只有 2 分钟），
  // 这种情况下以服务端 ffprobe 的时长为准，进度条刻度才不会被带歪。
  const md = video.duration;
  if (isFinite(md) && md > 0 &&
      (!D.duration || Math.abs(md - D.duration) <= Math.max(2, D.duration * 0.02)))
    D.duration = Math.round(md * 100) / 100;
  if (!D.span || D.span > D.duration) D.span = D.duration;
  if (D.span >= D.duration) D.view0 = 0;
  syncTimeBar(); fitCanvas();
};
video.addEventListener('durationchange', syncTimeBar);

/* ---------- 播放窗口球场标定叠加层 ----------
   自动检测场内白色长线，每条线可拖动端点/线身，右键指定类别。
   远区/近区由「左边线 + 右边线 + 球网投影 + 近/远底线」求交后派生。 */
const roiCv = $('roiCv'), roiCtx = roiCv.getContext('2d');
const dbgCv = $('dbgCv'), dbgCtx = dbgCv.getContext('2d');
let peopleData = [], peopleBusy = false, peopleLastAt = 0;
const capCv = document.createElement('canvas');
const capCtx = capCv.getContext('2d');
/* ---------- 场地地面活动：服务端俯视光流，前端只读曲线与 group ---------- */
// 「场地活动」由服务端扫描算出（俯视光流的 group 聚类），前端只读 /api/ground。
const GR_W = 120, GR_H = 264;      // 俯视网格（与 rally_stream 的 GR_W/GR_H 一致，1 格约 5 cm）
const GR_ARROW_K = 6;              // 位移箭头放大倍数
let gGroups = [];                  // [[t, [[x0,y0,x1,y1,cx,cy,dx,dy,分,面积], ...]], ...]
let gTimer = null;                 // 兼容旧引用（现在不再需要定时采样）

// 帧差热区：只用于「地面活动（帧差）」叠加层的显示，分数仍以服务端为准
const gCv = document.createElement('canvas');
const gCtx = gCv.getContext('2d', {willReadFrequently: true});
const G_RW = 48, G_RH = 96;
let gPrevGray = null, gSampleXY = null, gSampleKey = '', gDiffT = -1;
let gHeatKey = -1, gHeatMask = null;   // 帧差热区的二值 mask（按视频帧缓存）

function gSampleGrid(Hg, cw, ch){
  const key = Hg[0][0].toFixed(5) + ',' + Hg[0][1].toFixed(5) + ',' + Hg[0][2].toFixed(5) +
              ',' + Hg[1][0].toFixed(5) + ',' + Hg[1][1].toFixed(5) + ',' + Hg[1][2].toFixed(5) +
              ',' + Hg[2][0].toFixed(5) + ',' + Hg[2][1].toFixed(5) + '|' + cw + 'x' + ch;
  if (gSampleXY && key === gSampleKey) return gSampleXY;
  if (gSampleXY){ gPrevGray = null; gDiffT = -1; gHeatKey = -1; gHeatMask = null; }
  const xy = new Float32Array(G_RW * G_RH * 2);
  for (let j = 0; j < G_RH; j++){
    const y = (j + 0.5) / G_RH * COURT_L;
    for (let i = 0; i < G_RW; i++){
      const p = applyH(Hg, (i + 0.5) / G_RW * COURT_W, y);
      const k = (j * G_RW + i) * 2;
      xy[k] = p[0] * cw;
      xy[k + 1] = p[1] * ch;
    }
  }
  gSampleXY = xy; gSampleKey = key;
  return xy;
}

function groundGrayFrom(src){
  const z = courtZones();
  if (!z) return null;
  const Hg = homographyFromCourt(z);
  if (!Hg) return null;
  const vw = src.videoWidth || 0, vh = src.videoHeight || 0;
  if (!vw || !vh) return null;
  const cw = 640, ch = Math.max(1, Math.round(cw * vh / vw));
  if (gCv.width !== cw || gCv.height !== ch){ gCv.width = cw; gCv.height = ch; }
  gCtx.drawImage(src, 0, 0, cw, ch);
  const img = gCtx.getImageData(0, 0, cw, ch).data;
  const xy = gSampleGrid(Hg, cw, ch);
  const gray = new Float32Array(G_RW * G_RH);
  for (let j = 0; j < G_RH; j++){
    for (let i = 0; i < G_RW; i++){
      const k2 = (j * G_RW + i) * 2;
      const px = xy[k2] | 0, py = xy[k2 + 1] | 0;
      if (px < 0 || py < 0 || px >= cw || py >= ch){ gray[j * G_RW + i] = -1; continue; }
      const k = (py * cw + px) * 4;
      gray[j * G_RW + i] = 0.299 * img[k] + 0.587 * img[k + 1] + 0.114 * img[k + 2];
    }
  }
  return gray;
}
const loupeCv = $('loupeCv'), loupeCtx = loupeCv.getContext('2d');
const COURT_TYPES = ['left', 'right', 'near', 'far', 'net', 'net_band', 'post_l', 'post_r'];
const COURT_TYPE_NAMES = {left: '左边线', right: '右边线', near: '近端底线', far: '远端底线',
  net: '球网投影', net_band: '网带', post_l: '左立柱', post_r: '右立柱'};
const COURT_COLORS = {left: 'rgba(255,70,70,.96)', right: 'rgba(255,70,70,.96)',
  near: 'rgba(255,70,70,.96)', far: 'rgba(255,70,70,.96)',
  net: 'rgba(255,70,70,.96)', net_band: 'rgba(255,70,70,.96)',
  post_l: 'rgba(255,70,70,.96)', post_r: 'rgba(255,70,70,.96)'};
const COURT_DEFAULT = {lines: [
  {p1: [0.108, 0.675], p2: [0.905, 0.765], type: 'net'},
  {p1: [0.108, 0.495], p2: [0.905, 0.585], type: 'net_band'},
  {p1: [0.108, 0.675], p2: [0.108, 0.495], type: 'post_l'},
  {p1: [0.905, 0.765], p2: [0.905, 0.585], type: 'post_r'},
  {p1: [0.550, 1.000], p2: [0.000, 0.600], type: 'left'},
  {p1: [1.000, 0.930], p2: [0.735, 0.470], type: 'right'},
  {p1: [0.550, 1.000], p2: [1.000, 0.930], type: 'near'},
  {p1: [0.000, 0.600], p2: [0.735, 0.470], type: 'far'}
]};
let courtData = normCourt(null);
let courtSel = -1;          // 当前选中的线下标
let courtSelEnd = null;     // 选中的端点 0/1；null 表示整条线
let courtEdit = false;
let courtDrag = null;
let courtSaveT = 0;

function normPt(v){
  if (!Array.isArray(v) || v.length !== 2) return null;
  const x = Number(v[0]), y = Number(v[1]);
  if (!isFinite(x) || !isFinite(y)) return null;
  return [Math.min(1, Math.max(0, x)), Math.min(1, Math.max(0, y))];
}
function clipSegNorm(p1, p2){
  let x1 = p1[0], y1 = p1[1], x2 = p2[0], y2 = p2[1];
  let t0 = 0, t1 = 1;
  const dx = x2 - x1, dy = y2 - y1;
  const p = [-dx, dx, -dy, dy], q = [x1, 1 - x1, y1, 1 - y1];
  for (let i = 0; i < 4; i++){
    if (Math.abs(p[i]) < 1e-12){
      if (q[i] < 0) return null;
    } else {
      const r = q[i] / p[i];
      if (p[i] < 0){ if (r > t1) return null; if (r > t0) t0 = r; }
      else { if (r < t0) return null; if (r < t1) t1 = r; }
    }
  }
  if (t1 - t0 < 1e-4) return null;
  return [[x1 + t0 * dx, y1 + t0 * dy], [x1 + t1 * dx, y1 + t1 * dy]];
}
function normCourt(c){
  let src = (c && Array.isArray(c.lines)) ? c.lines : null;
  if (!src && c && Array.isArray(c.net_l)){          // 旧版 6 点 → 线
    const old = {};
    for (const k of ['net_l', 'net_r', 'left_near', 'left_far', 'right_near', 'right_far'])
      old[k] = normPt(c[k]);
    src = [];
    for (const [type, a, b] of [['net', 'net_l', 'net_r'], ['left', 'left_near', 'left_far'],
                                ['right', 'right_near', 'right_far'],
                                ['near', 'left_near', 'right_near'], ['far', 'left_far', 'right_far']])
      if (old[a] && old[b]) src.push({p1: old[a], p2: old[b], type});
  }
  if (!src) src = COURT_DEFAULT.lines;
  const best = {};
  for (const ln of src.slice(0, 40)){
    if (!ln || typeof ln !== 'object') continue;
    const p1 = normPt(ln.p1), p2 = normPt(ln.p2);
    if (!p1 || !p2 || !COURT_TYPES.includes(ln.type)) continue;
    const cp = clipSegNorm(p1, p2);
    if (!cp) continue;
    const [q1, q2] = cp;
    const len = Math.hypot(q2[0] - q1[0], q2[1] - q1[1]);
    if (!best[ln.type] || len > best[ln.type].len) best[ln.type] = {p1: q1, p2: q2, len};
  }
  for (const ln of COURT_DEFAULT.lines){
    if (!best[ln.type]) best[ln.type] = {p1: [...ln.p1], p2: [...ln.p2], len: 0};
  }
  const lines = [];
  for (const t of ['net', 'net_band', 'post_l', 'post_r', 'left', 'right', 'near', 'far'])
    if (best[t]) lines.push({p1: best[t].p1, p2: best[t].p2, type: t});
  const npx = c && isFinite(Number(c.net_px)) && Number(c.net_px) > 0 ? Number(c.net_px) : null;
  return {lines, netPx: npx};
}
function setCourt(c){
  courtData = normCourt(c);
  D.vtracks = null;
  courtSel = -1; courtSelEnd = null;
  courtInfoText();
  roiLayout();
}
function lineLen(l){
  return Math.hypot(l.p2[0] - l.p1[0], l.p2[1] - l.p1[1]);
}
function lineByType(type){
  let best = null, bl = -1;
  for (const l of courtData.lines){
    if (l.type !== type) continue;
    const ln = lineLen(l);
    if (ln > bl){ bl = ln; best = l; }
  }
  return best;
}
function lineEq(l){
  const [x1, y1] = l.p1, [x2, y2] = l.p2;
  return [y2 - y1, x1 - x2, x2 * y1 - x1 * y2];
}
function courtIntersect(a, b){
  const [a1, b1, c1] = lineEq(a), [a2, b2, c2] = lineEq(b);
  const det = a1 * b2 - a2 * b1;
  if (Math.abs(det) < 1e-9) return null;
  return [(b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det];
}
function borderLine(y){ return {p1: [0, y], p2: [1, y]}; }
function courtZones(){
  const L = lineByType('left'), R = lineByType('right'), N = lineByType('net');
  if (!L || !R || !N) return null;
  const NL = courtIntersect(N, L), NR = courtIntersect(N, R);
  const NB = lineByType('near') || borderLine(1.0);
  const FB = lineByType('far') || borderLine(0.0);
  const nBL = courtIntersect(NB, L), nBR = courtIntersect(NB, R);
  const fBL = courtIntersect(FB, L), fBR = courtIntersect(FB, R);
  if (!NL || !NR || !nBL || !nBR || !fBL || !fBR) return null;
  return {court: [nBL, nBR, fBR, fBL], far: [NL, NR, fBR, fBL],
          near: [nBL, nBR, NR, NL], netL: NL, netR: NR};
}
const COURT_W = 6.10, COURT_L = 13.40;
const BASELINE_EXPAND = 1.0;  // 底线外扩 1m，允许球员暂时场外击球；边线不扩
function solveLinear(A, b){
  const n = b.length;
  for (let i = 0; i < n; i++){
    let p = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r;
    if (Math.abs(A[p][i]) < 1e-12) return null;
    [A[i], A[p]] = [A[p], A[i]]; [b[i], b[p]] = [b[p], b[i]];
    const d = A[i][i];
    for (let c = i; c < n; c++) A[i][c] /= d;
    b[i] /= d;
    for (let r = 0; r < n; r++){
      if (r === i) continue;
      const f = A[r][i];
      if (!f) continue;
      for (let c = i; c < n; c++) A[r][c] -= f * A[i][c];
      b[r] -= f * b[i];
    }
  }
  return b;
}
function homographyFromPairs(src, dst){
  const A = [], b = [];
  for (let i = 0; i < 4; i++){
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -x * u, -y * u]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -x * v, -y * v]); b.push(v);
  }
  const h = solveLinear(A, b);
  return h ? [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]] : null;
}
function homographyFromCourt(z){
  return homographyFromPairs([[0, 0], [COURT_W, 0], [COURT_W, COURT_L], [0, COURT_L]], z.court);
}
function netPlaneCorners(){
  const N = lineByType('net'), B = lineByType('net_band');
  const L = lineByType('post_l'), R = lineByType('post_r');
  if (!N || !B || !L || !R) return null;
  const bl = courtIntersect(N, L), br = courtIntersect(N, R);
  const tr = courtIntersect(B, R), tl = courtIntersect(B, L);
  if (!bl || !br || !tr || !tl) return null;
  return {bl, br, tr, tl};
}
function homographyFromNetPlane(){
  const np = netPlaneCorners();
  if (!np) return null;
  // 网面坐标系：x 沿网宽 0..6.1 m，z 沿高度 0..1.55 m
  return homographyFromPairs([[0, 0], [COURT_W, 0], [COURT_W, 1.55], [0, 1.55]],
                             [np.bl, np.br, np.tr, np.tl]);
}
function cameraFromPlanes(Hg, Hn){
  const col = (H, i) => [H[0][i], H[1][i], H[2][i]];
  const g1 = col(Hg, 0), g2 = col(Hg, 1), g3 = col(Hg, 2);
  const n1 = col(Hn, 0), n2 = col(Hn, 1), n3 = col(Hn, 2);
  const target = [6.70 * g2[0] + g3[0], 6.70 * g2[1] + g3[1], 6.70 * g2[2] + g3[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const den = dot(n1, n1) + dot(n3, n3);
  if (Math.abs(den) < 1e-12) return null;
  const s = (dot(n1, g1) + dot(n3, target)) / den;
  const p3 = [s * n2[0], s * n2[1], s * n2[2]];
  return [[g1[0], g2[0], p3[0], g3[0]],
          [g1[1], g2[1], p3[1], g3[1]],
          [g1[2], g2[2], p3[2], g3[2]]];
}
function projectP(P, x, y, z){
  const X = P[0][0] * x + P[0][1] * y + P[0][2] * z + P[0][3];
  const Y = P[1][0] * x + P[1][1] * y + P[1][2] * z + P[1][3];
  const W = P[2][0] * x + P[2][1] * y + P[2][2] * z + P[2][3];
  if (Math.abs(W) < 1e-9) return null;
  return [X / W, Y / W];
}
function applyH(H, x, y){
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d,
          (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
}
function localScale(H, x, y, vw, vh){
  const p0 = applyH(H, x, y), px = applyH(H, x + 0.5, y), py = applyH(H, x, y + 0.5);
  return {sx: Math.hypot((px[0] - p0[0]) * vw, (px[1] - p0[1]) * vh) / 0.5,
          sy: Math.hypot((py[0] - p0[0]) * vw, (py[1] - p0[1]) * vh) / 0.5};
}
function courtVolume(z){
  const Hg = homographyFromCourt(z);
  if (!Hg) return null;
  const e = BASELINE_EXPAND;
  const meter = [[0, -e], [COURT_W, -e], [COURT_W, COURT_L + e], [0, COURT_L + e]];
  const vw = video.videoWidth || 1920, vh = video.videoHeight || 1080;
  const netPx = courtData.netPx || vh * 0.18;
  // 优先用 5 条场地线 + 网面矩形（网带/左右立柱）求真实相机投影
  const Hn = homographyFromNetPlane();
  const P = Hn ? cameraFromPlanes(Hg, Hn) : null;
  if (P){
    const ground = meter.map(([x, y]) => projectP(P, x, y, 0));
    const top = meter.map(([x, y]) => projectP(P, x, y, 2.1));
    const good = ground.every(Boolean) && top.every(Boolean) &&
      top.every((p, i) => isFinite(p[0]) && isFinite(p[1]) && p[1] < ground[i][1]);
    if (good) return {ground, top, netPx, exact: true};
  }
  // 兜底：没有完整网面线时，按网高比例把外扩地面往上抬
  const ground = meter.map(p => applyH(Hg, p[0], p[1]));
  const ns = localScale(Hg, COURT_W / 2, COURT_L / 2, vw, vh);
  const vertNet = netPx / 1.55;
  const top = meter.map((p, i) => {
    const s = localScale(Hg, p[0], p[1], vw, vh);
    const vert = vertNet * (ns.sy > 1e-6 ? s.sy / ns.sy : 1);
    return [ground[i][0], ground[i][1] - 2.1 * vert / vh];
  });
  return {ground, top, netPx, exact: false};
}
function roiVisible(){
  const show = $('courtShowChk');
  return $('roiChk').checked && (!show || show.checked) &&
         video.videoWidth > 0 && video.getBoundingClientRect().width > 0;
}
function dbgLayout(){
  const on = dbgAny();
  if (!on || video.videoWidth <= 0 || video.getBoundingClientRect().width <= 0){
    dbgCv.style.display = 'none';
    return false;
  }
  const r = video.getBoundingClientRect();
  const s = $('stage').getBoundingClientRect();
  dbgCv.style.display = 'block';
  dbgCv.style.left = (r.left - s.left) + 'px';
  dbgCv.style.top = (r.top - s.top) + 'px';
  dbgCv.style.width = r.width + 'px';
  dbgCv.style.height = r.height + 'px';
  const dpr = window.devicePixelRatio || 1;
  dbgCv.width = Math.max(1, Math.round(r.width * dpr));
  dbgCv.height = Math.max(1, Math.round(r.height * dpr));
  dbgCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return true;
}
function pointInPoly(pt, poly){
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++){
    const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
    if (((yi > pt[1]) !== (yj > pt[1])) &&
        (pt[0] < (xj - xi) * (pt[1] - yi) / ((yj - yi) || 1e-9) + xi)) inside = !inside;
  }
  return inside;
}
function signedDistPoly(pt, poly){
  let inside = false, best = Infinity;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++){
    const x1 = poly[j][0], y1 = poly[j][1], x2 = poly[i][0], y2 = poly[i][1];
    const dx = x2 - x1, dy = y2 - y1;
    const t = Math.max(0, Math.min(1, ((pt[0] - x1) * dx + (pt[1] - y1) * dy) /
                                      ((dx * dx + dy * dy) || 1e-9)));
    best = Math.min(best, Math.hypot(pt[0] - (x1 + t * dx), pt[1] - (y1 + t * dy)));
    if (((y1 > pt[1]) !== (y2 > pt[1])) &&
        (pt[0] < (x2 - x1) * (pt[1] - y1) / ((y2 - y1) || 1e-9) + x1)) inside = !inside;
  }
  return inside ? best : -best;
}
function drawPeople(){
  if (dbgCv.style.display === 'none') return;
  const w = dbgCv.clientWidth, h = dbgCv.clientHeight;
  dbgCtx.clearRect(0, 0, w, h);
  if (DBG.diff) drawDiffHeat(w, h);
  if (DBG.flow) drawGroundGroups(w, h);
  drawPoseExp(w, h);
  drawDbgLegend(w, h);
}
/* COCO 17 关键点连线（0 鼻 1/2 眼 3/4 耳 5/6 肩 7/8 肘 9/10 腕 11/12 髋 13/14 膝 15/16 踝） */
const KPT_EDGES = [[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],[6,8],[8,10],
                   [5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
/* 显示端骨架平滑：在最近检测帧前后各取 2 帧，按检测框位置匹配同一个人，
   对每个关键点做置信度加权平均（居中窗口，不引入时间滞后）。只影响绘制，不改落盘数据。 */
function personMatchScore(a, b){
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const aa = Math.max(1e-6, (a[2] - a[0]) * (a[3] - a[1]));
  const bb = Math.max(1e-6, (b[2] - b[0]) * (b[3] - b[1]));
  const iou = inter / (aa + bb - inter);
  const dx = (a[0] + a[2] - b[0] - b[2]) / 2;
  const dy = (a[1] + a[3] - b[1] - b[3]) / 2;
  const s = Math.max(1e-4, (a[3] - a[1] + b[3] - b[1]) / 2);
  const dist = Math.hypot(dx, dy) / s;
  return iou + 0.35 * Math.max(0, 1.2 - dist);
}
function matchPersonInRows(rows, p){
  let best = null, bs = 0.10;
  for (const q of (rows || [])){
    if (!q || q.length < 5 + 17 * 3) continue;
    const sc = personMatchScore(p, q);
    if (sc > bs){ bs = sc; best = q; }
  }
  return best;
}
function kptSmoothK(){
  const el = $('kptSmoothSel');
  const v = el ? parseInt(el.value, 10) : 2;
  return isNaN(v) ? 2 : v;
}
function smoothKpts(ng, p){
  const list = D.gpeople || [];
  if (ng.idx == null || !p || p.length < 5 + 17 * 3) return null;
  const K = kptSmoothK();
  if (K <= 0) return null;
  const WT = [];
  for (let k = -K; k <= K; k++) WT.push(K + 1 - Math.abs(k));
  const maxDt = Math.max(0.2, (K + 2) / 30);   // 窗口越大允许的邻帧时间差越大；数据稀疏时仍不跨秒混合
  const sx = new Float64Array(17), sy = new Float64Array(17);
  const sw = new Float64Array(17), swt = new Float64Array(17);
  let used = 0;
  for (let k = -K; k <= K; k++){
    const row = list[ng.idx + k];
    if (!row) continue;
    if (Math.abs(row[0] - ng.t) > maxDt) continue;
    const q = (k === 0) ? p : matchPersonInRows(row[1], p);
    if (!q) continue;
    const w = WT[k + K];
    used++;
    for (let j = 0; j < 17; j++){
      const c = q[7 + j * 3];
      if (!(c > 0.02)) continue;
      sx[j] += q[5 + j * 3] * c * w;
      sy[j] += q[6 + j * 3] * c * w;
      sw[j] += c * w;
      swt[j] += w;
    }
  }
  if (!used) return null;
  const out = new Array(51).fill(0);
  for (let j = 0; j < 17; j++){
    if (swt[j] <= 0) continue;
    out[j * 3] = sx[j] / sw[j];
    out[j * 3 + 1] = sy[j] / sw[j];
    out[j * 3 + 2] = sw[j] / swt[j];
  }
  return out;
}
/* 人形检测行格式：[x1,y1,x2,y2,分数, 17×（x,y,置信度）...]；
   关键点按置信度淡出，低置信度的点/线不画出来污染画面。 */
function drawSkeleton(w, h, p, kp, color){
  if (!kp){
    if (!p || p.length < 5 + 17 * 3) return;
    kp = p.slice(5);
  }
  const pt = i => [kp[i * 3] * w, kp[i * 3 + 1] * h, kp[i * 3 + 2]];
  dbgCtx.lineCap = 'round';
  dbgCtx.strokeStyle = color || '#ffb066';
  dbgCtx.fillStyle = color || '#ffe0bd';
  for (const [a, b] of KPT_EDGES){
    const u = pt(a), v = pt(b);
    const al = Math.min(u[2], v[2]);
    if (!(al > 0.02)) continue;
    dbgCtx.globalAlpha = 0.22 + 0.78 * Math.min(1, al);
    dbgCtx.lineWidth = 2;
    dbgCtx.beginPath(); dbgCtx.moveTo(u[0], u[1]); dbgCtx.lineTo(v[0], v[1]); dbgCtx.stroke();
  }
  for (let i = 0; i < 17; i++){
    const u = pt(i);
    if (!(u[2] > 0.02)) continue;
    dbgCtx.globalAlpha = 0.22 + 0.78 * Math.min(1, u[2]);
    dbgCtx.beginPath(); dbgCtx.arc(u[0], u[1], 2.2, 0, Math.PI * 2); dbgCtx.fill();
  }
  dbgCtx.globalAlpha = 1;
}
function drawPersonBoxes(w, h){
  let ground = null;
  try{
    const zones = courtZones();
    const vol = zones ? courtVolume(zones) : null;
    ground = vol ? vol.ground : null;
  }catch(e){ ground = null; }
  const ng = nearestPeople();
  for (const p of (ng.list || [])){
    drawSkeleton(w, h, p, smoothKpts(ng, p));
    const x1 = p[0] * w, y1 = p[1] * h, x2 = p[2] * w, y2 = p[3] * h;
    const pt = footOfOrBottom(p);
    const inside = ground ? pointInPoly(pt, ground) : null;
    const dist = ground ? signedDistPoly(pt, ground) : 0;
    const prob = ground ? 1 / (1 + Math.exp(-dist / 0.012)) : null;
    const col = '#ff9f43';
    /* 场内概率用透明度表达：越在场地里越不透明（不再写「场内 100%」文字） */
    const alpha = prob === null ? 0.9 : Math.max(0.15, Math.min(1, 0.15 + 0.85 * prob));
    dbgCtx.globalAlpha = alpha;
    dbgCtx.strokeStyle = col;
    dbgCtx.lineWidth = inside === true ? 3 : 1.5;
    dbgCtx.setLineDash(inside === true ? [] : [5, 4]);
    dbgCtx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    dbgCtx.setLineDash([]);
    const fx = pt[0] * w, fy = pt[1] * h;
    dbgCtx.beginPath();
    dbgCtx.moveTo(fx - 5, fy - 9);
    dbgCtx.lineTo(fx + 5, fy - 9);
    dbgCtx.lineTo(fx, fy);
    dbgCtx.closePath();
    dbgCtx.fillStyle = col; dbgCtx.fill();
    dbgCtx.strokeStyle = '#000'; dbgCtx.lineWidth = 1.2; dbgCtx.stroke();
    dbgCtx.font = '12px "Segoe UI",sans-serif';
    dbgCtx.textBaseline = 'bottom';
    dbgCtx.fillStyle = col;
    let tid = null;
    try{
      ensurePeopleTracks();
      const tr = ((D.gtracks && D.gtracks[ng.idx] && D.gtracks[ng.idx][1]) || [])
        .find(q => q[4] === p);
      if (tr) tid = tr[0];
    }catch(_){}
    dbgCtx.globalAlpha = 1;
    if (tid != null){
      dbgCtx.font = 'bold 16px "Segoe UI",sans-serif';
      dbgCtx.fillStyle = col;
      dbgCtx.fillText('#' + tid, x1 + 2, y1 > 22 ? y1 - 3 : y2 + 19);
    }
    dbgCtx.globalAlpha = 1;
  }
}
/* ---------- 脚点轨迹：物理约束跟踪（脚点=躯干中点在框底的投影，米制位移上限 0.4 m/帧=12 m/s） ---------- */
/* 脚点（唯一入口，口径见《人形检测任务书》§17.7，三步，不许改）：
   1) 踝沿小腿外推 0.46 倍小腿长 → 脚底；踝必须比膝低、踝和膝置信度 ≥0.2，否则这只脚底未知；
   2) 过两脚底中点作与框底平行的水平线（只剩一只脚底就过那一只；两只都没有就是框底）；
   3) 与躯干竖线求交 → 脚点 = (躯干 x, 那条水平线的 y)。
   躯干 x = 肩 5/6 + 髋 11/12 中置信度 ≥0.2 的点的水平均值，不足 2 个退回框中点。
   两种数据形状都收：扁平数组 [x1,y1,x2,y2,分数, 17×3] 或 {bbox, kpts}。
   返回 [x, y]，0~1 归一化图像坐标。 */
const FOOT_K = 0.46;
function footPtOf(p){
  let b = null, kp = null;
  if (Array.isArray(p)){
    b = p;
    if (p.length >= 5 + 51){
      kp = [];
      for (let i = 0; i < 17; i++) kp.push([p[5 + i * 3], p[5 + i * 3 + 1], p[5 + i * 3 + 2]]);
    }
  } else if (p){
    b = p.bbox || null; kp = p.kpts || null;
  }
  if (!b || b.length < 4) return null;
  let tx = (b[0] + b[2]) / 2;
  if (kp){
    let sum = 0, n = 0;
    for (const i of [5, 6, 11, 12]){
      const q = kp[i];
      if (q && q[2] >= 0.2){ sum += q[0]; n++; }
    }
    if (n >= 2) tx = sum / n;
  }
  const ys = [];
  if (kp){
    for (const [ai, ki] of [[15, 14], [16, 13]]){
      const a = kp[ai], k = kp[ki];
      if (!a || !k || a[2] < 0.2 || k[2] < 0.2) continue;
      if (!(a[1] > k[1])) continue;
      ys.push(a[1] + FOOT_K * (a[1] - k[1]));
    }
  }
  const ty = ys.length === 2 ? (ys[0] + ys[1]) / 2
           : ys.length === 1 ? ys[0]
           : b[3];
  return [tx, ty];
}
/* 数据不完整时的退化：帧数组的脚点，失败就退回「框底中点」，保证绘制不中断 */
function footOfOrBottom(p){
  const q = footPtOf(p);
  if (q) return q;
  return [(p[0] + p[2]) / 2, p[3]];
}
function inv3(H){
  const a = H[0][0], b = H[0][1], c = H[0][2], d = H[1][0], e = H[1][1],
        f = H[1][2], g = H[2][0], h = H[2][1], i = H[2][2];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;
  const id = 1 / det;
  return [[A * id, -(b * i - c * h) * id, (b * f - c * e) * id],
          [B * id, (a * i - c * g) * id, -(a * f - c * d) * id],
          [C * id, -(a * h - b * g) * id, (a * e - b * d) * id]];
}
const TRACK_COLORS = ['#22d3ee', '#60a5fa', '#a3e635', '#fbbf24', '#f472b6',
                      '#c084fc', '#34d399', '#fb923c', '#e879f9', '#38bdf8'];
/* 常加速度卡尔曼：状态为 [位置, 速度, 加速度]，单位分别是 m、m/帧、m/帧²。
   物理约束：速度 ≤12 m/s，加速度 ≤5.5 m/s²。 */
const KF_F = [[1, 1, 0.5], [0, 1, 1], [0, 0, 1]];
const KF_FT = [[1, 0, 0], [1, 1, 0], [0.5, 1, 1]];
const KF_Q = (() => {
  const q = 1e-7;
  return [[q / 20, q / 8, q / 6], [q / 8, q / 3, q / 2], [q / 6, q / 2, q]];
})();
const KF_R = 0.12 * 0.12;
const KF_VMAX = 12 / 30, KF_AMAX = 5.5 / (30 * 30);
function mat3mul(A, B){
  const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++){
    let s = 0;
    for (let k = 0; k < 3; k++) s += A[i][k] * B[k][j];
    C[i][j] = s;
  }
  return C;
}
function kfClampAxis(kf, ax){
  if (kf.v[ax] > KF_VMAX) kf.v[ax] = KF_VMAX;
  else if (kf.v[ax] < -KF_VMAX) kf.v[ax] = -KF_VMAX;
  if (kf.a[ax] > KF_AMAX) kf.a[ax] = KF_AMAX;
  else if (kf.a[ax] < -KF_AMAX) kf.a[ax] = -KF_AMAX;
}
function kfNew(x, y){
  const P = () => [[0.01, 0, 0], [0, 0.04, 0], [0, 0, 0.0001]];
  return {p: [x, y], v: [0, 0], a: [0, 0], P: [P(), P()]};
}
function kfPredict(kf){
  for (let ax = 0; ax < 2; ax++){
    kf.p[ax] += kf.v[ax] + 0.5 * kf.a[ax];
    kf.v[ax] += kf.a[ax];
    const P = mat3mul(mat3mul(KF_F, kf.P[ax]), KF_FT);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) P[i][j] += KF_Q[i][j];
    kf.P[ax] = P;
    kfClampAxis(kf, ax);
  }
}
function kfInnovate(kf, z){
  const y = [z[0] - kf.p[0], z[1] - kf.p[1]];
  const S = [kf.P[0][0][0] + KF_R, kf.P[1][0][0] + KF_R];
  const d2 = y[0] * y[0] / Math.max(1e-9, S[0]) +
             y[1] * y[1] / Math.max(1e-9, S[1]);
  return [y, S, d2];
}
function kfUpdate(kf, y, S){
  for (let ax = 0; ax < 2; ax++){
    const P = kf.P[ax];
    const K = [P[0][0] / S[ax], P[1][0] / S[ax], P[2][0] / S[ax]];
    kf.p[ax] += K[0] * y[ax];
    kf.v[ax] += K[1] * y[ax];
    kf.a[ax] += K[2] * y[ax];
    const row0 = P[0].slice();
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) P[i][j] -= K[i] * row0[j];
    kfClampAxis(kf, ax);
  }
}
function hungarian(cost){
  /* 方阵最小代价分配；返回 assign[row] = col。用于匈牙利匹配。 */
  const n = cost.length;
  const u = new Array(n + 1).fill(0), v = new Array(n + 1).fill(0);
  const p = new Array(n + 1).fill(0), way = new Array(n + 1).fill(0);
  for (let i = 1; i <= n; i++){
    p[0] = i;
    let j0 = 0;
    const minv = new Array(n + 1).fill(Infinity);
    const used = new Array(n + 1).fill(false);
    do{
      used[j0] = true;
      const i0 = p[j0];
      let delta = Infinity, j1 = 0;
      for (let j = 1; j <= n; j++){
        if (used[j]) continue;
        const cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
        if (cur < minv[j]){ minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta){ delta = minv[j]; j1 = j; }
      }
      for (let j = 0; j <= n; j++){
        if (used[j]){ u[p[j]] += delta; v[j] -= delta; }
        else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do{ const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const ans = new Array(n).fill(-1);
  for (let j = 1; j <= n; j++) if (p[j] > 0) ans[p[j] - 1] = j - 1;
  return ans;
}
function courtTrackerHi(){
  let z = null;
  try{ z = courtZones(); }catch(_){ z = null; }
  if (!z) return null;
  const Hg = homographyFromCourt(z);
  return Hg ? inv3(Hg) : null;
}
/* 遮挡判据：一条断轨轨迹「最后一次被看到的框」当前被占了多大比例。
   用图像包含度而不是地面距离 —— 一人在网前、一人在底线，地面相距 5.8 m，
   透视压缩后框却叠在一起；拿地面距离判遮挡必然判错（170 s 实测：真遮挡 5.8 m、
   地面最近的 3.1 m 那人图像上根本没挨着）。 */
const OCC_CONT = 0.20;
function boxContRatio(a, b){
  if (!a || !b) return 0;
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const ar = (a[2] - a[0]) * (a[3] - a[1]);
  return ar > 1e-9 ? (w * h) / ar : 0;
}
/* 通用脚点追踪：rows = [[t, [检测...]], ...]，measureOf(检测) 返回
   {f:[球场米制x,y], w, h, ix:图像归一化脚点x, iy:图像归一化脚点y, box:图像归一化框}。 */
function trackRows(rows, measureOf){
  const MAX_STEP = 0.40, MAX_GAP = 8, MAX_GAP_OCC = 30;
  const active = [];
  let nextId = 1;
  const out = [], foot = [];
  const gapLimitFor = (tr, infos) => {
    /* 我最后被看到时占的那块图像，现在被别人占了多少？
       被吃掉 >= OCC_CONT → 视为被遮挡，上限放宽到 30 帧。
       没有 box 的旧数据退化成普通上限。 */
    const lb = tr.box;
    if (lb && infos){
      for (const it of infos){
        if (it.box && boxContRatio(lb, it.box) >= OCC_CONT) return MAX_GAP_OCC;
      }
    }
    return MAX_GAP;
  };
  for (let i = 0; i < rows.length; i++){
    const t = rows[i][0], boxes = rows[i][1] || [];
    const infos = [];
    for (const p of boxes){
      const m = measureOf(p);
      if (!m) continue;
      infos.push({p, f: m.f, w: m.w, h: m.h, ix: m.ix, iy: m.iy, box: m.box});
    }
    for (const tr of active) kfPredict(tr.kf);
    const activeNow = active.filter(tr => i - tr.last <= gapLimitFor(tr, infos));
    const used = new Array(infos.length).fill(false);
    const cur = [];
    let maxStep = 0, nViol = 0;
    if (activeNow.length && infos.length){
      const nT = activeNow.length, nD = infos.length, N = Math.max(nT, nD);
      const BIG = 1e6, UNMATCH = 1e5;
      const C = Array.from({length: N}, () => new Array(N).fill(0));
      const pinfo = Array.from({length: N}, () => new Array(N).fill(null));
      for (let r = 0; r < N; r++){
        for (let c = 0; c < N; c++){
          if (r < nT && c < nD){
            const tr = activeNow[r], it = infos[c];
            const gap = i - tr.last;
            const gl = Math.min(gap, MAX_GAP);
            const step = Math.hypot(it.f[0] - tr.z[0], it.f[1] - tr.z[1]);
            const sizeOk = 0.5 <= (it.w + 1) / (tr.w + 1) <= 2.0 &&
                           0.5 <= (it.h + 1) / (tr.h + 1) <= 2.0;
            if (step > MAX_STEP * gl + 0.05 || !sizeOk){
              C[r][c] = BIG;
            } else {
              const [y, S, d2] = kfInnovate(tr.kf, it.f);
              C[r][c] = Math.sqrt(d2) + 0.2 * step;
              pinfo[r][c] = {step, gap, y, S};
            }
          } else if (r < nT || c < nD){
            C[r][c] = UNMATCH;
          } else {
            C[r][c] = 0;
          }
        }
      }
      const asg = hungarian(C);
      for (let r = 0; r < nT; r++){
        const c = asg[r], pc = c >= 0 && c < nD ? pinfo[r][c] : null;
        if (!pc) continue;
        const tr = activeNow[r], it = infos[c];
        used[c] = true;
        kfUpdate(tr.kf, pc.y, pc.S);
        tr.z = it.f; tr.w = it.w; tr.h = it.h; tr.last = i; tr.box = it.box;
        const viol = pc.step > MAX_STEP * pc.gap + 1e-9;
        if (viol) nViol++;
        maxStep = Math.max(maxStep, pc.step / pc.gap);
        cur.push([tr.id, it.ix, it.iy, viol, it.p]);
      }
    }
    for (let j = 0; j < infos.length; j++){
      if (used[j]) continue;
      const it = infos[j];
      const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,
                  w: it.w, h: it.h, last: i, box: it.box};
      active.push(tr);
      cur.push([tr.id, it.ix, it.iy, false, it.p]);
    }
    for (let k = active.length - 1; k >= 0; k--){
      if (i - active[k].last > gapLimitFor(active[k], infos)) active.splice(k, 1);
    }
    out.push([t, cur]); foot.push([t, maxStep, nViol]);
  }
  return {tracks: out, foot};
}
function ensurePeopleTracks(){
  if (D.gtracks && !D.gtracksDirty) return;
  D.gtracks = []; D.gfoot = []; D.gtracksDirty = false;
  const rows = D.gpeople || [];
  if (!rows.length) return;
  const Hi = courtTrackerHi(); if (!Hi) return;
  const measure = p => {
    if (!p || p.length < 5) return null;
    const ft = footOfOrBottom(p);
    const fx = ft[0], fy = ft[1];
    const q = applyH(Hi, fx, fy);
    if (!q || !isFinite(q[0]) || !isFinite(q[1])) return null;
    if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
    return {f: q, w: (p[2] - p[0]) * 640, h: (p[3] - p[1]) * 360, ix: fx, iy: fy,
            box: [p[0], p[1], p[2], p[3]]};
  };
  const r = trackRows(rows, measure);
  D.gtracks = r.tracks; D.gfoot = r.foot;
}
/* 第二步实验变体的脚点追踪：每个变体各算一套，互不混用（脚点口径同 footPtOf）。 */
function ensureVariantTracks(key){
  if (!D.pexp || !D.pexp.people) return null;
  if (D.vtracks && D.vtracks[key]) return D.vtracks[key];
  const rows = D.pexp.people[key] || [];
  if (!rows.length) return null;
  const Hi = courtTrackerHi(); if (!Hi) return null;
  const measure = p => {
    const b = p && p.bbox;
    if (!b || b.length < 4) return null;
    const ft = footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
    const ix = ft[0], iy = ft[1];
    const q = applyH(Hi, ix, iy);
    if (!q || !isFinite(q[0]) || !isFinite(q[1])) return null;
    if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
    return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix, iy,
            box: [b[0], b[1], b[2], b[3]]};
  };
  const r = trackRows(rows, measure);
  if (!D.vtracks) D.vtracks = {};
  D.vtracks[key] = r;
  return r;
}
function drawTracks(w, h){
  ensurePeopleTracks();
  const rows = D.gtracks || [];
  if (!rows.length) return;
  const ng = nearestPeople();
  const idx = ng && ng.idx != null ? ng.idx : -1;
  if (idx < 0 || !rows[idx]) return;
  const cur = rows[idx][1] || [];
  const TRAIL = 60, DOT_R = 4, LINE_W = DOT_R * 2;
  for (const [id, fx, fy, viol] of cur){
    const pts = [];                       // [x, y, 是否超限]
    for (let k = Math.max(0, idx - TRAIL); k <= idx; k++){
      const e = (rows[k] && rows[k][1] || []).find(q => q[0] === id);
      if (e) pts.push([e[1] * w, e[2] * h, !!e[3]]);
    }
    const col = TRACK_COLORS[(id - 1) % TRACK_COLORS.length];
    /* 轨迹线宽与普通圆点直径一致；透明度从最旧一帧的 0 渐变到当前帧的 1 */
    const span = Math.max(1, pts.length - 1);
    for (let k = 1; k < pts.length; k++){
      dbgCtx.globalAlpha = k / span;
      dbgCtx.strokeStyle = col; dbgCtx.lineWidth = LINE_W;
      dbgCtx.beginPath(); dbgCtx.moveTo(pts[k - 1][0], pts[k - 1][1]);
      dbgCtx.lineTo(pts[k][0], pts[k][1]); dbgCtx.stroke();
    }
    /* 历史红大点保留在残影里，不随当前帧消失 */
    for (let k = 0; k < pts.length - 1; k++){
      if (!pts[k][2]) continue;
      dbgCtx.globalAlpha = k / span;
      dbgCtx.beginPath(); dbgCtx.arc(pts[k][0], pts[k][1], 9, 0, Math.PI * 2);
      dbgCtx.fillStyle = 'rgba(255,59,48,.95)'; dbgCtx.fill();
      dbgCtx.strokeStyle = '#fff'; dbgCtx.lineWidth = 2; dbgCtx.stroke();
      dbgCtx.fillStyle = '#fff'; dbgCtx.font = 'bold 11px "Segoe UI",sans-serif';
      dbgCtx.textAlign = 'center'; dbgCtx.textBaseline = 'middle';
      dbgCtx.fillText('!', pts[k][0], pts[k][1] + 1);
    }
    const q = pts.length ? pts[pts.length - 1] : [fx * w, fy * h];
    dbgCtx.globalAlpha = 1;
    if (viol){
      dbgCtx.beginPath(); dbgCtx.arc(q[0], q[1], 9, 0, Math.PI * 2);
      dbgCtx.fillStyle = 'rgba(255,59,48,.95)'; dbgCtx.fill();
      dbgCtx.strokeStyle = '#fff'; dbgCtx.lineWidth = 2; dbgCtx.stroke();
      dbgCtx.fillStyle = '#fff'; dbgCtx.font = 'bold 11px "Segoe UI",sans-serif';
      dbgCtx.textAlign = 'center'; dbgCtx.textBaseline = 'middle';
      dbgCtx.fillText('!', q[0], q[1] + 1);
    } else {
      dbgCtx.beginPath(); dbgCtx.arc(q[0], q[1], DOT_R, 0, Math.PI * 2);
      dbgCtx.fillStyle = col; dbgCtx.fill();
      dbgCtx.strokeStyle = '#000'; dbgCtx.lineWidth = 1.2; dbgCtx.stroke();
    }
  }
  dbgCtx.globalAlpha = 1;
}
function poseRowAt(list, t){
  if (!list || !list.length) return null;
  let lo = 0, hi = list.length - 1;
  while (lo < hi){
    const mid = (lo + hi) >> 1;
    if (list[mid][0] < t) lo = mid + 1; else hi = mid;
  }
  let best = lo;
  if (best > 0 && Math.abs(list[best - 1][0] - t) < Math.abs(list[best][0] - t)) best--;
  return Math.abs(list[best][0] - t) <= 0.12 ? list[best] : null;
}
function rowIndexAt(list, t, tol){
  if (!list || !list.length) return -1;
  let lo = 0, hi = list.length - 1;
  while (lo < hi){
    const mid = (lo + hi) >> 1;
    if (list[mid][0] < t) lo = mid + 1; else hi = mid;
  }
  let best = lo;
  if (best > 0 && Math.abs(list[best - 1][0] - t) < Math.abs(list[best][0] - t)) best--;
  return Math.abs(list[best][0] - t) <= (tol == null ? 0.12 : tol) ? best : -1;
}
function drawFootTrail(w, h, rows, idx, entry, color){
  if (!rows || idx < 0 || !entry) return;
  const TRAIL = 60, DOT_R = 4, LINE_W = DOT_R * 2;
  const id = entry[0];
  const pts = [];
  for (let k = Math.max(0, idx - TRAIL); k <= idx; k++){
    const e = (rows[k] && rows[k][1] || []).find(q => q[0] === id);
    if (e) pts.push([e[1] * w, e[2] * h, !!e[3]]);
  }
  const span = Math.max(1, pts.length - 1);
  for (let k = 1; k < pts.length; k++){
    dbgCtx.globalAlpha = k / span;
    dbgCtx.strokeStyle = color; dbgCtx.lineWidth = LINE_W;
    dbgCtx.beginPath(); dbgCtx.moveTo(pts[k - 1][0], pts[k - 1][1]);
    dbgCtx.lineTo(pts[k][0], pts[k][1]); dbgCtx.stroke();
  }
  for (let k = 0; k < pts.length - 1; k++){
    if (!pts[k][2]) continue;
    dbgCtx.globalAlpha = k / span;
    dbgCtx.beginPath(); dbgCtx.arc(pts[k][0], pts[k][1], 9, 0, Math.PI * 2);
    dbgCtx.fillStyle = 'rgba(255,59,48,.95)'; dbgCtx.fill();
    dbgCtx.strokeStyle = '#fff'; dbgCtx.lineWidth = 2; dbgCtx.stroke();
    dbgCtx.fillStyle = '#fff'; dbgCtx.font = 'bold 11px "Segoe UI",sans-serif';
    dbgCtx.textAlign = 'center'; dbgCtx.textBaseline = 'middle';
    dbgCtx.fillText('!', pts[k][0], pts[k][1] + 1);
  }
  const q = pts.length ? pts[pts.length - 1] : [entry[1] * w, entry[2] * h];
  dbgCtx.globalAlpha = 1;
  if (entry[3]){
    dbgCtx.beginPath(); dbgCtx.arc(q[0], q[1], 9, 0, Math.PI * 2);
    dbgCtx.fillStyle = 'rgba(255,59,48,.95)'; dbgCtx.fill();
    dbgCtx.strokeStyle = '#fff'; dbgCtx.lineWidth = 2; dbgCtx.stroke();
    dbgCtx.fillStyle = '#fff'; dbgCtx.font = 'bold 11px "Segoe UI",sans-serif';
    dbgCtx.textAlign = 'center'; dbgCtx.textBaseline = 'middle';
    dbgCtx.fillText('!', q[0], q[1] + 1);
  } else {
    dbgCtx.beginPath(); dbgCtx.arc(q[0], q[1], DOT_R, 0, Math.PI * 2);
    dbgCtx.fillStyle = color; dbgCtx.fill();
    dbgCtx.strokeStyle = '#000'; dbgCtx.lineWidth = 1.2; dbgCtx.stroke();
  }
}
/* 姿态实验：选中某个变体时，同时画它自己的人形框、骨架和脚点轨迹。 */
function drawPoseExp(w, h){
  if (!D.pexp || !D.pexp.people) return;
  const t = video.currentTime || 0;
  let ground = null;
  try{
    const zones = courtZones();
    const vol = zones ? courtVolume(zones) : null;
    ground = vol ? vol.ground : null;
  }catch(e){ ground = null; }
  for (let i = 0; i < POSE_META.length; i++){
    if (!DBG.pose[i]) continue;
    const m = POSE_META[i];
    const row = poseRowAt(D.pexp.people[m.key], t);
    if (!row) continue;
    const tr = ensureVariantTracks(m.key);
    const ti = tr ? rowIndexAt(tr.tracks, t) : -1;
    const cur = ti >= 0 ? (tr.tracks[ti][1] || []) : [];
    for (const p of (row[1] || [])){
      const b = p.bbox || [];
      if (b.length < 4) continue;
      const kp = [];
      for (const q of (p.kpts || [])) kp.push(q[0], q[1], q[2]);
      if (kp.length < 51) continue;
      const ft = footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
      const fx = ft[0], fy = ft[1];
      const inside = ground ? pointInPoly([fx, fy], ground) : null;
      const dist = ground ? signedDistPoly([fx, fy], ground) : 0;
      const prob = ground ? 1 / (1 + Math.exp(-dist / 0.012)) : null;
      const e = cur.find(q => q[4] === p);
      const color = e ? TRACK_COLORS[(e[0] - 1 + i * 5) % TRACK_COLORS.length] : m.color;
      if (e) drawFootTrail(w, h, tr.tracks, ti, e, color);
      const x1 = b[0] * w, y1 = b[1] * h, x2 = b[2] * w, y2 = b[3] * h;
      /* 同人形框：场内概率越大越不透明 */
      dbgCtx.globalAlpha = prob === null ? 0.95
        : Math.max(0.15, Math.min(1, 0.15 + 0.85 * prob));
      dbgCtx.strokeStyle = color;
      dbgCtx.lineWidth = inside === true ? 3 : 1.5;
      dbgCtx.setLineDash(inside === true ? [] : [5, 4]);
      dbgCtx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      dbgCtx.setLineDash([]);
      const dx = fx * w, dy = fy * h;
      dbgCtx.beginPath();
      dbgCtx.moveTo(dx - 5, dy - 9);
      dbgCtx.lineTo(dx + 5, dy - 9);
      dbgCtx.lineTo(dx, dy);
      dbgCtx.closePath();
      dbgCtx.fillStyle = color; dbgCtx.fill();
      dbgCtx.strokeStyle = '#000'; dbgCtx.lineWidth = 1.2; dbgCtx.stroke();
      drawSkeleton(w, h, null, kp, color);
      dbgCtx.globalAlpha = 1;
      dbgCtx.font = 'bold 16px "Segoe UI",sans-serif';
      dbgCtx.textBaseline = 'bottom';
      dbgCtx.fillStyle = color;
      dbgCtx.fillText(e ? '#' + e[0] : '',
                      x1 + 2, y1 > 22 ? y1 - 3 : y2 + 19);
    }
  }
}
let _pexpLoading = false;
async function ensurePoseExp(){
  if (D.pexp || _pexpLoading) return;
  _pexpLoading = true;
  try{
    const j = await (await fetch('/api/pose_exp')).json();
    if (!j.ok){ toast(j.error || '没有姿态实验数据'); return; }
    D.pexp = j;
    D.pexpWrist = null;
    D.vtracks = {};
    ensurePoseWrist();
    applyPoseRefined();
    draw();
    drawPeople();
  }catch(e){ D.pexpFailed = true; toast('姿态实验数据加载失败：' + e.message); }
  finally{ _pexpLoading = false; }
}
/* 10s 姿态实验的腕速：手腕相对躯干中心，3 点差分；只用于对比 640/320/256 的骨架质量 */
function poseRel(p){
  const k = p && p.kpts; if (!k || k.length < 17) return null;
  const ok = i => k[i] && k[i][2] > 0.05;
  if (!ok(5) || !ok(6) || !ok(11) || !ok(12)) return null;
  const t0 = [(k[5][0] + k[6][0] + k[11][0] + k[12][0]) / 4,
              (k[5][1] + k[6][1] + k[11][1] + k[12][1]) / 4];
  const sh = [(k[5][0] + k[6][0]) / 2, (k[5][1] + k[6][1]) / 2];
  const hp = [(k[11][0] + k[12][0]) / 2, (k[11][1] + k[12][1]) / 2];
  const S = Math.hypot(sh[0] - hp[0], sh[1] - hp[1]);
  if (!(S > 0.005)) return null;
  const rel = j => ok(j) ? [(k[j][0] - t0[0]) / S, (k[j][1] - t0[1]) / S] : null;
  return {l: rel(9), r: rel(10)};
}
function matchPosePerson(list, p){
  const b = p && p.bbox; if (!b) return null;
  const cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
  let best = null, bd = 0.07;
  for (const q of (list || [])){
    const qb = q && q.bbox; if (!qb) continue;
    const d = Math.hypot((qb[0] + qb[2]) / 2 - cx, (qb[1] + qb[3]) / 2 - cy);
    if (d < bd){ bd = d; best = q; }
  }
  return best;
}
function ensurePoseWrist(){
  if (!D.pexp || !D.pexp.people || D.pexpWrist) return;
  D.pexpWrist = {};
  const fps = D.pexp.fps || 30;
  for (const m of POSE_META){
    const rows = D.pexp.people[m.key] || [];
    const sig = [];
    for (let i = 0; i < rows.length; i++){
      const t = rows[i][0], ps = rows[i][1] || [];
      let best = 0;
      for (const p of ps){
        const rp = poseRel(p); if (!rp) continue;
        const q0 = i > 0 ? matchPosePerson(rows[i - 1][1], p) : null;
        const q2 = i + 1 < rows.length ? matchPosePerson(rows[i + 1][1], p) : null;
        const r0 = q0 ? poseRel(q0) : null, r2 = q2 ? poseRel(q2) : null;
        if (!r0 || !r2) continue;
        for (const side of ('lr')){
          if (!rp[side] || !r0[side] || !r2[side]) continue;
          const vx = (r2[side][0] - r0[side][0]) * fps / 2;
          const vy = (r2[side][1] - r0[side][1]) * fps / 2;
          best = Math.max(best, Math.hypot(vx, vy));
        }
      }
      sig.push([t, best]);
    }
    D.pexpWrist[m.key] = sig;
  }
}
/* 机标扫描过程中「场地活动 / 人形检测」的实时增量：
   服务端每次轮询下发新算出的行 [t, 活动分, groups, sdiff, people]，
   这里按时间插入（补扫别的区间时可能乱序），避免重复行。 */
function upsertByT(arr, t, val, tol){
  let lo = 0, hi = arr.length - 1;
  while (lo <= hi){
    const mid = (lo + hi) >> 1;
    const d = arr[mid][0] - t;
    if (Math.abs(d) <= tol){ arr[mid] = [t, val]; return; }
    if (d < 0) lo = mid + 1; else hi = mid - 1;
  }
  arr.splice(lo, 0, [t, val]);
}
function applyGroundRows(rows){
  if (!Array.isArray(rows) || !rows.length) return;
  let addedSd = false, peopleTouched = false;
  for (const r of rows){
    const t = +(r && r[0]);
    if (!isFinite(t)) continue;
    upsertByT(D.gmov, t, +(r[1]) || 0, 5e-4);
    const groups = r[2];
    if (Array.isArray(groups) && groups.length) upsertByT(gGroups, t, groups, 5e-4);
    const sd = r[3];
    if (sd != null && isFinite(sd)){ upsertByT(D.gdiff, t, +sd, 5e-4); addedSd = true; }
    const people = r[4];
    if (Array.isArray(people)){
      upsertByT(D.gpeopleRaw, t, people, 5e-4);
      peopleTouched = true;
    }
  }
  if (peopleTouched){
    applyPoseRefined();
    D.gtracksDirty = true;
  }
  if (addedSd){
    D.gonsets = computeGroundServes(D.gdiff);
    D.gdeads = computeGroundDead(D.gdiff, D.gonsets, D.ahitsConf || D.ahits);
    gateAutoRounds();
  }
}
/* 第二步精修数据（框+关键点）存在时，按帧取代第一步；优先 +320，回退 +256。 */
function applyPoseRefined(){
  const raw = D.gpeopleRaw || [];
  if (!raw.length) return;
  const P = (D.pexp && D.pexp.people) || null;
  let ref = P ? (P.ylp640_320 || null) : null;
  if ((!ref || !ref.length) && P) ref = P.ylp640_256 || null;
  if (!ref || !ref.length){
    D.gpeople = raw;
    D.gtracksDirty = true;
    return;
  }
  const flat = list => (list || []).map(p => {
    const row = [p.bbox[0], p.bbox[1], p.bbox[2], p.bbox[3], p.score || 0];
    for (const q of (p.kpts || [])) row.push(q[0], q[1], q[2]);
    return row;
  });
  const times = ref.map(r => r[0]);
  let j = 0;
  D.gpeople = raw.map(r => {
    const t = r[0];
    while (j + 1 < times.length &&
           Math.abs(times[j + 1] - t) <= Math.abs(times[j] - t)) j++;
    if (j < times.length && Math.abs(times[j] - t) <= 0.017 &&
        Array.isArray(ref[j][1])){
      return [t, flat(ref[j][1])];
    }
    return r;
  });
  D.gtracksDirty = true;
}
/* ---------- 场地地面活动（服务端俯视光流 + group 聚类） ---------- */
async function loadGround(){
  if (!D.path) return;
  try{
    const j = await (await fetch(apiUrl('/api/ground'))).json();
    if (!j) return;
    const sc = Array.isArray(j.score) ? j.score : [];
    D.gmov = sc.map(p => [p[0], p[1]]);
    D.gdiff = (Array.isArray(j.sdiff) ? j.sdiff : []).map(p => [p[0], p[1]]);
    _g10 = null;   // 新文件/新数据：丢掉 10 Hz 缓存
    gGroups = Array.isArray(j.groups) ? j.groups : [];
    D.gpeopleRaw = Array.isArray(j.people) ? j.people : [];
    applyPoseRefined();
    D.groundStats = j.stats || {};
    D.groundHint = j.hint || '';
    // 发球检测用俯视灰度差分：光流对发球前的准备动作太敏感，静默特征弱得多
    D.gonsets = computeGroundServes(D.gdiff);
    D.gdeads = computeGroundDead(D.gdiff, D.gonsets, D.ahitsConf || D.ahits);
    gateAutoRounds();
    renderList(); renderDetMemo();     // 门控会改 D.auto，列表/摘要要跟着刷新
    if (D.gmov.length) draw();
  }catch(e){}
}

/* ---------- 机标回合：用「发球画 + 死球画」重建 ----------
   1) 服务端原始回合在死球时刻切开（邻场持续有击球声也切）；
   2) 每段的起点吸附到该段活动真正起来的位置附近 8 s 内最近的真实发球标记；
   3) 整段地面活动太低的丢弃（那是邻场噪声连出来的假回合）；
   4) 发球标记后面有明显活动、但原始回合没覆盖到的，补一个回合（如 8:14~8:18）；
   5) 重叠的合并。
   这样每个机标回合起点都有发球标记，且不会被邻场击球声无限延长。 */
function gateAutoRounds(){
  const raw = D.autoRaw || [];
  if (!raw.length){
    // 还没拿到服务端权威列表时不要清空当前列表（检测刚开始时 ground 可能先到）
    if (!(D.auto && D.auto.length)) D.auto = [];
    return;
  }
  if (D.autoFinal){
    // 后端已经用「击球声链 + 发球画 + 死球画」算好最终回合，前端只负责显示
    D.auto = raw.map(r => ({start: Number(r.start), end: Number(r.end)}));
    return;
  }
  const marks = (D.gonsets || [])
    .map(e => Number(e[0])).filter(t => isFinite(t)).sort((a, b) => a - b);
  const deads = (D.gdeads || [])
    .map(e => Number(e[0])).filter(t => isFinite(t)).sort((a, b) => a - b);
  if (!marks.length || !deads.length){
    D.auto = raw.map(r => ({start: Number(r.start), end: Number(r.end)}));
    return;
  }
  const A = ground10();
  D.auto = planRounds(raw, marks, deads, (a, b) => mean10(A, a, b), D.ahitsS || []);
}

/* 地面活动（帧差）重采样成 10 Hz，带前缀和，供活动均值/死球检测快速查询 */
let _g10 = null, _g10N = -1;
function ground10(){
  if (_g10 && D.gdiff.length === _g10N) return _g10;
  const T = [], V = [];
  let bb = null, ts = 0, ss = 0, c = 0;
  for (const p of (D.gdiff || [])){
    const t = +p[0], v = +p[1];
    if (!isFinite(t) || !isFinite(v)) continue;
    const b = Math.floor(t / 0.1 + 1e-5);
    if (bb !== null && b !== bb){ T.push(ts / c); V.push(ss / c); ts = ss = 0; c = 0; }
    bb = b; ts += t; ss += v; c++;
  }
  if (c){ T.push(ts / c); V.push(ss / c); }
  const PS = [0];
  for (const v of V) PS.push(PS[PS.length - 1] + v);
  _g10 = {T, V, PS};
  _g10N = (D.gdiff || []).length;
  return _g10;
}
function _lb(arr, t){
  let lo = 0, hi = arr.length;
  while (lo < hi){ const m = (lo + hi) >> 1; if (arr[m] < t) lo = m + 1; else hi = m; }
  return lo;
}
function mean10(A, a, b){
  const i = _lb(A.T, a), j = _lb(A.T, b + 1e-9);
  return j > i ? (A.PS[j] - A.PS[i]) / (j - i) : 0;
}
function peak10(A, a, b){
  const i = _lb(A.T, a), j = _lb(A.T, b + 1e-9);
  let pk = 0;
  for (let k = i; k < j; k++) pk = Math.max(pk, A.PS[k + 1] - A.PS[k]);
  return pk;
}

/* 死球检测：地面活动连续安静 1.2 s，且再往前 5 s 有过活动 → 死球。
   返回 [[t, 安静均值, 1], ...]，t 是「已经安静满 1.2 s」的时刻。

   2026-12-04 按人标 37 个回合重新标定（目标：可信度第一、检测率第二）：
   · 人标回合结束的瞬间地面活动并不低（结束前 1.2 s 均值 p50 = 0.071），
     球员收拍、走位还要再动 1~3 s 才安静下来，所以死球天然比人标终点晚一点；
   · 评分口径：死球落在「回合结束之后、下一回合开始之前」的间隔里算正确，
     落在回合内部算误报。检测率按回合时长加权。
   · 旧参数 0.045/0.045/2 s/2 s：71 条，可信度 80.3%，检测率 100%（重复多、噪声大）；
   · 只用均值看「前面有没有活动」会漏掉短回合（结束时活动还没升起来）：
     0.02/0.03/5 s/9 s 是 39 条，可信度 94.9%，检测率 97.7%；
   · 把「前面 5 s 均值」改成「前面 5 s 峰值」后：45 条，可信度 95.6%、检测率 100%；
   · 再对「两个死球之间没有发球画」的连续对去重：前一个死球后 4 秒内又出现
     击球声，说明这一分还在继续，前一个只是回合中段的短暂停顿，删掉它、
     以后一个为准。annot 上剩 41 条，可信度 100%、检测率 100%
     （删掉的是 1:43.8、6:03.8 两条误报，以及两条重复标记）。 */
function computeGroundDead(hist, marks, hits){
  const LOW = 0.02, ACT = 0.03, GRACE = 1.2, BEFORE = 5.0, GAP = 9.0;
  const out = [];
  if (!hist || hist.length < 20) return out;
  const T = [], V = [];
  let bb = null, ts = 0, ss = 0, c = 0;
  for (const p of hist){
    const t = +p[0], v = +p[1];
    if (!isFinite(t) || !isFinite(v)) continue;
    const b = Math.floor(t / 0.1 + 1e-5);
    if (bb !== null && b !== bb){ T.push(ts / c); V.push(ss / c); ts = ss = 0; c = 0; }
    bb = b; ts += t; ss += v; c++;
  }
  if (c){ T.push(ts / c); V.push(ss / c); }
  const PS = [0];
  for (const v of V) PS.push(PS[PS.length - 1] + v);
  const A = {T, PS};
  let armed = true, last = -9;
  for (let i = 0; i < T.length; i++){
    const t = T[i];
    if (!armed){ if (mean10(A, t - 0.5, t) > ACT) armed = true; continue; }
    if (t - last < GAP) continue;
    const q = mean10(A, t - GRACE, t);
    const before = peak10(A, t - GRACE - BEFORE, t - GRACE);
    if (q < LOW && before > ACT){ out.push([t, q, 1]); last = t; armed = false; }
  }
  // 同一分结束后的两段安静：中间没有发球画、且前一段之后 4 秒内又出现击球声，
  // 说明前一个「死球」只是回合中段的短暂停顿，删掉它、以后一个为准。
  const _ht = h => (typeof h === 'number' ? h : (Array.isArray(h) ? h[0] : (h && h.t)));
  const mk = (marks || []).map(_ht).filter(isFinite).sort((a, b) => a - b);
  const hs = (hits || []).map(_ht).filter(isFinite).sort((a, b) => a - b);
  if (mk.length && hs.length && out.length > 1){
    const keep = [out[0]];
    for (let i = 1; i < out.length; i++){
      const p = keep[keep.length - 1][0], d = out[i][0];
      const noServe = !mk.some(m => m > p - 0.01 && m < d);
      if (noServe && hs.some(h => h > p && h <= p + 4.0)) keep[keep.length - 1] = out[i];
      else keep.push(out[i]);
    }
    return keep;
  }
  return out;
}

/* 纯函数：给定原始回合、发球标记、死球时刻、活动均值与击球声，重建机标回合。

   2026-12-04 复核人标 37 个回合的「结束时刻」地面活动：结束瞬间并不安静
   （结束前 1.2 s 均值分位数 p10/p50/p90 = 0.016 / 0.071 / 0.277），球员收拍、
   走位还要再动 2~4 s，所以「等地面安静下来」不适合当回合终点。
   真正对齐人标终点的是「最后一拍 + 0.9 s」（末拍相对人标终点的偏差
   p50 = +0.69 s、p90 = +1.9 s）。因此：
     · 终点 = 最后一拍 + 0.9 s（不发散、不被邻场尾音拖长）；
     · 死球画只用来切服务端的长链——只有在安静段之后 3.5 s 内既没有 2 拍以上、
       活动也没恢复，才认为这一回合真的结束；否则视为回合中的短暂停顿；
     · 起点吸附到段首 ±3 s 内最近的真实发球标记（只用发球画），吸附不到就丢弃
       （邻场击球声连出来的假回合没有发球）；
     · 发球补漏：标记附近若有一串击球声，用链尾定终点；完全没击球声时最多补 1.5 s。 */
function planRounds(raw, marks, deads, actMean, hits){
  const MIN_ACT = 0.015, SNAP_BACK = 3.0, SNAP_FWD = 1.5, POST = 0.9;
  const CONT_WIN = 3.5, CONT_HITS = 2, CONT_ACT = 0.03;
  const FILL_ACT = 0.03, FILL_START = 2.5, FILL_CAP = 1.5, GAPCUT = 3.1;
  const A = ground10();
  const H = (hits || []).map(h => [+h[0], +h[1]]).filter(h => isFinite(h[0])).sort((a, b) => a[0] - b[0]);
  const near = (t, a, b) => {
    let best = null, bd = Infinity;
    for (const m of marks){
      if (m < a) continue;
      if (m > b) break;
      const d = Math.abs(m - t);
      if (d < bd){ bd = d; best = m; }
    }
    return best;
  };
  const lastHit = (a, b) => {
    let t = null;
    for (const h of H){ if (h[0] < a) continue; if (h[0] > b) break; t = h[0]; }
    return t;
  };
  const hitsBetween = (a, b) => {
    let n = 0;
    for (const h of H){ if (h[0] < a) continue; if (h[0] > b) break; n++; }
    return n;
  };
  // 1) 服务端原始回合按死球切段；首段吸附发球，后续段判定是否「续打」
  const out = [];
  for (const r of raw){
    const st0 = Number(r.start), en0 = Number(r.end);
    if (!isFinite(st0) || !isFinite(en0)) continue;
    const cut = [st0];
    for (const d of deads) if (d > st0 + 0.3 && d < en0 - 0.3) cut.push(d);
    cut.push(en0);
    let cur = null;
    for (let i = 0; i < cut.length - 1; i++){
      const a = cut[i], b = cut[i + 1];
      if (b - a < 0.4) continue;
      if (i > 0 && cur){
        // 死球之后马上又打起来（≥2 拍且活动不低）→ 只是回合中的停顿
        if (hitsBetween(a + 0.2, a + CONT_WIN) >= CONT_HITS &&
            actMean(a, a + 3.0) >= CONT_ACT){
          cur.end = Math.max(cur.end, Math.min(b + 0.5, (lastHit(a - 0.5, b + 0.5) || b - POST) + POST));
          continue;
        }
        cur = null;   // 真的结束了：后面的段没有新发球就不算同一回合
      }
      if (actMean(a, b) < MIN_ACT) continue;
      const st = near(a, a - SNAP_BACK, a + SNAP_FWD);
      if (st === null) continue;
      cur = {start: st, end: Math.max(st, b)};
      out.push(cur);
    }
  }
  // 2) 发球标记补漏：有发球、确实有活动，但没有任何回合覆盖
  for (const m of marks){
    if (out.some(r => r.start - 2.0 <= m && m <= r.end + 0.5)) continue;
    if (actMean(m, m + 3.0) < FILL_ACT) continue;
    // 标记附近起手的击球链：用链尾 + 0.9 s 定终点
    let idx = -1, bd = Infinity;
    for (let i = 0; i < H.length; i++){
      const t = H[i][0];
      if (t < m - 1.0 || t > m + FILL_START) continue;
      const d = Math.abs(t - m);
      if (d < bd){ bd = d; idx = i; }
    }
    let end = null;
    if (idx >= 0){
      let j = idx;
      while (j + 1 < H.length && H[j + 1][0] - H[j][0] <= GAPCUT) j++;
      end = H[j][0] + POST;
    }else{
      // 完全没击球声（漏检）：只能按活动衰减收，且最多 1.5 s，避免拖出长尾
      for (let t = m + 0.8; t <= m + FILL_CAP; t += 0.1){
        if (mean10(A, t - 0.8, t) < 0.02 && mean10(A, t - 2.8, t - 0.8) > 0.025){ end = t; break; }
      }
      if (end === null) end = m + FILL_CAP;
    }
    if (end - m >= 0.4) out.push({start: m, end});
  }
  // 3) 尾巴修剪：终点之后超过 2 s 没有击球声 → 收到末拍 + 0.9 s
  for (const r of out){
    const last = lastHit(r.start - 1.0, r.end);
    if (last !== null && r.end - last > 2.0 && last + POST >= r.start + 0.4) r.end = last + POST;
  }
  // 4) 合并重叠
  out.sort((a, b) => a.start - b.start);
  const merged = [];
  for (const r of out){
    const last = merged[merged.length - 1];
    if (last && r.start <= last.end + 0.5){ last.end = Math.max(last.end, r.end); continue; }
    merged.push(r);
  }
  return merged;
}

/* 发球（疑似）检测：帧差「安静 → 抬升」+「急停再起」，按秒取窗口，
   兼容 10 Hz / 30 Hz 两种落盘数据（服务端已改为 30 fps）。
   参数在 annot.mp4 的 37 个人标发球上、按二值面积² + 俯视区域权重新口径校准：
   主档：当前 0.2 s 均值 > max(0.016, 2.8×前 0.1~0.7 s 均值)，且前 1.1 s 均值 <0.010；
   补充档：强活动（前 1.5 s 峰 >0.015）后几乎静止（<0.001），随后 1.5 s 内再起（峰 >0.02）；
   主档用最强优先 NMS（2 s 内只留活动最强的一拍），最后整体前移 0.2 s 对齐动作峰值。
   实测 37/37 检测率、可靠性 82.2%（全片检出 45 个）。
   时间轴可能不连续：相邻点间隔 > 0.25 s 视为断档，不跨档累计。 */
function computeGroundServes(hist){
  const out = [];
  if (!hist || hist.length < 20) return out;
  // 服务端现在按 30 fps 落盘；下面的参数是在 10 Hz 上标定的，
  // 先统一重采样成 0.1 s 一格（同格取均值），10 Hz / 30 Hz 数据结果一致。
  const R = [];
  let bb = null, tsum = 0, ssum = 0, cnt = 0;
  for (const p of hist){
    const t = +p[0], v = +p[1];
    if (!isFinite(t) || !isFinite(v)) continue;
    const b = Math.floor(t / 0.1 + 1e-5);
    if (bb !== null && b !== bb){
      R.push([tsum / cnt, ssum / cnt]);
      tsum = ssum = 0; cnt = 0;
    }
    bb = b; tsum += t; ssum += v; cnt++;
  }
  if (cnt) R.push([tsum / cnt, ssum / cnt]);
  hist = R;
  // 用前 30 个间隔的中位数估算采样率（这里应约为 10 Hz）
  const dts = [];
  for (let k = 1; k <= Math.min(hist.length - 1, 30); k++){
    const d = hist[k][0] - hist[k - 1][0];
    if (d > 0.002) dts.push(d);
  }
  dts.sort((a, b) => a - b);
  const hz = 1 / Math.max(0.005, dts.length ? dts[dts.length >> 1] : 0.1);
  const sidx = (sec) => Math.round(sec * hz);
  if (hist.length < sidx(1.2) + 2) return out;
  const gapAt = (k) => hist[k + 1][0] - hist[k][0] > 0.25;
  // 秒窗口 [n-sb, n-sa]（sa<sb，含两端）的均值；跨断档/越界返回 null
  const winMean = (n, sa, sb) => {
    const a = sidx(sa), b = sidx(sb);
    let sum = 0, cnt = 0;
    for (let k = n - b; k <= n - a; k++){
      if (k < 0 || k >= hist.length) return null;
      if (k + 1 < hist.length && gapAt(k)) return null;
      sum += hist[k][1]; cnt++;
    }
    return cnt ? sum / cnt : null;
  };
  const main = [];   // [t, s, cur]：候选（cur = 当前 0.2 s 活动均值，用于 NMS 比强弱）
  for (let n = sidx(1.2); n < hist.length; n++){
    const t = hist[n][0], s = hist[n][1];
    const pre = winMean(n, 0.1, 0.7);
    const cur = winMean(n, 0.0, 0.2);
    const quiet = winMean(n, 0.0, 1.1);
    if (pre == null || cur == null || quiet == null) continue;
    if (cur > Math.max(0.016, 2.8 * pre) && quiet < 0.010) main.push([t, s, cur]);
  }
  // 最强优先 NMS：一次发球的动作会持续 0.3~0.5 s，2 s 内只保留活动最强的那个，
  // 避免同一发球出两条线（旧的「保留第一个」会把线锚在动作刚起来的位置）。
  main.sort((a, b) => b[2] - a[2]);
  for (const c of main){
    if (!out.some(e => Math.abs(e[0] - c[0]) < 2.0)) out.push(c);
  }
  out.sort((a, b) => a[0] - b[0]);
  // 补充档：强活动 → 急停 → 再起（需要往后看 1.5 s）
  const third = [];
  const back = sidx(1.5), minCnt = Math.max(5, sidx(0.5));
  for (let k = 1; k < hist.length; k++){
    const s = hist[k][1];
    if (!(s < 0.001)) continue;
    let pk = 0, ok = true;
    for (let j = k - 1; j >= Math.max(0, k - back); j--){
      if (gapAt(j)){ ok = false; break; }
      if (hist[j][1] > pk) pk = hist[j][1];
    }
    if (!ok || pk <= 0.015) continue;
    let pf = 0, okf = true, cnt = 0;
    for (let j = k + 1; j <= Math.min(hist.length - 1, k + back); j++){
      if (gapAt(j - 1)){ okf = false; break; }
      if (hist[j][1] > pf) pf = hist[j][1];
      cnt++;
    }
    if (!okf || cnt < minCnt || pf <= 0.02) continue;
    third.push([hist[k][0], s, 3]);
  }
  // 补充档只在附近 2 s 内没有主档时才加入，避免链式去重跑偏
  let res = out;
  if (third.length){
    res = out.slice();
    for (const d of third){
      if (!res.some(e => Math.abs(d[0] - e[0]) <= 2.0)) res.push(d);
    }
    res.sort((a, b) => a[0] - b[0]);
  }
  // 帧差峰值比真实发球慢约 0.2 s（挥拍/走位的动作），整体前移对齐
  return res.map(d => [Math.max(0, d[0] - 0.2), d[1], d[2]]);
}


/* 当前时刻最近的 group 帧（服务端 10 Hz，按时间升序）。 */
function nearestGroups(t){
  if (!gGroups.length) return { t: null, list: [] };
  let lo = 0, hi = gGroups.length - 1;
  while (lo < hi){
    const mid = (lo + hi) >> 1;
    if (gGroups[mid][0] < t) lo = mid + 1; else hi = mid;
  }
  let best = lo;
  if (best > 0 && Math.abs(gGroups[best - 1][0] - t) < Math.abs(gGroups[best][0] - t)) best--;
  return { t: gGroups[best][0], list: gGroups[best][1] || [] };
}

/* 热区反向投影：把 48×96 活动热区按 24×48 块贴回球场梯形（半透明） */
/* 当前时刻最近的人形检测帧（服务端每帧）。 */
function nearestPeople(){
  const list = D.gpeople || [];
  if (!list.length) return { t: null, list: [] };
  const t = video.currentTime || 0;
  let lo = 0, hi = list.length - 1;
  while (lo < hi){
    const mid = (lo + hi) >> 1;
    if (list[mid][0] < t) lo = mid + 1; else hi = mid;
  }
  let best = lo;
  if (best > 0 && Math.abs(list[best - 1][0] - t) < Math.abs(list[best][0] - t)) best--;
  return { t: list[best][0], list: list[best][1] || [], idx: best };
}

/* debug 层图例（颜色避开红色场地线）。 */
function drawDbgLegend(w, h){
  const rows = [];
  if (DBG.diff) rows.push(['#1d4ed8', '地面活动（帧差）：深蓝色 = 变化面积']);
  if (DBG.flow) rows.push(['#a855f7', '地面活动（位移）：紫色 = group 轮廓与位移方向']);
  for (let i = 0; i < POSE_META.length; i++){
    if (DBG.pose[i]) rows.push([POSE_META[i].color, POSE_META[i].label + '：第二步实验骨架/框/脚点']);
  }
  if (!rows.length) return;
  dbgCtx.font = '11px "Segoe UI",sans-serif';
  dbgCtx.textAlign = 'left'; dbgCtx.textBaseline = 'top';
  let lw = 0;
  for (const r of rows) lw = Math.max(lw, dbgCtx.measureText(r[1]).width);
  dbgCtx.fillStyle = 'rgba(0,0,0,.55)';
  dbgCtx.fillRect(6, 6, lw + 26, rows.length * 16 + 8);
  rows.forEach((r, i) => {
    dbgCtx.fillStyle = r[0];
    dbgCtx.fillRect(11, 12 + i * 16, 9, 9);
    dbgCtx.fillStyle = 'rgba(255,255,255,.92)';
    dbgCtx.fillText(r[1], 26, 11 + i * 16);
  });
  if (!DBG.diff) return;
  let scv = null, bd = Infinity;
  const t = video.currentTime || 0;
  for (const [tt, s] of D.gdiff){
    const d = Math.abs(tt - t);
    if (d < bd){ bd = d; scv = s; }
  }
  dbgCtx.font = '13px "Segoe UI",sans-serif';
  dbgCtx.fillStyle = '#3b82f6';
  dbgCtx.fillText('地面活动（帧差） ' + (scv == null ? '--' : Math.round(scv * 100) + '%'), 12, h - 24);
}

/* 「击球画」debug：紫色远区检测带 + 当前分数条 + 最近画面峰。 */
function vhitScoreAt(t){
  const a = D.vscore || [];
  if (!a.length) return null;
  let lo = 0, hi = a.length - 1;
  while (lo < hi){
    const m = (lo + hi) >> 1;
    if (a[m][0] < t) lo = m + 1; else hi = m;
  }
  if (lo <= 0) return +a[0][1];
  const p = a[lo - 1], q = a[lo];
  const d = q[0] - p[0];
  return d > 1e-6 ? p[1] + (q[1] - p[1]) * (t - p[0]) / d : +q[1];
}
function drawVhitDebug(w, h){
  // 与服务端 320×180 光流的远区掩膜一致：y 0.38~0.58、x 0.02~0.98
  const x0 = 0.02 * w, x1 = 0.98 * w, y0 = 0.38 * h, y1 = 0.58 * h;
  dbgCtx.save();
  dbgCtx.fillStyle = 'rgba(168,85,247,.10)';
  dbgCtx.fillRect(x0, y0, x1 - x0, y1 - y0);
  dbgCtx.setLineDash([6, 4]);
  dbgCtx.strokeStyle = 'rgba(168,85,247,.95)';
  dbgCtx.lineWidth = 1.6;
  dbgCtx.strokeRect(x0 + .5, y0 + .5, x1 - x0 - 1, y1 - y0 - 1);
  dbgCtx.setLineDash([]);
  dbgCtx.font = '12px "Segoe UI",sans-serif';
  dbgCtx.textAlign = 'left'; dbgCtx.textBaseline = 'bottom';
  dbgCtx.fillStyle = 'rgba(216,180,254,.98)';
  dbgCtx.fillText('击球画检测远区', x0 + 4, y0 - 4);
  // 当前分数条（0~1）
  const t = video.currentTime || 0;
  const sc = vhitScoreAt(t);
  const bw = Math.min(180, (x1 - x0) * 0.42), bh = 8;
  const bx = x0 + 4, by = y1 + 6;
  dbgCtx.fillStyle = 'rgba(0,0,0,.6)';
  dbgCtx.fillRect(bx, by, bw, bh);
  if (sc != null && isFinite(sc)){
    dbgCtx.fillStyle = 'rgba(168,85,247,.95)';
    dbgCtx.fillRect(bx, by, bw * Math.max(0, Math.min(1, sc)), bh);
  }
  // 最近的画面峰（±2 s）
  let ev = null;
  for (const e of (D.vevents || [])){
    const d = Math.abs(e[0] - t);
    if (d <= 2.0 && (!ev || d < Math.abs(ev[0] - t))) ev = e;
  }
  dbgCtx.textBaseline = 'top';
  dbgCtx.fillStyle = 'rgba(216,180,254,.98)';
  dbgCtx.fillText('击球画 ' + (sc == null || !isFinite(sc) ? '--' : sc.toFixed(2)) +
                  (ev ? '   峰 ' + (+ev[1]).toFixed(2) + ' @ ' + fmt(ev[0]) : ''),
                  bx, by + bh + 4);
  dbgCtx.restore();
}

/* 位移 group 反向投影：group 真轮廓填充+描边同色，紫色越深=group 分越大；
   中心箭头=位移方向，粗细也随 group 分。 */
function drawGroundGroups(w, h){
  const zone = courtZones();
  if (!zone) return;
  const Hg = homographyFromCourt(zone);
  if (!Hg) return;
  const items = nearestGroups(video.currentTime || 0).list;
  if (!items.length) return;
  const toImg = (px, py) => {
    const p = applyH(Hg, px / GR_W * COURT_W, py / GR_H * COURT_L);
    return p ? [p[0] * w, p[1] * h] : null;
  };
  let maxS = 1;
  for (const g of items) maxS = Math.max(maxS, g[5] || 0);
  dbgCtx.save();
  for (const g of items){
    const contour = g[0] || [];
    const cx = g[1], cy = g[2], dx = g[3], dy = g[4], score = g[5] || 0;
    const r = Math.max(0, Math.min(1, score / maxS));
    // 深浅：group 分越大 → 紫色越深、越不透明；填充与边界同一色
    const light = (72 - 34 * r).toFixed(0);
    const fillCol = 'hsla(270,88%,' + light + '%,' + (0.12 + 0.40 * r).toFixed(2) + ')';
    const lineCol = 'hsla(270,88%,' + light + '%,' + (0.42 + 0.55 * r).toFixed(2) + ')';
    if (contour.length >= 3){
      dbgCtx.beginPath();
      let started = false;
      for (const pt of contour){
        const q = toImg(pt[0], pt[1]);
        if (!q){ started = false; continue; }
        if (!started){ dbgCtx.moveTo(q[0], q[1]); started = true; }
        else dbgCtx.lineTo(q[0], q[1]);
      }
      dbgCtx.closePath();
      dbgCtx.fillStyle = fillCol;
      dbgCtx.fill();
      dbgCtx.strokeStyle = lineCol;
      dbgCtx.lineWidth = 1.2 + 1.4 * r;
      dbgCtx.stroke();
    }
    const p0 = toImg(cx, cy);
    const p1 = toImg(cx + dx * 6, cy + dy * 6);
    if (!p0 || !p1) continue;
    dbgCtx.strokeStyle = lineCol;
    dbgCtx.lineWidth = 1.4 + 2.0 * r;
    dbgCtx.beginPath(); dbgCtx.moveTo(p0[0], p0[1]); dbgCtx.lineTo(p1[0], p1[1]); dbgCtx.stroke();
    if (Math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 3){
      const ang = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]), ah = 5 + 3 * r;
      dbgCtx.beginPath();
      dbgCtx.moveTo(p1[0], p1[1]);
      dbgCtx.lineTo(p1[0] - ah * Math.cos(ang - 0.4), p1[1] - ah * Math.sin(ang - 0.4));
      dbgCtx.lineTo(p1[0] - ah * Math.cos(ang + 0.4), p1[1] - ah * Math.sin(ang + 0.4));
      dbgCtx.closePath();
      dbgCtx.fillStyle = lineCol; dbgCtx.fill();
    }
  }
  dbgCtx.restore();
}

/* 「地面活动（帧差）」热区：二值 mask（|Δ| >= 噪声阈值）按视频帧缓存，
   统一深蓝色 20% 透明；同一视频帧重复重绘不会闪烁，每一帧都有热区。 */
function drawDiffHeat(w, h){
  const zone = courtZones();
  if (!zone) return;
  const Hg = homographyFromCourt(zone);
  if (!Hg) return;
  const cur = groundGrayFrom(video);
  if (!cur) return;
  const t = video.currentTime || 0;
  const key = Math.round(t * 30);        // 视频帧号（30 fps）
  const nCell = G_RW * G_RH;
  if (key !== gHeatKey){
    if (!gPrevGray){ gPrevGray = cur; gHeatKey = key; gHeatMask = null; return; }
    const mk = new Uint8Array(nCell);
    for (let k = 0; k < nCell; k++){
      const a = gPrevGray[k], b = cur[k];
      if (a < 0 || b < 0) continue;
      if (Math.abs(b - a) >= 26) mk[k] = 1;   // 比服务端阈值高一些，先滤掉弱噪声
    }
    // 去掉孤立点：3×3 邻域内（含自己）少于 3 个变化格的不画
    const mk2 = new Uint8Array(nCell);
    for (let j = 0; j < G_RH; j++){
      for (let i = 0; i < G_RW; i++){
        const k = j * G_RW + i;
        if (!mk[k]) continue;
        let c = 0;
        for (let dj = -1; dj <= 1; dj++){
          const jj = j + dj;
          if (jj < 0 || jj >= G_RH) continue;
          for (let di = -1; di <= 1; di++){
            const ii = i + di;
            if (ii < 0 || ii >= G_RW) continue;
            if (mk[jj * G_RW + ii]) c++;
          }
        }
        if (c >= 3) mk2[k] = 1;
      }
    }
    gHeatMask = mk2;
    gHeatKey = key;
    gPrevGray = cur;
  }
  const mk = gHeatMask;
  if (!mk) return;
  const nx = G_RW + 1, ny = G_RH + 1;
  const px = new Float32Array(nx * ny), py = new Float32Array(nx * ny);
  for (let j = 0; j < ny; j++){
    const y = j / G_RH * COURT_L;
    for (let i = 0; i < nx; i++){
      const p = applyH(Hg, i / G_RW * COURT_W, y);
      const k = j * nx + i;
      px[k] = p[0] * w; py[k] = p[1] * h;
    }
  }
  dbgCtx.save();
  dbgCtx.fillStyle = 'rgb(29,78,216)';
  for (let j = 0; j < G_RH; j++){
    for (let i = 0; i < G_RW; i++){
      if (!mk[j * G_RW + i]) continue;
      const k0 = j * nx + i, k1 = k0 + 1, k2 = k0 + nx + 1, k3 = k0 + nx;
      dbgCtx.beginPath();
      dbgCtx.moveTo(px[k0], py[k0]);
      dbgCtx.lineTo(px[k1], py[k1]);
      dbgCtx.lineTo(px[k2], py[k2]);
      dbgCtx.lineTo(px[k3], py[k3]);
      dbgCtx.closePath(); dbgCtx.fill();
    }
  }
  dbgCtx.restore();
}

function refreshPeople(force){
  // 帧差叠加层的数据来自机标扫描的落盘结果，这里只按当前时间重绘
  if (!dbgAny()) return;
  if (!dbgLayout()) return;
  let scv = null, bd = Infinity;
  const t = video.currentTime || 0;
  for (const [tt, s] of D.gdiff){
    const d = Math.abs(tt - t);
    if (d < bd){ bd = d; scv = s; }
  }
  $('peopleInfo').textContent = scv == null ? '' : '帧差分 ' + Math.round(scv * 100) + '%';
  drawPeople();
}
function roiLayout(){
  dbgLayout();
  if (!roiVisible()){ roiCv.style.display = 'none'; drawPeople(); return; }
  const r = video.getBoundingClientRect();
  const s = $('stage').getBoundingClientRect();
  roiCv.style.display = 'block';
  roiCv.style.left = (r.left - s.left) + 'px';
  roiCv.style.top = (r.top - s.top) + 'px';
  roiCv.style.width = r.width + 'px';
  roiCv.style.height = r.height + 'px';
  const dpr = window.devicePixelRatio || 1;
  roiCv.width = Math.max(1, Math.round(r.width * dpr));
  roiCv.height = Math.max(1, Math.round(r.height * dpr));
  roiCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  roiDraw(r.width, r.height);
  drawPeople();
}
function roiPoly(pts, w, h){
  roiCtx.beginPath();
  pts.forEach(([x, y], i) => i ? roiCtx.lineTo(x * w, y * h) : roiCtx.moveTo(x * w, y * h));
  roiCtx.closePath();
}
function roiLine(a, b, w, h, color, width, dash){
  roiCtx.save();
  roiCtx.strokeStyle = color; roiCtx.lineWidth = width || 1;
  if (dash) roiCtx.setLineDash(dash);
  roiCtx.beginPath();
  roiCtx.moveTo(a[0] * w, a[1] * h); roiCtx.lineTo(b[0] * w, b[1] * h);
  roiCtx.stroke();
  roiCtx.restore();
}
function roiDraw(w, h){
  roiCtx.clearRect(0, 0, w, h);
  const z = courtZones();
  const np = netPlaneCorners();
  if (z){
    roiPoly(z.far, w, h);
    roiCtx.fillStyle = 'rgba(255,90,90,.055)'; roiCtx.fill();
    roiCtx.strokeStyle = 'rgba(255,110,110,.45)'; roiCtx.lineWidth = 1; roiCtx.stroke();
    roiPoly(z.near, w, h);
    roiCtx.fillStyle = 'rgba(255,90,90,.10)'; roiCtx.fill();
    roiCtx.strokeStyle = 'rgba(255,110,110,.45)'; roiCtx.lineWidth = 1; roiCtx.stroke();
    const fc = z.far.reduce((a, p) => [a[0] + p[0] / z.far.length, a[1] + p[1] / z.far.length], [0, 0]);
    const nc = z.near.reduce((a, p) => [a[0] + p[0] / z.near.length, a[1] + p[1] / z.near.length], [0, 0]);
    roiCtx.font = '14px "Segoe UI",sans-serif'; roiCtx.textBaseline = 'middle';
    roiCtx.fillStyle = 'rgba(255,90,90,.95)';
    roiCtx.fillText('远区', fc[0] * w, fc[1] * h);
    roiCtx.fillStyle = 'rgba(255,90,90,.95)';
    roiCtx.fillText('近区', nc[0] * w, nc[1] * h);

    const vol = courtVolume(z);
    if (vol){
      // 场地地面（近/远底线各外扩 1 m，边线不扩）
      roiPoly(vol.ground, w, h);
      roiCtx.fillStyle = 'rgba(255,90,90,.06)'; roiCtx.fill();
      roiCtx.strokeStyle = 'rgba(255,130,130,.80)'; roiCtx.lineWidth = 2.2;
      roiCtx.setLineDash([6, 4]); roiCtx.stroke(); roiCtx.setLineDash([]);
      // 外扩后的近/远底线：粗虚线，长方体底棱就用这两条线
      roiLine(vol.ground[0], vol.ground[1], w, h, 'rgba(255,205,70,.95)', 4, [12, 7]);
      roiLine(vol.ground[3], vol.ground[2], w, h, 'rgba(255,205,70,.95)', 4, [12, 7]);
      const em = [(vol.ground[0][0] + vol.ground[1][0]) / 2,
                  (vol.ground[0][1] + vol.ground[1][1]) / 2];
      roiCtx.font = '13.5px "Segoe UI",sans-serif'; roiCtx.textAlign = 'center';
      roiCtx.textBaseline = 'bottom';
      roiCtx.fillStyle = 'rgba(255,215,90,.98)';
      roiCtx.fillText('底线外扩 1 m', em[0] * w, em[1] * h - 5);
      roiCtx.textAlign = 'left';
      // 向上 2.1 m 的顶面
      roiPoly(vol.top, w, h);
      roiCtx.fillStyle = 'rgba(255,140,140,.05)'; roiCtx.fill();
      roiCtx.strokeStyle = 'rgba(255,150,150,.70)'; roiCtx.lineWidth = 2.0;
      roiCtx.setLineDash([3, 4]); roiCtx.stroke(); roiCtx.setLineDash([]);
      // 四条竖直棱
      for (let i = 0; i < 4; i++)
        roiLine(vol.ground[i], vol.top[i], w, h, 'rgba(255,150,150,.50)', 1.8, [3, 3]);
      roiCtx.font = '13.5px "Segoe UI",sans-serif'; roiCtx.textBaseline = 'bottom';
      roiCtx.fillStyle = 'rgba(255,150,150,.95)';
      roiCtx.fillText('场地', vol.ground[0][0] * w + 4, vol.ground[0][1] * h - 3);
      roiCtx.fillStyle = 'rgba(255,160,160,.95)';
      const mid = [(vol.ground[0][0] + vol.top[0][0]) / 2, (vol.ground[0][1] + vol.top[0][1]) / 2];
      roiCtx.fillText('2.1 m', mid[0] * w + 4, mid[1] * h);
    }
  }
  courtData.lines.forEach((l, i) => {
    const selected = (i === courtSel);
    const color = COURT_COLORS[l.type] || 'rgba(255,255,255,.8)';
    const width = selected ? 5 : 2.8;
    const dash = null;
    let a = l.p1, b = l.p2;
    if (z){
      if (l.type === 'left'){ a = z.court[3]; b = z.court[0]; }
      else if (l.type === 'right'){ a = z.court[1]; b = z.court[2]; }
      else if (l.type === 'near'){ a = z.court[0]; b = z.court[1]; }
      else if (l.type === 'far'){ a = z.court[3]; b = z.court[2]; }
      else if (l.type === 'net'){ a = z.netL; b = z.netR; }
    }
    if (np){
      if (l.type === 'net'){ a = np.bl; b = np.br; }
      else if (l.type === 'net_band'){ a = np.tl; b = np.tr; }
      else if (l.type === 'post_l'){ a = np.bl; b = np.tl; }
      else if (l.type === 'post_r'){ a = np.br; b = np.tr; }
    }
    roiLine(a, b, w, h, color, width, dash);
    // 文字平行于标线：横向线自左至右，纵向线自上至下
    let ang = Math.atan2((b[1] - a[1]) * h, (b[0] - a[0]) * w);
    if (Math.abs(Math.cos(ang)) >= Math.abs(Math.sin(ang))){
      if (Math.cos(ang) < 0) ang += Math.PI;
    } else {
      if (Math.sin(ang) < 0) ang += Math.PI;
    }
    while (ang > Math.PI) ang -= Math.PI * 2;
    while (ang < -Math.PI) ang += Math.PI * 2;
    const nx = -Math.sin(ang), ny = Math.cos(ang);
    const mx = (a[0] + b[0]) / 2 * w + nx * 12;
    const my = (a[1] + b[1]) / 2 * h + ny * 12;
    roiCtx.save();
    roiCtx.translate(mx, my);
    roiCtx.rotate(ang);
    roiCtx.font = '14px "Segoe UI",sans-serif';
    roiCtx.textAlign = 'center';
    roiCtx.textBaseline = 'middle';
    roiCtx.fillStyle = color;
    roiCtx.fillText(COURT_TYPE_NAMES[l.type] || l.type, 0, 0);
    roiCtx.restore();
    if (courtEdit){
      [l.p1, l.p2].forEach((p, e) => {
        const on = selected && (courtSelEnd === null || courtSelEnd === e);
        roiCtx.beginPath();
        roiCtx.arc(p[0] * w, p[1] * h, on ? 9 : 6, 0, Math.PI * 2);
        roiCtx.fillStyle = on ? 'rgba(255,225,80,.98)' : 'rgba(255,255,255,.88)';
        roiCtx.fill();
        roiCtx.strokeStyle = 'rgba(0,0,0,.75)'; roiCtx.lineWidth = 1.5; roiCtx.stroke();
      });
    }
  });
  if (!z && courtEdit){
    roiCtx.font = '14px "Segoe UI",sans-serif'; roiCtx.textBaseline = 'top';
    roiCtx.fillStyle = 'rgba(255,120,120,.95)';
    roiCtx.fillText('右键线设类别：左边线/右边线/球网投影/网带/左右立柱/近底线/远底线', 10, 10);
  }
}
function drawLoupe(clientX, clientY){
  if (!courtEdit || !roiVisible() || !video.videoWidth){ loupeCv.style.display = 'none'; return; }
  const r = video.getBoundingClientRect();
  const x = clientX - r.left, y = clientY - r.top;
  if (x < 0 || y < 0 || x > r.width || y > r.height){
    loupeCv.style.display = 'none'; return;
  }
  const size = 190;
  const vw = video.videoWidth, vh = video.videoHeight;
  const vx = x / r.width * vw, vy = y / r.height * vh;
  const sw = Math.max(24, Math.min(vw, vh, vw * 0.025)), sh = sw;
  const sx = Math.max(0, Math.min(vw - sw, vx - sw / 2));
  const sy = Math.max(0, Math.min(vh - sh, vy - sh / 2));
  const dpr = window.devicePixelRatio || 1;
  loupeCv.width = Math.round(size * dpr); loupeCv.height = Math.round(size * dpr);
  loupeCv.style.width = size + 'px'; loupeCv.style.height = size + 'px';
  loupeCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  loupeCtx.drawImage(video, sx, sy, sw, sh, 0, 0, size, size);
  const scale = size / sw;
  courtData.lines.forEach(l => {
    const a = [(l.p1[0] * vw - sx) * scale, (l.p1[1] * vh - sy) * scale];
    const b = [(l.p2[0] * vw - sx) * scale, (l.p2[1] * vh - sy) * scale];
    loupeCtx.strokeStyle = COURT_COLORS[l.type] || 'rgba(255,255,255,.8)';
    loupeCtx.lineWidth = l.type === 'net' ? 2.2 : 1.8;
    loupeCtx.beginPath(); loupeCtx.moveTo(a[0], a[1]); loupeCtx.lineTo(b[0], b[1]); loupeCtx.stroke();
    [a, b].forEach(p => {
      loupeCtx.beginPath(); loupeCtx.arc(p[0], p[1], 3.6, 0, Math.PI * 2);
      loupeCtx.fillStyle = 'rgba(255,255,255,.9)'; loupeCtx.fill();
    });
  });
  const cx = (vx - sx) * scale, cy = (vy - sy) * scale;
  loupeCtx.strokeStyle = 'rgba(255,255,255,.9)'; loupeCtx.lineWidth = 1;
  loupeCtx.beginPath();
  loupeCtx.moveTo(cx - 8, cy); loupeCtx.lineTo(cx + 8, cy);
  loupeCtx.moveTo(cx, cy - 8); loupeCtx.lineTo(cx, cy + 8);
  loupeCtx.stroke();
  loupeCtx.font = '12px "Segoe UI",sans-serif';
  loupeCtx.fillStyle = 'rgba(255,255,255,.8)';
  loupeCtx.fillText(Math.round(size / sw * 100) / 100 + '×', 6, size - 7);
  const s = $('stage').getBoundingClientRect();
  let lx = clientX - s.left + 18, ly = clientY - s.top + 18;
  if (lx + size > s.width) lx = clientX - s.left - size - 18;
  if (ly + size > s.height) ly = clientY - s.top - size - 18;
  loupeCv.style.left = Math.max(0, lx) + 'px';
  loupeCv.style.top = Math.max(0, ly) + 'px';
  loupeCv.style.display = 'block';
}
function courtInfoText(){  if (courtSel < 0 || !courtData.lines[courtSel]){
    $('courtInfo').textContent = '';
    return;
  }
  const l = courtData.lines[courtSel];
  let s = (COURT_TYPE_NAMES[l.type] || l.type) + ' #' + (courtSel + 1);
  if (courtSelEnd !== null){
    const p = courtSelEnd ? l.p2 : l.p1;
    s += ' 端点' + (courtSelEnd + 1) + '：x ' + (p[0] * 100).toFixed(1) +
         '%  y ' + (p[1] * 100).toFixed(1) + '%';
  } else {
    s += '（整条线）';
  }
  $('courtInfo').textContent = s;
}
function saveCourtSoon(){
  clearTimeout(courtSaveT);
  courtSaveT = setTimeout(() => {
    if (!D.path) return;
    fetch('/api/state', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({path: D.path, court: {lines: courtData.lines, net_px: courtData.netPx}})}).catch(() => {});
  }, 350);
}
function setCourtEdit(on){
  courtEdit = !!on;
  document.body.classList.toggle('court-edit', courtEdit);
  $('courtEditBtn').textContent = courtEdit ? '完成' : '编辑';
  $('courtEditBtn').classList.toggle('on', courtEdit);
  roiCv.style.pointerEvents = courtEdit ? 'auto' : 'none';
  roiCv.style.cursor = courtEdit ? 'move' : 'default';
  if (!courtEdit) loupeCv.style.display = 'none';
  courtInfoText();
  roiLayout();
}
function courtPointFromEvent(e){
  const r = roiCv.getBoundingClientRect();
  return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
          Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
}
function clampPt(p){
  return [Math.min(1, Math.max(0, p[0])), Math.min(1, Math.max(0, p[1]))];
}
function distToSeg(px, py, l, w, h){
  const x1 = l.p1[0] * w, y1 = l.p1[1] * h, x2 = l.p2[0] * w, y2 = l.p2[1] * h;
  const dx = x2 - x1, dy = y2 - y1;
  const den = dx * dx + dy * dy || 1;
  const t = Math.min(1, Math.max(0, ((px - x1) * dx + (py - y1) * dy) / den));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}
function nearestEndpoint(px, py, r){
  let best = null, bd = 26;
  courtData.lines.forEach((l, i) => {
    [l.p1, l.p2].forEach((p, e) => {
      const d = Math.hypot((p[0] * r.width) - px, (p[1] * r.height) - py);
      if (d < bd){ bd = d; best = {i, e}; }
    });
  });
  return best;
}
function nearestLine(px, py, r){
  let best = null, bd = 18;
  courtData.lines.forEach((l, i) => {
    const d = distToSeg(px, py, l, r.width, r.height);
    if (d < bd){ bd = d; best = i; }
  });
  return best;
}
roiCv.addEventListener('pointerdown', e => {
  if (!courtEdit) return;
  drawLoupe(e.clientX, e.clientY);
  const r = roiCv.getBoundingClientRect();
  const px = e.clientX - r.left, py = e.clientY - r.top;
  const [x, y] = courtPointFromEvent(e);
  const ep = nearestEndpoint(px, py, r);
  if (ep){
    courtSel = ep.i; courtSelEnd = ep.e;
    courtDrag = {i: ep.i, e: ep.e};
  } else {
    const ln = nearestLine(px, py, r);
    if (ln == null){ courtSel = -1; courtSelEnd = null; courtDrag = null;
                     courtInfoText(); roiDraw(r.width, r.height); return; }
    courtSel = ln; courtSelEnd = null;
    const l = courtData.lines[ln];
    courtDrag = {i: ln, whole: true, start: [x, y],
                 orig: {p1: [...l.p1], p2: [...l.p2]}};
  }
  try { roiCv.setPointerCapture(e.pointerId); } catch(_){}
  courtInfoText(); roiDraw(r.width, r.height);
  e.preventDefault();
});
roiCv.addEventListener('pointermove', e => {
  if (!courtEdit) return;
  drawLoupe(e.clientX, e.clientY);
  if (!courtDrag) return;
  const r = roiCv.getBoundingClientRect();
  const p = courtPointFromEvent(e);
  const l = courtData.lines[courtDrag.i];
  if (!l) return;
  if (courtDrag.whole){
    const o = courtDrag.orig, s = courtDrag.start;
    const dx = p[0] - s[0], dy = p[1] - s[1];
    const cp = clipSegNorm([o.p1[0] + dx, o.p1[1] + dy],
                           [o.p2[0] + dx, o.p2[1] + dy]);
    if (cp){ l.p1 = cp[0]; l.p2 = cp[1]; }
  } else {
    const q = clampPt(p);
    if (courtDrag.e === 0) l.p1 = q; else l.p2 = q;
  }
  courtInfoText(); roiDraw(r.width, r.height); saveCourtSoon();
});
roiCv.addEventListener('pointerup', e => {
  if (!courtDrag) return;
  courtDrag = null;
  try { roiCv.releasePointerCapture(e.pointerId); } catch(_){}
  saveCourtSoon();
});
roiCv.addEventListener('pointerleave', () => { loupeCv.style.display = 'none'; });
function openCourtTypeMenu(x, y, idx){
  const m = $('menu');
  m.innerHTML = '';
  const add = (text, fn, head) => {
    const d = document.createElement('div');
    d.textContent = text;
    if (head) d.className = 'head';
    else d.onclick = ev => { ev.stopPropagation(); m.style.display = 'none'; fn(); };
    m.appendChild(d);
  };
  add('线的类别', null, true);
  for (const t of COURT_TYPES){
    add(COURT_TYPE_NAMES[t], () => {
      const chosen = courtData.lines[idx];
      if (!chosen) return;
      chosen.type = t;
      // 同一类别只保留一条：把线指定成「左边线」时，旧的左边线退回默认线
      courtData.lines.forEach((q, qi) => {
        if (qi !== idx && q.type === t) q.type = 'unknown';
      });
      courtData.lines = courtData.lines.filter(q => COURT_TYPES.includes(q.type));
      const missing = COURT_TYPES.filter(tp => !courtData.lines.some(q => q.type === tp));
      for (const tp of missing){
        const d = COURT_DEFAULT.lines.find(q => q.type === tp);
        if (d) courtData.lines.push({p1: [...d.p1], p2: [...d.p2], type: tp});
      }
      courtSel = courtData.lines.indexOf(chosen);
      courtSelEnd = null;
      courtInfoText(); roiLayout(); saveCourtSoon();
    });
  }
  m.style.display = 'block';
  const rect = m.getBoundingClientRect();
  m.style.left = Math.min(x, window.innerWidth - rect.width - 8) + 'px';
  m.style.top = Math.min(y, window.innerHeight - rect.height - 8) + 'px';
}
roiCv.addEventListener('contextmenu', e => {
  if (!courtEdit) return;
  const r = roiCv.getBoundingClientRect();
  const ln = nearestLine(e.clientX - r.left, e.clientY - r.top, r);
  if (ln == null) return;
  e.preventDefault(); e.stopPropagation();
  courtSel = ln; courtSelEnd = null; courtInfoText(); roiDraw(r.width, r.height);
  openCourtTypeMenu(e.clientX, e.clientY, ln);
});
async function detectCourtLines(){
  if (!D.path) return toast('先打开视频');
  toast('正在检测场内白色长线…', 60000);
  try{
    const r = await fetch('/api/court/detect', {method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({path: D.path, time: video.currentTime || 0})});
    const j = await r.json();
    if (!r.ok || j.error) return toast('检测失败：' + (j.error || ''));
    courtData = normCourt(j);
    courtSel = -1; courtSelEnd = null;
    courtInfoText(); roiLayout(); saveCourtSoon();
    toast('检测到 ' + courtData.lines.length + ' 条线；右键线可改类别');
  }catch(e){ toast('检测失败：' + e.message); }
}
$('roiChk').onchange = roiLayout;
/* 记住「显示球场」「人员调试」勾选，缺省不勾选 */
const _csc = $('courtShowChk');
if (_csc){
  _csc.checked = localStorage.getItem('tl.courtShow') === '1';
  _csc.onchange = () => {
    try{ localStorage.setItem('tl.courtShow', _csc.checked ? '1' : '0'); }catch(_){}
    roiLayout();
  };
}
// debug 叠加层各自独立：人形检测 / 地面活动（帧差）/ 地面活动（位移）/ 5 种姿态实验
const POSE_META = [
  // lane：时间轴左侧标签（PADL=78px 宽，写全称会被裁掉，所以只用短名）
  {key: 'ylp640', label: '人形YLP640', lane: 'YLP640', short: '640', color: '#ff9f43'},
  {key: 'ylp640_320', label: '人形YLP640+YLP320', lane: '+YLP320', short: '320', color: '#22d3ee'},
  {key: 'ylp640_256', label: '人形YLP640+YLP256', lane: '+YLP256', short: '256', color: '#60a5fa'},
];
const DBG = { diff: false, flow: false, vhit: false, pose: [false, false, false] };
function dbgAny(){ return DBG.diff || DBG.flow || DBG.pose.some(Boolean); }
function saveDbg(){
  try{ localStorage.setItem('tl.dbg', JSON.stringify(DBG)); }catch(_){}
}
function applyPeopleAlgo(){
  if (!dbgAny()){ dbgCv.style.display = 'none'; return; }
  dbgLayout();
  if (DBG.diff || DBG.flow) loadGround();
  if (DBG.pose.some(Boolean)) ensurePoseExp();
  drawPeople();
}
for (const [key, id] of [['diff', 'dbgDiffChk'], ['flow', 'dbgFlowChk']]){
  const el = $(id);
  if (!el) continue;
  try{
    const o = JSON.parse(localStorage.getItem('tl.dbg') || '{}');
    DBG[key] = !!o[key];
  }catch(_){}
  el.checked = DBG[key];
  el.onchange = () => {
    DBG[key] = el.checked;
    saveDbg();
    applyPeopleAlgo();
  };
}
for (let i = 0; i < 3; i++){
  const el = $('dbgPose' + i);
  if (!el) continue;
  try{
    const o = JSON.parse(localStorage.getItem('tl.dbg') || '{}');
    DBG.pose[i] = !!(o.pose && o.pose[i]);
  }catch(_){}
  el.checked = DBG.pose[i];
  el.onchange = () => {
    DBG.pose[i] = el.checked;
    saveDbg();
    if (el.checked) ensurePoseExp();
    applyPeopleAlgo();
  };
}
if (dbgAny()) applyPeopleAlgo();
/* 「只算人形」：只重算框 + 骨架，跳过音频与地面活动，进度显示在 debug 面板。 */
let peopleScanTimer = null;
async function peopleScanPoll(){
  if (!D.path) return;
  try{
    const j = await (await fetch('/api/people/rescan/status?path=' +
      encodeURIComponent(D.path))).json();
    if (j.running){
      $('peopleProg').textContent = Math.round((j.progress || 0) * 100) + '%';
      $('peopleStopBtn').style.display = '';
      peopleScanTimer = setTimeout(peopleScanPoll, 1000);
      return;
    }
    peopleScanTimer = null;
    $('peopleStopBtn').style.display = 'none';
    $('peopleProg').textContent = j.error ? ('失败：' + j.error) : '完成';
    if (!j.error){ loadGround(); draw(); }
    setTimeout(() => { if (!peopleScanTimer) $('peopleProg').textContent = ''; }, 6000);
  }catch(e){
    peopleScanTimer = setTimeout(peopleScanPoll, 2000);
  }
}
$('peopleRescanBtn').onclick = async () => {
  if (!D.path) return toast('先打开视频');
  if (peopleScanTimer) return toast('人形重算已经在跑');
  try{
    const r = await fetch('/api/people/rescan', {method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path: D.path})});
    const j = await r.json();
    if (!r.ok || j.error) return toast(j.error || '启动失败');
    $('peopleProg').textContent = '0%';
    $('peopleStopBtn').style.display = '';
    toast('开始只重算人形检测');
    peopleScanPoll();
  }catch(e){ toast('启动失败：' + e.message); }
};
$('peopleStopBtn').onclick = async () => {
  try{
    await fetch('/api/people/rescan/stop', {method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path: D.path})});
    toast('已停止人形重算');
  }catch(e){}
};
/* 骨架平滑窗口：记住选择，改完立即重绘 debug 叠加层 */
(function(){
  const sel = $('kptSmoothSel');
  const saved = localStorage.getItem('tl.kptSmooth');
  if (saved != null) sel.value = saved;
  sel.onchange = () => {
    localStorage.setItem('tl.kptSmooth', sel.value);
    if (dbgAny()) drawPeople();
  };
})();
// 叠加层跟随视频逐帧刷新：data 是服务端 10 Hz，但重绘按屏幕帧率走，
// 每一帧都显示热区；暂停时也保持最后一帧的热区，避免闪烁。
(function dbgFrameLoop(){
  if (dbgAny() && !video.seeking) drawPeople();
  requestAnimationFrame(dbgFrameLoop);
})();
// 场地线改为纯手工标定（自动检测已移除）
$('courtEditBtn').onclick = () => setCourtEdit(!courtEdit);
video.addEventListener('loadedmetadata', () => {
  peopleData = []; D.gscore = null;
  loadGround();
  roiLayout(); refreshPeople(true);
});
video.addEventListener('seeked', () => refreshPeople(true));
video.addEventListener('timeupdate', () => refreshPeople(false));
window.addEventListener('resize', roiLayout);
document.addEventListener('fullscreenchange', () => setTimeout(roiLayout, 120));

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

// 视频区点击：左键播放/暂停。人标全部改为快捷键 + 时间轴「人标」轨道菜单，
// 画面里不再有任何标注语义。
$('stage').addEventListener('mousedown', e => {
  if (courtEdit) return;
  if (e.target.closest('#videobar') || e.target.closest('button')) return;
  if (e.button === 0){
    e.preventDefault();
    togglePlay();
  }
});
$('stage').addEventListener('contextmenu', e => e.preventDefault());

/* ---------- 方向键导航 ----------
   「当前列表」只由四种播放动作确定（见 README）：
   1) 播放窗口的播放键 + 未勾「回合」 → 整片一条；
   2) 播放窗口的播放键 + 勾了（长）回合 → 全部（长）回合，按时间排序；
   3) 回合列表下方「播放」 → 列表全部；有勾选时只含勾选的回合，顺序同列表；
   4) 点某个回合条目 → 只有这一条。
   暂停、改速度、调音量、拖动进度条都不会改变当前列表。

   左右键 = 当前进度前后跳 5s×当前播放速度；跳出当前视频时，剩余步长带到
   当前列表的上/下一个视频；列表到头/到尾则提示并循环整个列表。
   Shift+左右 = 直接切换到当前列表的上/下一个视频。 */
const NAV_STEP = 5;   // 基础步长（秒），实际乘以当前播放速度
/* 方向键步长用的「有效速度」：
   0.25× → 一步 5×0.25 = 1.25 s；
   1fps 模式下视频元素的 playbackRate 是 1（视频停着、每秒推一帧），
   真正的时间流速是 1/fps，所以按 1 帧/秒算 → 一步 5 帧（30fps 约 0.167 s）。 */
function navRate(){
  if (D.fpsMode) return 1 / Math.max(1, D.fps || 30);
  return video.playbackRate || 1;
}

/* 当前视频在列表中的下标：优先播放头所在的那条，找不到沿用上次的下标 */
function listIndexOfTime(list, t, hint){
  if (!list || !list.length) return -1;
  const i = list.findIndex(g => t >= g.start - 0.05 && t <= g.end + 0.05);
  if (i >= 0) return i;
  if (hint >= 0 && hint < list.length) return hint;
  let best = 0, bd = Infinity;
  list.forEach((g, k) => {
    const d = t < g.start ? g.start - t : (t > g.end ? t - g.end : 0);
    if (d < bd){ bd = d; best = k; }
  });
  return best;
}
/* 当前视频（整片模式下是 _whole 伪回合） */
function curItem(){
  const list = D.curList;
  if (!list || !list.length) return null;
  D.curI = listIndexOfTime(list, video.currentTime || 0, D.curI);
  return list[D.curI] || null;
}
function isWholeItem(g){ return !!(g && g._whole); }
function curRallyKey(){
  const g = curItem();
  return g && !isWholeItem(g) ? rallyKey(g) : null;
}

/* 切到当前列表的第 i 条。列表播放时继续用条目结束时间做自动暂停/续播 */
function activateListItem(i, t){
  const list = D.curList, g = list && list[i];
  if (!g) return;
  D.curI = i;
  if (D.batch && D.batch.list === list) D.batch.i = i;
  D.playingKey = isWholeItem(g) ? null : rallyKey(g);
  D.playTo = (D.curKind === 'list' && !isWholeItem(g))
    ? Math.min(D.duration, g.end) : null;
  video.currentTime = Math.max(0, Math.min(D.duration || g.end, t));
  if (D.duration && (t < D.view0 || t > D.view0 + D.span))
    D.view0 = Math.max(0, Math.min(Math.max(0, D.duration - D.span), t - D.span * 0.3));
  D.viewAuto = true;
  markPlayingRow(); draw(); saveCurState();
}

function stepInList(dir){
  const list = D.curList;
  if (!list || !list.length){
    // 还没通过四种方式建立当前列表：按整片简单前后跳
    const t = (video.currentTime || 0) + dir * NAV_STEP * navRate();
    video.currentTime = Math.max(0, Math.min(D.duration || 0, t));
    D.viewAuto = true; markPlayingRow(); draw();
    return;
  }
  const step = NAV_STEP * navRate();
  const t = video.currentTime || 0;
  const i = listIndexOfTime(list, t, D.curI);
  let delta = step, guard = 0, wrapped = false;

  if (dir > 0){
    const cur = list[i];
    // 当前视频里还剩多少时间可走；走完把剩余步长带到下一个视频
    // （若播放头落在回合前的空档里，从回合头开始算起）
    const from = Math.max(t, cur.start);
    const rem = Math.max(0, cur.end - from);
    if (delta <= rem + 1e-6){ activateListItem(i, from + delta); return; }
    delta -= rem;
    let j = i;
    while (++guard <= list.length + 1){
      j++;
      if (j >= list.length){ j = 0; wrapped = true; }
      const g = list[j], d = Math.max(0, g.end - g.start);
      if (delta <= d + 1e-6){
        activateListItem(j, g.start + delta);
        if (wrapped) toast('已到列表末尾，循环到开头', 1200);
        return;
      }
      delta -= d;
    }
  } else {
    const cur = list[i];
    const from = Math.min(t, cur.end);
    const rem = Math.max(0, from - cur.start);
    if (delta <= rem + 1e-6){ activateListItem(i, from - delta); return; }
    delta -= rem;
    let j = i;
    while (++guard <= list.length + 1){
      j--;
      if (j < 0){ j = list.length - 1; wrapped = true; }
      const g = list[j], d = Math.max(0, g.end - g.start);
      if (delta <= d + 1e-6){
        activateListItem(j, g.end - delta);
        if (wrapped) toast('已到列表开头，循环到末尾', 1200);
        return;
      }
      delta -= d;
    }
  }
}

/* Shift+左右 / 播放条的上一个·下一个按钮：直接切到上/下一个视频 */
function switchVideo(dir){
  if (!D.path) return;
  const list = D.curList;
  if (!list || !list.length) return toast('还没有当前列表：先播放', 1400);
  const i = listIndexOfTime(list, video.currentTime || 0, D.curI);
  let j = i + dir, wrapped = false;
  if (j < 0){ j = list.length - 1; wrapped = true; }
  if (j >= list.length){ j = 0; wrapped = true; }
  const g = list[j];
  activateListItem(j, g.start);
  if (wrapped) toast(dir > 0 ? '已到列表末尾，循环到开头' : '已到列表开头，循环到末尾', 1300);
  else toast((dir > 0 ? '下一个' : '上一个') + ' @ ' + fmt(g.start), 900);
}

function navStep(dir){
  if (!D.path) return;
  stepInList(dir);
}

/* 快捷键归播放窗口所有：即使焦点落在复选框/按钮/滑块上，
   空格、方向键、+-、人标 1-6 也只作用于视频，不让控件自己响应 */
document.addEventListener('keydown', e => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;   // 保留浏览器快捷键（如 Ctrl +/- 缩放）
  if (e.key === 'f' || e.key === 'F'){ e.preventDefault(); toggleFullscreen(); return; }
  if (!D.path) return;
  if (e.code === 'Space'){ e.preventDefault(); togglePlay(); return; }
  if (e.key === 'ArrowLeft'){
    e.preventDefault(); if (e.shiftKey) switchVideo(-1); else navStep(-1); return;
  }
  if (e.key === 'ArrowRight'){
    e.preventDefault(); if (e.shiftKey) switchVideo(1); else navStep(1); return;
  }
  if (e.key === 'ArrowUp'){ e.preventDefault(); stepVolume(1); return; }
  if (e.key === 'ArrowDown'){ e.preventDefault(); stepVolume(-1); return; }
  if (e.key === '+' || e.key === '=' || e.code === 'NumpadAdd'){ e.preventDefault(); stepRate(1); return; }
  if (e.key === '-' || e.key === '_' || e.code === 'NumpadSubtract'){ e.preventDefault(); stepRate(-1); return; }
  const evType = MAN_KEY_MAP[e.key];
  if (evType && D.showMan){ e.preventDefault(); markManAt(video.currentTime || 0, evType); return; }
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
   「人标」checkbox 勾选后启用：
   · 快捷键 1-8 在播放头处标注八类事件
   · 时间轴最上方的「人标」轨道显示三角形，点击可增改删
   发球=回合起，死球=回合止，两者配对得到回合；击球/邻场击球只做记录；
   练球开始/结束配对成练球区间（灰色背景），期间不采纳机标回合。 */
const MAN_EVENT_TYPES = {
  serve_silent:  {label:'无声发球', color:'#66bb6a', hollow:true,  key:'1', role:'serve'},
  serve_audible: {label:'有声发球', color:'#66bb6a', hollow:false, key:'2', role:'serve'},
  hit_silent:    {label:'无声击球', color:'#ef5350', hollow:true,  key:'3', role:'hit'},
  hit_audible:   {label:'有声击球', color:'#ef5350', hollow:false, key:'4', role:'hit'},
  opponent:      {label:'邻场击球', color:'#9aa4b2', hollow:false, key:'5', role:'neg'},
  dead:          {label:'死球',     color:'#66bb6a', hollow:true,  key:'6', role:'dead'},
  practice_start:{label:'练球开始', color:'#8794a3', hollow:true,  key:'7', role:'practice_start'},
  practice_end:  {label:'练球结束', color:'#8794a3', hollow:true,  key:'8', role:'practice_end'}
};
const MAN_EVENT_ORDER = ['serve_silent','serve_audible','hit_silent','hit_audible','opponent','dead',
                         'practice_start','practice_end'];
const MAN_KEY_MAP = {};
for (const k of MAN_EVENT_ORDER) MAN_KEY_MAP[MAN_EVENT_TYPES[k].key] = k;

function setManMode(on){
  D.showMan = !!on;
  const cb = $('manMode'), wrap = $('manModeWrap');
  if (cb) cb.checked = D.showMan;
  if (wrap) wrap.classList.toggle('on', D.showMan);
  fitCanvas();                  // 人标轨道出现/消失会改变画布高度（频谱贴底）
}
$('manMode').onchange = e => {
  if (e.target.checked && !D.path){ e.target.checked = false; return toast('先打开视频'); }
  try{ localStorage.setItem('tl.manMode', e.target.checked ? '1' : '0'); }catch(_){}
  setManMode(e.target.checked);
};

/* 统一事件 → 派生的回合 / 击球（列表、跳过、导出等仍按老字段工作） */
function normManEvents(list){
  return (list || [])
    .filter(e => e && MAN_EVENT_TYPES[e.type] && isFinite(Number(e.t)))
    .map(e => ({t: +Number(e.t).toFixed(2), type: e.type}))
    .sort((a, b) => a.t - b.t);
}
function syncManDerived(){
  D.manEvents = normManEvents(D.manEvents);
  const mh = [], aud = [], neg = [];
  const rounds = [];
  const practice = [];
  let open = null, pOpen = null;
  for (const e of D.manEvents){
    const role = MAN_EVENT_TYPES[e.type].role;
    if (role === 'hit' || role === 'serve'){
      // 发球本身也是一拍：计入击球数，保证列表拍数 / 统计口径与旧数据一致
      mh.push(e.t);
      if (e.type === 'hit_audible' || e.type === 'serve_audible') aud.push(e.t);
    } else if (role === 'neg'){
      neg.push(e.t);
    }
    if (role === 'serve'){
      if (open != null && e.t > open + 0.1) rounds.push([open, e.t]);
      open = e.t;
    } else if (role === 'dead'){
      if (open != null && e.t > open + 0.1){ rounds.push([open, e.t]); open = null; }
    } else if (role === 'practice_start'){
      // 练球区间：开始 → 结束；重复的开始视为上一段结束
      if (pOpen != null && e.t > pOpen + 0.1) practice.push([pOpen, e.t]);
      pOpen = e.t;
    } else if (role === 'practice_end'){
      if (pOpen != null && e.t > pOpen + 0.1){ practice.push([pOpen, e.t]); pOpen = null; }
    }
  }
  if (pOpen != null) practice.push([pOpen, D.duration || pOpen]);   // 只有开始没结束：算到片尾
  D.mhits = mh; D.audhits = aud; D.nhits = neg;
  D.practice = practice;
  D.manual = rounds.sort((a, b) => a[0] - b[0]);
}

/* 在指定时间标注事件：同位置再按同一个键=撤销，按不同类型的键=改类型 */
function markManAt(t0, type){
  if (!D.path) return toast('先打开视频');
  const t = +Math.max(0, Math.min(D.duration || t0, t0)).toFixed(2);
  let near = -1, nd = 0.2;
  D.manEvents.forEach((e, i) => {
    const d = Math.abs(e.t - t);
    if (d < nd){ nd = d; near = i; }
  });
  if (near >= 0){
    const old = D.manEvents[near];
    if (old.type === type){
      D.manEvents.splice(near, 1);
      syncManDerived(); saveManual(); renderManInfo(); renderList(); draw();
      toast('已撤销 ' + MAN_EVENT_TYPES[type].label + ' @ ' + fmt(old.t), 1200);
      return;
    }
    D.manEvents[near].type = type;
    syncManDerived(); saveManual(); renderManInfo(); renderList(); draw();
    toast('已改为 ' + MAN_EVENT_TYPES[type].label + ' @ ' + fmt(t), 1200);
    return;
  }
  D.manEvents.push({t, type});
  syncManDerived(); saveManual(); renderManInfo(); renderList(); draw();
  toast('已标注 ' + MAN_EVENT_TYPES[type].label + ' @ ' + fmt(t), 1100);
}

/* 人标清除：只动人标数据，机标结果不受影响；清空前确认一次 */
$('clearManBtn').onclick = () => {
  if (!D.path) return toast('先打开视频');
  const n = D.manEvents.length + D.lands.length + D.vhits.length +
            D.shoeC.length + D.shoeB.length + D.foot.length;
  if (!n) return toast('没有要清除的人标数据');
  if (!confirm('确定清除所有人标数据（发球/击球/邻场击球/死球/练球/球落/球鞋/脚步/击球画人标）？此操作不可恢复。')) return;
  D.manEvents = []; D.manual = []; D.mhits = []; D.audhits = []; D.nhits = []; D.practice = [];
  D.lands = []; D.vhits = []; D.shoeC = []; D.shoeB = []; D.foot = [];
  renderManInfo(); renderList(); draw();
  saveManual(['manual', 'hits', 'neg_hits', 'hits_audible', 'landings', 'vhit_manual',
              'shoe_cont', 'shoe_burst', 'footstep', 'man_events']);
  toast('已清除所有人标数据');
};

function manEventsFromLegacy(manual, hits, audhits, neg){
  const out = [];
  const add = (t, type) => {
    const v = Number(t);
    if (isFinite(v)) out.push({t: +v.toFixed(2), type});
  };
  const aud = (audhits || []).map(Number).filter(isFinite);
  const nearAud = t => aud.some(u => Math.abs(u - t) < 0.3);
  const starts = (manual || []).map(r => Number(r[0]));
  const isStart = t => starts.some(s => Math.abs(s - t) < 0.3);
  for (const [a, b] of (manual || [])){
    add(a, nearAud(Number(a)) ? 'serve_audible' : 'serve_silent');
    add(b, 'dead');
  }
  for (const t0 of (hits || [])){
    const t = Number(t0);
    if (!isFinite(t) || isStart(t) || nearAud(t)) continue;
    add(t, 'hit_silent');
  }
  for (const t of aud){
    if (isStart(t)) continue;
    add(t, 'hit_audible');
  }
  for (const t of (neg || [])) add(t, 'opponent');
  return out.sort((a, b) => a.t - b.t);
}

function renderManInfo(){
  const parts = [D.manual.length + ' 回合', D.mhits.length + ' 拍'];
  if (D.audhits.length) parts.push('有声 ' + D.audhits.length);
  if (D.nhits.length) parts.push('邻场 ' + D.nhits.length);
  if (D.practice.length) parts.push('练球 ' + D.practice.length + ' 段');
  parts.push('标注 ' + D.manEvents.length + ' 个');
  const el = $('manInfo'); if (el) el.textContent = parts.join(' · ');
}
function renderDetMemo(){
  const el = $('detMemo');
  if (!el) return;
  if (D.det && D.det.running) return;
  const parts = [];
  const pct = Math.round((D.covered || 0) * 100);
  if (pct > 0) parts.push('机标覆盖 ' + pct + '%');
  if (D.gaps && D.gaps.length) parts.push('还差 ' + D.gaps.length + ' 段');
  parts.push('累计 ' + D.auto.length + ' 个回合');
  if (pct >= 100 && D.duration > 0) parts.push('（整片已完成）');
  el.textContent = parts.join('，');
}
function saveManual(forceKeys){
  // forceKeys：需要豁免「骤降保护」的类别（数组，如 ['landings']）。
  // 清空某一类时只豁免那一类，免得标签页一旧就连别的标注一起覆盖回去。
  if (!D.path) return;
  // 三个鞋声/脚步轨道先存一份到浏览器：后端还没重启时也能跨刷新保留
  try{
    localStorage.setItem('tn_marks:' + D.path, JSON.stringify(
      {shoe_cont: D.shoeC, shoe_burst: D.shoeB, footstep: D.foot}));
  }catch(e){}
  fetch('/api/manual', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({path: D.path,
                           manual: D.manual, hits: D.mhits, neg_hits: D.nhits,
                           landings: D.lands, hits_audible: D.audhits,
                           man_events: D.manEvents,
                           shoe_cont: D.shoeC, shoe_burst: D.shoeB, footstep: D.foot,
                           vhit_manual: D.vhits,
                           force_keys: forceKeys || []})}).catch(() => {});
}

/* ---------- 标记击球 ---------- */
const hitTime = h => (typeof h === 'number' ? h : (Array.isArray(h) ? h[0] : (h && h.t)));
function normHits(list){
  return (list || []).map(hitTime).filter(v => typeof v === 'number' && isFinite(v))
    .sort((a, b) => a - b);
}
/* 机标击球（声音）的原始 [时间, 强度]：信心和合并轨都要用强度，不能只留时间 */
function normHitScores(list){
  return (list || []).map(h => Array.isArray(h)
      ? [Number(h[0]), Number(h[1])] : [Number(h), 1])
    .filter(x => isFinite(x[0]) && isFinite(x[1])).sort((a, b) => a[0] - b[0]);
}

/* ---------- 击球置信度：声音 / 画面 / 综合 ----------
   参数来自 _combo_final.py 在 annot.mp4 0-170 s「人标所有击球」上的拟合：
   · 声音信心 = logistic(强度 s, 附近 3s 事件密度)
   · 画面信心 = logistic(峰分, 峰前后 2s 高分占比, 附近 3s 事件密度)
   · 总信心   = 逻辑回归融合 [logit(声音信心), 有声音, logit(画面信心), 有画面]
   换视频若录音电平/机位差异很大，重跑脚本更新这几组常数即可。 */
const HIT_CAL = {
  audio: {mu: [27.0179, 3.1630], sd: [10.1071, 1.8920], w: [0.9190, 0.3530], b: 2.5430},
  video: {mu: [0.6292, 0.1979, 3.2400], sd: [0.2068, 0.1260, 1.6440],
          w: [0.0560, 0.7270, 0.4790], b: 0.8270},
  fuse:  {mu: [1.6078, 0.6324, 0.6082, 0.7353], sd: [1.4024, 0.4822, 0.9649, 0.4412],
          w: [1.3923, 0.9341, 0.7043, 0.5267], b: 1.3688},
  thr: 0.559          // 0-170s 上按「命中最多、误报最少（TP-FP 最大）」求出的阈值
};
const sigmoid = z => 1 / (1 + Math.exp(-z));
function logistic(x, par){
  let z = par.b;
  for (let i = 0; i < x.length; i++) z += par.w[i] * (x[i] - par.mu[i]) / (par.sd[i] || 1);
  return sigmoid(z);
}
const logitOf = p => {
  p = Math.min(1 - 1e-6, Math.max(1e-6, p));
  return Math.log(p / (1 - p));
};
function nearDensity(times, t){          // 3 秒内、0.35 秒外的同类事件数
  let n = 0;
  for (const u of times){ const d = Math.abs(u - t); if (d > 0.35 && d <= 3) n++; }
  return n;
}
function audioConfidence(list){          // list: [[t, 强度], ...]
  const ts = list.map(x => x[0]);
  return list.map(([t, s]) => [t, logistic([s, nearDensity(ts, t)], HIT_CAL.audio)]);
}
function videoConfidence(list){          // list: [[t, 峰分, ...], ...]
  const ts = list.map(x => x[0]);
  // 机标扫描是增量下发曲线的（可能跨 pass 追加），这里排一次序再二分，
  // 避免每个峰都全扫一遍曲线（长片时点是几万）。
  const curve = D.vscore.slice().sort((a, b) => a[0] - b[0]);
  const ct = curve.map(p => p[0]);
  const lb = (x) => {              // 第一个 >= x
    let lo = 0, hi = ct.length;
    while (lo < hi){ const m = (lo + hi) >> 1; if (ct[m] < x) lo = m + 1; else hi = m; }
    return lo;
  };
  const ub = (x) => {              // 第一个 > x
    let lo = 0, hi = ct.length;
    while (lo < hi){ const m = (lo + hi) >> 1; if (ct[m] <= x) lo = m + 1; else hi = m; }
    return lo;
  };
  return list.map(([t, v]) => {
    const j0 = lb(t - 2.0), j1 = ub(t + 2.0);
    let n = 0, hi = 0;
    for (let k = j0; k < j1; k++){ n++; if (curve[k][1] >= v * 0.8) hi++; }
    const above = n ? hi / n : 0;
    return [t, logistic([v, above, nearDensity(ts, t)], HIT_CAL.video)];
  });
}
/* 合并：同一路 0.35s 内去重（留原始分数高的）→ 两路 0.35s 内配对 → 综合信心（≥阈值才显示） */
function nmsRaw(list){
  const out = [];
  for (const [t, s] of list){
    if (out.length && t - out[out.length - 1][0] < 0.35){
      if (s > out[out.length - 1][1]) out[out.length - 1] = [t, s];
    } else out.push([t, s]);
  }
  return out;
}
function rebuildHitConfidence(){
  if (!D.path){ D.ahitsConf = []; D.veventsConf = []; D.comboEvents = []; return; }
  const A = (D.ahitsS || []).map(x => Array.isArray(x)
      ? [Number(x[0]), Number(x[1])] : [Number(x), 1])
    .filter(x => isFinite(x[0]) && isFinite(x[1])).sort((a, b) => a[0] - b[0]);
  const V = (D.vevents || []).map(x => [Number(x[0]), Number(x[1])])
    .filter(x => isFinite(x[0]) && isFinite(x[1])).sort((a, b) => a[0] - b[0]);
  // 先去重再标定：和 _combo_final.py 的口径一致（密度只数去重后的事件）
  const a = nmsRaw(A), v = nmsRaw(V);
  D.ahitsConf = audioConfidence(a);
  D.veventsConf = videoConfidence(v);
  const pairs = [];
  for (let i = 0; i < a.length; i++){
    for (let j = 0; j < v.length; j++){
      const d = Math.abs(a[i][0] - v[j][0]);
      if (d <= 0.35) pairs.push([d, i, j]);
    }
  }
  pairs.sort((x, y) => x[0] - y[0]);
  const ua = new Set(), uv = new Set(), cl = [];
  for (const [, i, j] of pairs){
    if (ua.has(i) || uv.has(j)) continue;
    ua.add(i); uv.add(j); cl.push([a[i][0], a[i][1], v[j][1]]);
  }
  for (let i = 0; i < a.length; i++) if (!ua.has(i)) cl.push([a[i][0], a[i][1], null]);
  for (let j = 0; j < v.length; j++) if (!uv.has(j)) cl.push([v[j][0], null, v[j][1]]);
  D.comboEvents = cl.map(([t, pa, pv]) => {
    const x = [pa != null ? logitOf(pa) : 0, pa != null ? 1 : 0,
               pv != null ? logitOf(pv) : 0, pv != null ? 1 : 0];
    return [t, logistic(x, HIT_CAL.fuse)];
  }).filter(x => x[1] >= HIT_CAL.thr).sort((p, q) => p[0] - q[0]);
}
/* 起点晚于终点的旧标注（误点造成）统一纠正过来，否则列表里会出现负长度回合 */
function normPairs(list){
  return (list || []).map(x => (x[1] < x[0] ? [x[1], x[0]] : [x[0], x[1]]))
    .sort((a, b) => a[0] - b[0]);
}
let friendLoading = false;
async function loadFriendHits(){
  if (!D.path || friendLoading) return;
  friendLoading = true;
  try{
    const j = await (await fetch(apiUrl('/api/friend'))).json();
    if (j.hits){ D.fhits = normHits(j.hits); renderManInfo(); draw(); }
    if (j.error) toast('朋友击球识别失败：' + j.error, 3200);
  }catch(e){}
  finally{ friendLoading = false; }
}
/* 朋友的切回合结果：只在回合列表选用了朋友算法时才拉取。
   服务端后台计算并缓存（按视频+模式），这里轮询到 running=false。 */
let friendTimer = null, friendGen = 0;
async function loadFriendRallies(refresh){
  if (!D.path || D.listAlgo === 'auto') return;
  const mode = D.friendMode;
  const gen = ++friendGen;
  if (friendTimer){ clearTimeout(friendTimer); friendTimer = null; }
  D.friendInfo = '计算中…';
  renderList();
  try{
    const q = '/api/friend_rallies?mode=' + encodeURIComponent(mode) +
      '&path=' + encodeURIComponent(D.path) + (refresh ? '&refresh=1' : '');
    const j = await (await fetch(q)).json();
    if (gen !== friendGen) return;              // 期间切了模式 / 换了视频
    if (j.error && !j.running){
      D.frallies = []; D.friendInfo = '失败：' + j.error;
      renderList();
      return;
    }
    D.frallies = (j.rallies || []).map(g => ({
      start: Number(g.start), end: Number(g.end),
      duration: Number(g.duration != null ? g.duration : (g.end - g.start)),
      hits: Number(g.hits || 0), intensity: Number(g.intensity || 0),
      evidence_cn: g.evidence_cn || '', src: 'friend'
    }));
    if (j.running){
      D.friendInfo = '计算中：' + (j.message || '') +
        (j.elapsed ? '（' + j.elapsed + 's）' : '');
      friendTimer = setTimeout(() => loadFriendRallies(false), 900);
    } else {
      D.friendInfo = (mode === 'two' ? '两轮精修' : '经典声画') + '：' +
        D.frallies.length + ' 个回合' + (j.cached ? '（缓存）' : '') +
        (j.elapsed ? '，用时 ' + j.elapsed + 's' : '');
    }
    renderList();
  }catch(e){
    if (gen === friendGen){
      D.friendInfo = '请求失败：' + e.message;
      renderList();
    }
  }
}
/* 拉回服务端存的信号轨道（击球声强度 / 画面运动量）。
   检测时这两条曲线是浏览器增量拿的，刷新一下就没了；
   服务端按视频存了一份，这里读回来，时间轴上照样能看。 */
async function loadSignalTrack(){
  if (!D.path) return;
  try{
    const j = await (await fetch(apiUrl('/api/signal'))).json();
    if (!j) return;
    D.hits = j.hits || [];
    D.motion = j.motion || [];
  }catch(e){}
}
/* 「机标击球（画面）」轨道：scene_hit.py 离线分析视频得到的「挥拍速度」曲线。
   有缓存就自动打开显示；没有也不报错，勾选时再提示怎么生成。 */
async function loadVhit(){
  if (!D.path) return;
  try{
    const j = await (await fetch(apiUrl('/api/vhit'))).json();
    if (!j) return;
    D.vscore = j.score || [];
    D.vevents = j.events || [];
    D.vhitStats = j.stats || {};
    D.vhitHint = j.hint || '';
    rebuildHitConfidence();          // 画面信心 / 综合轨依赖这条曲线
    if (D.vscore.length) draw();     // 轨道常显：拿到数据就重画
  }catch(e){}
}
/* 时间轴「频谱图」轨道：整段频谱已离线生成一张大图，按当前视图裁一段画出来 */
async function loadSpec(){
  if (!D.path) return;
  try{
    const r = await fetch(apiUrl('/api/spec'));
    if (r.ok){
      const j = await r.json();
      if (j && j.ok){
        D.specCols = j.cols || 0; D.specDur = j.dur || 0;
        const img = new Image();
        img.onload = () => { D.specImg = img; draw(); };
        img.src = j.url + '?t=' + Date.now();
        return;
      }
    }
  }catch(e){}
  // 服务端没有频谱（还没生成，或已被「清除」挪走）：轨道保持空白，
  // 不能再退回固定文件名 spec_current.png，否则清除后刷新又冒出来。
  D.specImg = null; D.specCols = 0; D.specDur = 0; draw();
}
/* 每个标签页各自一个视频：所有按视频取数据的接口都带上本页的路径，
   服务端按路径分别返回，两个标签页互不干扰。 */
function apiUrl(u){
  if (!D.path) return u;
  return u + (u.indexOf('?') >= 0 ? '&' : '?') + 'path=' + encodeURIComponent(D.path);
}
/* 定时把服务端的鞋声/脚步标注同步到轨道：这样不用刷新页面也能看到 */
let _markSyncAt = 0;
async function syncMarks(){
  if (!D.path || Date.now() - _markSyncAt < 3000) return;
  _markSyncAt = Date.now();
  try{
    const j = await (await fetch(apiUrl('/api/state'))).json();
    const st = j.state || j;
    D.shoeC = normHits(st.shoe_cont || []);
    D.shoeB = normHits(st.shoe_burst || []);
    D.foot = normHits(st.footstep || []);
    D.autoShoeC = normHits(st.auto_shoe_cont || []);
    D.autoShoeB = normHits(st.auto_shoe_burst || []);
    D.autoFoot = normHits(st.auto_footstep || []);
    D.vhits = normHits(st.vhit_manual || []);
    draw();
  }catch(e){}
}
setInterval(syncMarks, 3000);

/* ---------- 打开视频 ---------- */
$('openBtn').onclick = async () => {
  $('openBtn').textContent = '请在弹窗中选择…';
  $('openBtn').disabled = true;
  try{
    const r = await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
      body: '{}'});
    const j = await r.json();
    if (j.cancelled){
      if (j.error) toast(j.error);
      // 服务端还有机标作业在跑：把「暂停/终止」接管出来，
      // 否则用户点不掉这个状态（按钮不显示 → 只能重启服务）。
      if (j.det && j.det.running) adoptDet();
      return;
    }
    applyOpen(j);
  }catch(e){ toast('打开失败：' + e.message); }
  finally{ $('openBtn').textContent = '打开视频'; $('openBtn').disabled = false; }
};

/* 用覆盖账本构造一个「非运行」的检测状态：即使当前没有机标作业，
   也用它给各机标轨道画进展虚线（刷新页面 / 扫完之后仍能看到）。
   账本为空（从没机标过）时返回 null。 */
function detFromCoverage(state){
  const covEnd = arr => (arr && arr.length)
    ? Math.max(...arr.map(r => Number((r && r[1]) || 0))) : 0;
  const pF = covEnd(state && state.coverage);
  const pM = covEnd(state && state.coverage_motion);
  const pS = covEnd(state && state.coverage_seg);
  if (!(pF > 0 || pM > 0 || pS > 0)) return null;
  return {start: 0, end: D.duration, processed: pF, progress: 0,
          processed_motion: pM, processed_seg: pS,
          running: false, paused: false, in_rally: false, live: null,
          wrap: false, pass_i: 0, passes: null, other: false, foreground: false};
}

function applyOpen(j){
  D.path = j.path; D.name = j.name; D.duration = j.video.duration;
  // 记住本标签页打开的视频：刷新/重连时优先打开它，而不是别的标签页最后打开的那部
  try{ sessionStorage.setItem('tn_tab_path', D.path); }catch(e){}
  // 换视频：先把上一个视频卸掉。不卸的话旧片会接着播，而进度条刻度已经是新片的，
  // 点进度条会被旧片时长钳到片尾 → 看起来「点 30 分钟没反应」。
  video.pause();
  video.removeAttribute('src');
  video.load();
  D.fps = j.video.fps > 1 ? j.video.fps : 30;
  D.token = j.token; D.proxyToken = j.proxyToken || null;
  // 换视频：停掉上一部片的 0.25× 慢放音轨，慢放缓存按视频区分
  slowAudUrl = ''; D.slowAudioReady = false; D.slowAudioBuilding = false;
  stopSlowAudio();
  try { slowAud.removeAttribute('src'); slowAud.load(); } catch(e){}
  smoothDisable();
  D.resumeTime = j.state.time || 0;
  // 人标统一事件：优先用新字段 man_events；老状态没有时由回合/击球/邻场/可闻击球迁移而来
  const legacyEvents = manEventsFromLegacy(
    j.state.manual, j.state.hits, j.state.hits_audible, j.state.neg_hits);
  D.manEvents = normManEvents(
    (j.state.man_events && j.state.man_events.length) ? j.state.man_events : legacyEvents);
  syncManDerived();
  D.autoRaw = (j.state.auto_final && j.state.auto_final.length)
    ? j.state.auto_final : (j.state.auto || []);
  D.autoFinal = !!(j.state.auto_final && j.state.auto_final.length);
  D.auto = D.autoRaw;
  D.detectedUntil = j.state.detectedUntil || 0;
  D.covered = j.covered || 0;
  D.gaps = j.gaps || [];
  D.ahitsS = normHitScores(j.state.auto_hits);
  D.ahits = D.ahitsS.map(x => x[0]);
  D.lands = normHits(j.state.landings || []);
  D.autoLands = (j.state.auto_lands || []).map(Number).filter(isFinite);
  D.shoeC = normHits(j.state.shoe_cont || []);
  D.shoeB = normHits(j.state.shoe_burst || []);
  D.foot = normHits(j.state.footstep || []);
  D.autoShoeC = normHits(j.state.auto_shoe_cont || []);
  D.autoShoeB = normHits(j.state.auto_shoe_burst || []);
  D.autoFoot = normHits(j.state.auto_footstep || []);
  D.vhits = normHits(j.state.vhit_manual || []);
  setCourt(j.state.court || null);
  // 一律以服务端为准：不再把浏览器 localStorage 里的旧标注并回来
  // （旧页面手里的空/过期列表会把服务端刚清掉的数据又写回去）
  D.playTo = null; D.playingKey = null;
  D.follow = false;                    // 机标不抢画面：播放位置只归用户
  D.userSeekHold = false;              // 换视频后不沿用上一部的「手动定位保护」
  D.hits = []; D.motion = [];
  /* 没有机标作业时也画出各轨道的进展虚线：用覆盖账本的最大结束时间当已完成位置。
     否则刷新页面后 D.det 为 null，黄虚线整片消失。 */
  D.det = detFromCoverage(j.state);
  D.vscore = []; D.vevents = [];
  D.fhits = []; D.bgFrom = null;
  rebuildHitConfidence();          // 先用声音侧信心把轨道画出来，画面缓存到了 loadVhit 再补
  D.seen = {seg: 0, hit: 0, mot: 0};
  _racketOn.man = null; _racketOn.auto = null;   // 换视频后允许同一时刻重新闪
  // 「人标」模式记住上次选择：勾着就保持勾着
  let manSaved = false;
  try{ manSaved = localStorage.getItem('tl.manMode') === '1'; }catch(_){}
  setManMode(manSaved);
  $('empty').style.display = 'none';
  $('vname').innerHTML = '<b>' + escapeHtml(j.name) + '</b> · ' + fmt(j.video.duration) +
    ' · ' + (j.video.width || '?') + '×' + (j.video.height || '?') + ' · ' + (j.video.vcodec || '');
  // 恢复「当前列表 / 当前视频」的记忆；从未播放过时缺省情况 1（整个视频）
  restoreCurState(j.state.time || 0);
  // 换视频：朋友算法结果先清空（否则列表会闪一下上一部片的结果），再按需重新取
  D.frallies = []; D.friendInfo = '';
  if (friendTimer){ clearTimeout(friendTimer); friendTimer = null; }
  friendGen++;
  renderManInfo(); renderList(); renderDetMemo(); showProgress(false);
  updateLive();
  loadFriendHits();
  loadFriendRallies(false);
  loadSignalTrack();
  loadVhit();                      // 「机标击球（画面）」：有缓存就自动画出来
  loadGround();                    // 「场地活动」：服务端俯视光流结果
  loadSpec();                      // 时间轴「频谱图」轨道
  adoptDet();          // 服务端可能还有机标作业在跑（刷新页面后前端不知道）→ 接管它

  /* 选播放源：
     1) 服务端白名单里的编码（h264/vp8/vp9/av1）→ 直接放原文件；
     2) HEVC → 先问浏览器能不能解（本机 Windows 自带解码器，通常能），
        能就直接放原文件，省掉几十分钟的转码等待；
     3) 都不行 → 用已有的转码副本，没有就现转一个。 */
  const codecStr = j.video.codec_str || '';
  const hevcOk = String(j.video.vcodec || '').toLowerCase() === 'hevc' && !!codecStr &&
    !!(video.canPlayType('video/mp4; codecs="' + codecStr + '"') ||
       video.canPlayType('video/mp4; codecs="hvc1.1.6.L93.B0"'));
  const useOrig = j.playable || (hevcOk && !D.proxyToken);
  const src = useOrig ? ('/video?token=' + D.token) : (D.proxyToken ? ('/video?token=' + D.proxyToken) : null);
  if (src){
    video.src = src;    D.span = (j.state.viewSpan > 0 ? j.state.viewSpan : j.video.duration);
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
    if (useOrig && !j.playable){
      // 直接放原始文件失败（浏览器其实解不了这个码）→ 退回转码副本
      let tried = false;
      const fallback = () => {
        if (tried) return;
        tried = true;
        video.removeAttribute('src');
        video.load();
        $('empty').style.display = 'block';
        $('empty').textContent = '浏览器放不了这个编码，正在生成可播放副本…';
        toast('浏览器放不了这个编码，改用转码副本…', 3000);
        buildProxy();
      };
      video.addEventListener('error', fallback);
      video.addEventListener('loadedmetadata', () => video.removeEventListener('error', fallback),
                             {once: true});
      setTimeout(() => { if (!mediaReady()) fallback(); }, 20000);
    }
    syncTimeBar();
  } else {
    // 暂时没有可播的媒体：把画面区说清楚，别让上一段视频继续留着误导人
    $('empty').style.display = 'block';
    $('empty').textContent = '正在生成可播放副本（' + (j.video.vcodec || '?') +
      ' 需要转成 H.264），转码期间不能播放…';
    toast('该编码浏览器不能直接播放，正在生成可播放副本…', 4000);
    buildProxy();
  }
  // 打开时速度已经是 0.25×：提前在后台生成慢放音频（不阻塞播放）
  if (D.rate === SLOW_RATE && D.token) ensureSlowAudio();
  saveSoon();
}

async function buildProxy(){
  await fetch('/api/proxy/build', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({path: D.path})});
  const timer = setInterval(async () => {
    const p = await (await fetch(apiUrl('/api/proxy/status'))).json();
    if (p.running){
      $('scanBadge').style.display = 'block';
      const eta = p.eta ? '，预计还要 ' + Math.max(1, Math.round(p.eta / 60)) + ' 分钟' : '';
      $('scanBadge').textContent = '生成可播放副本 ' + Math.round((p.progress || 0) * 100) + '%' + eta;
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
      $('empty').style.display = 'block';
      $('empty').textContent = '可播放副本生成失败：' + (p.error || '未知错误');
      toast('副本生成失败：' + (p.error || '未知错误'), 5000);
    }
  }, 800);
}

/* ---------- 自动检测 ---------- */
async function startDetect(opts){
  const bg = !!(opts && opts.bg);          // 后台模式：不打断播放、不跟随画面
  if (!D.path) return toast('先打开视频');
  // 注意：这里**不**因为「检测已在进行中」就拒绝。
  // 服务端的 /api/detect/start 会杀掉旧作业、按用户指定的位置重起（显式操作压过后台猜测）。
  // 以前前端先拦一道，结果用户点「机标」按钮毫无反应 —— 后台补扫的作业一直占着位置。
  const from = +(video.currentTime || 0).toFixed(2);
  try{
    const r = await fetch('/api/detect/start', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({from, path: D.path})});
    const j = await r.json();
    if (!r.ok) return toast(j.error || '启动失败');
    if (j.gen != null) D.detGen = j.gen;
    D.detStopped = false;
    D.det = {start: j.start, end: j.end, processed: j.start, progress: 0,
             running: true, paused: false, in_rally: false, live: null,
             wrap: j.start > 2.0, pass_i: 0};
    D.seen = {seg: 0, hit: 0, mot: 0};
    await loadSignalTrack();                // 服务端存着的信号轨道先接回来
    // 「击球画」「声音频谱」由机标扫描实时算：先把上次落盘的结果接回来，
    // 扫到的新区间会随状态轮询增量补上（频谱整图按 spec_rev 重载）。
    await Promise.all([loadVhit(), loadGround(), loadSpec()]);
    if (bg){
      D.follow = false;                    // 画面交给用户，检测在后台跑
    } else {
      D.playTo = null; D.playingKey = null;
      D.follow = false;                    // 机标只在各轨道画进度虚线，不再拖播放画面
    }
    showProgress(true); updateProgress();
    draw();
    toast(bg ? '后台检测：从 ' + fmt(j.start) + ' 往后扫' : '从 ' + fmt(j.start) + ' 开始检测', 1800);
    pollDetect();
  }catch(e){ toast('启动失败：' + e.message); }
}
$('detectBtn').onclick = () => startDetect();

/* ---------- 用户改播放位置 → 只报位置，不切机标 ----------
   2026-11-29 改的行为：以前是「一改位置就把机标整体切过去重扫」，
   现在改成由服务端盯着「当前播放位置后面 0~30s 有没有机标数据缺口」：
   有缺口才切过去补，补完跳下一个缺口，直到整片补齐。
   前端这里只负责把播放位置报上去。 */
function onUserSeek(t){
  if (D.follow){ D.follow = false; toast('已暂停画面跟随（检测仍在继续）', 1600); }
  reportPlayhead(t, !video.paused);
}
let phPending = null, phTimer = null;
function reportPlayhead(t, playing, resume){
  phPending = {t: +(t || 0).toFixed(2), playing: !!playing, resume: resume ? 1 : 0};
  if (phTimer) return;
  phTimer = setTimeout(async () => {
    phTimer = null;
    const p = phPending; phPending = null;
    if (!p) return;
    try{
      await fetch('/api/detect/playhead', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify(Object.assign({path: D.path}, p))});
    }catch(e){}
  }, 180);
}

/* 服务端的机标作业是不是在扫当前这个视频 */
function sameVideo(p){
  const a = (p || '').toLowerCase(), b = (D.path || '').toLowerCase();
  return !a || !b || a === b;
}
/* 把服务端报来的作业状态写进 D.det（并把进度面板显示出来） */
function applyDetStatus(s){
  const same = sameVideo(s.job_path);
  D.det = {start: s.start, end: s.end, processed: s.processed, progress: s.progress,
           processed_motion: s.processed_motion, processed_seg: s.processed_seg,
           running: !!s.running, paused: !!s.paused, in_rally: !!s.in_rally,
           live: s.live || null, wrap: !!s.wrap, pass_i: s.pass_i || 0,
           passes: s.passes || null, other: !same,
           // 服务端说这是不是「用户主动点的机标」。只有它是 true 时，
           // 画面才允许跟着扫描进度走 —— 后台缺口补扫绝不能抢用户的画面。
           foreground: !!s.foreground};
  if (s.running) showProgress(true);
  return same;
}
/* 接管服务端已经在跑的机标作业。
   页面刷新 / 换标签页之后，前端不知道服务端还有作业在跑 →
   右侧的「暂停/终止」按钮不显示，点「打开视频」又被服务端 409 挡回来，用户被卡死。 */
async function adoptDet(){
  try{
    const s = await (await fetch(apiUrl('/api/detect/status'))).json();
    if (!s.exists || !s.running){
      if (D.det && D.det.running){ D.det = null; showProgress(false); }
      return;
    }
    if (s.gen != null && s.gen !== D.detGen){
      D.detGen = s.gen;
      D.seen = {seg: 0, hit: 0, mot: 0};
      await loadSignalTrack();     // 前几段的结果从服务端缓存接回来
    }
    applyDetStatus(s);
    updateProgress();
    pollDetect();
  }catch(e){}
}

let pollTimer = null;
function pollDetect(){
  clearTimeout(pollTimer);
  const q = '?path=' + encodeURIComponent(D.path || '') +
            '&after_seg=' + D.seen.seg + '&after_hit=' + D.seen.hit + '&after_mot=' + D.seen.mot +
            '&ph=' + (video.currentTime || 0).toFixed(2);
  pollTimer = setTimeout(async () => {
    try{
      const s = await (await fetch('/api/detect/status' + q)).json();
      if (!s.exists){
        showProgress(false);
        // 作业已经没了：用覆盖账本重建「非运行」状态，进展虚线继续显示
        await refreshAuto();
        loadVhit(); loadGround(); loadSpec();   // 收尾时服务端会把最终结果落盘，读回来
        return;
      }
      // 作业可能在扫另一个视频（用户切了片）：那条视频的增量不能画到当前视频上
      const same = sameVideo(s.job_path);
      // 作业被换过（缺口调度切到了另一段）：增量计数要归零，
      // 否则新作业的曲线会按旧下标去取，前半段永远取不到。
      if (s.gen != null && s.gen !== D.detGen){
        D.detGen = s.gen;
        D.seen = {seg: 0, hit: 0, mot: 0};
        await loadSignalTrack();     // 上一段的结果从服务端缓存接回来
      } else {
        if (same){
          if (s.hits.length) D.hits.push(...s.hits);
          if (s.motion.length) D.motion.push(...s.motion);
          // 「击球画」：曲线增量追加，峰点由服务端给全量（可能被后续数据补确认）
          if (s.vhit_score && s.vhit_score.length) D.vscore.push(...s.vhit_score);
          if (Array.isArray(s.vhit_events)) D.vevents = s.vhit_events;
          // 「人形检测 / 地面活动」实时增量（服务端只发本次新算出的行）
          if (Array.isArray(s.ground)) applyGroundRows(s.ground);
        }
        D.seen.hit += s.hits.length; D.seen.mot += s.motion.length;
      }
      applyDetStatus(s);
      applyAuto(s.auto || [], s.auto_final || []);
      if (s.spec_rev != null && s.spec_rev !== D.specRev){
        D.specRev = s.spec_rev;
        loadSpec();                 // 服务端每次重绘频谱后重新载入这张大图
      }
      if (s.auto_hits){
        D.ahitsS = normHitScores(s.auto_hits);
        D.ahits = D.ahitsS.map(x => x[0]);
        gateAutoRounds();     // 终点按击球声定，击球更新后要重建回合
      }
      rebuildHitConfidence();
      if (s.auto_lands) D.autoLands = s.auto_lands.map(Number).filter(isFinite);
      D.covered = s.covered != null ? s.covered : D.covered;
      D.gaps = s.gaps || [];


      updateProgress(); renderList(); renderDetMemo(); renderManInfo(); updateLive(); draw();
      // 还在跑、或者服务端还在按缺口补（gapfill）、或者视频正在播 → 继续轮询
      if (s.running || s.gapfill){
        $('scan').style.display = 'block';
        $('scanBadge').style.display = 'block';
        const cov = Math.round((s.covered != null ? s.covered : 0) * 100);
        $('scanBadge').textContent = (s.paused ? '已暂停 ' : '机标中 ') + cov + '%';
        pollDetect();
      } else {
        $('scan').style.display = 'none';
        $('scanBadge').style.display = 'none';
        $('pauseBtn').textContent = '暂停';
        showProgress(false);
        await refreshAuto();            // 取服务端合并后的最终结果（内部会重建进展虚线）
        loadVhit(); loadGround(); loadSpec();   // 收尾落盘的最终击球画 / 场地活动 / 频谱
        renderDetMemo(); draw();
        if (D.detStopped){
          D.detStopped = false;
          toast('检测已终止，保留已得到的结果');
        }else{
          toast('检测完成：共 ' + D.auto.length + ' 个回合' + (s.error ? '（' + s.error + '）' : ''));
        }
        saveSoon(true);
      }
    }catch(e){ pollTimer = setTimeout(pollDetect, 1200); }
  }, 380);
}

/* 用服务端的权威列表整体替换（检测中每 0.4s 一次），只给真正新增的片段打高亮 */
function applyAuto(list, fin){
  const old = D.auto || [];
  const isNew = g => !old.some(o => Math.min(o.end, g.end) - Math.max(o.start, g.start) > 0.01);
  const src = (fin && fin.length) ? fin : list;
  D.autoFinal = !!(fin && fin.length);
  D.autoRaw = src.map(g => Object.assign({}, g, {_new: isNew(g)}));
  gateAutoRounds();
  // 重建后的回合：与任一新增原始段有重叠就保留高亮
  for (const r of D.auto){
    r._new = D.autoRaw.some(g => g._new &&
      Math.min(r.end, g.end) - Math.max(r.start, g.start) > 0.01);
  }
  renderList();
}

async function refreshAuto(){
  try{
    const st = await (await fetch(apiUrl('/api/state'))).json();
    if (!st.open) return;
    const fin = st.auto_final || [];
    D.autoFinal = !!fin.length;
    D.autoRaw = (fin.length ? fin : (st.auto || [])).map(g => Object.assign({}, g));
    gateAutoRounds();
    D.detectedUntil = st.detectedUntil || 0;
    if (st.covered != null) D.covered = st.covered;
    D.gaps = st.gaps || [];
    // 没有作业在跑时，用覆盖账本继续画进展虚线
    const done = detFromCoverage(st);
    if (done) D.det = done;
    renderList(); renderDetMemo(); draw();
  }catch(e){}
}

$('pauseBtn').onclick = async () => {
  if (!D.det || !D.det.running) return;
  const paused = !D.det.paused;
  await fetch('/api/detect/pause', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({paused, path: D.path})});
  D.det.paused = paused;
  $('pauseBtn').textContent = paused ? '继续' : '暂停';
  toast(paused ? '已暂停' : '继续检测');
};
$('stopBtn').onclick = async () => {
  D.detStopped = true;          // 别让轮询再弹「检测完成」
  await fetch('/api/detect/stop', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({path: D.path})});
  toast('已终止检测，保留已得到的结果');
  D.follow = false;
  setTimeout(refreshAuto, 900);
  saveSoon(true);
};
$('clearAutoBtn').onclick = async () => {
  if (!D.path) return toast('先打开视频');
  try{
    const r = await fetch('/api/auto/clear', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path: D.path})});
    const j = await r.json();
    if (!r.ok) return toast(j.error || '清除失败');
    clearTimeout(pollTimer);
    D.auto = []; D.autoRaw = []; D.autoFinal = false; D.ahits = []; D.ahitsS = []; D.detectedUntil = 0;
    D.autoLands = [];
    D.autoShoeC = []; D.autoShoeB = []; D.autoFoot = [];
    D.covered = 0; D.gaps = [];
    D.det = null; D.hits = []; D.motion = [];
    /* 「击球画」「机标击球」「声音频谱」也是机标产物：服务端把离线缓存
       （sig/vhit_*.json、sig/spec_*.png/.json）挪成 .bak，这里同步清本地。 */
    D.vscore = []; D.vevents = []; D.vhitStats = {}; D.vhitHint = '';
    D.gmov = []; D.gdiff = []; D.gonsets = []; D.gdeads = []; D.gscore = null; gGroups = [];
    _g10 = null;
    D.gpeople = [];
    D.gpeopleRaw = [];
    D.gtracks = null; D.gtracksDirty = true; D.gfoot = [];
    D.vtracks = null;
    D.groundStats = {}; D.groundHint = '';
    D.specImg = null; D.specCols = 0; D.specDur = 0;
    D.seen = {seg: 0, hit: 0, mot: 0};
    D.follow = false;
    D.bgFrom = null; D.bgStarting = false;   // 清空后重新播放要能再次自动起扫
    showProgress(false);
    $('scan').style.display = 'none'; $('scanBadge').style.display = 'none';
    $('pauseBtn').textContent = '暂停';
    rebuildHitConfidence();
    renderList(); renderDetMemo(); renderManInfo(); updateLive(); draw();
    const baks = [j.vhit_backup, j.spec_backup].filter(Boolean)
      .map(p => p.split(/[\\/]/).pop());
    toast('已清除全部机标数据（回合 / 击球声 / 发球画 / 死球画 / 声音频谱），人标保留'
      + (baks.length ? '；离线缓存已备份：' + baks.join('、') : ''), 3600);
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
  const cov = D.covered || 0;
  $('progBar').style.width = (cov * 100).toFixed(1) + '%';
  $('progText').textContent = (D.det.running
      ? (D.det.paused ? '已暂停 ' : (D.det.other ? '别的视频机标中 '
          : (D.det.pass_i > 0 ? '补下一段 ' : '检测中 ')))
      : '已结束 ') +
    Math.round(cov * 100) + '% · 已处理 ' + fmt(D.det.processed) +
    ' · ' + D.auto.length + ' 个回合';
  $('scan').querySelector('i').style.width = (cov * 100).toFixed(1) + '%';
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
    let msg;
    if (D.hiddenShort) msg = '全部 ' + D.hiddenShort + ' 个回合都短于 5 秒，已被「长回合」隐藏。';
    else if (D.listAlgo !== 'auto') msg = escapeHtml(D.friendInfo || '朋友算法正在计算…');
    else msg = '还没有机标结果。<br>点「机标」开始。';
    box.innerHTML = '<div id="listEmpty">' + msg + '</div>';
    return;
  }
  box.innerHTML = '';
  D.listFollowKey = null;          // 列表重建后允许重新滚动到联动条目
  const activeKey = curRallyKey();
  list.forEach((g, i) => {
    const dur = g.duration != null ? g.duration : g.end - g.start;
    const heat = g.intensity != null ? g.intensity : 1;
    const hits = rallyHits(g);
    const key = rallyKey(g);
    const el = document.createElement('div');
    el.dataset.key = key;                       // 高亮/进度竖线按 key 对行，不依赖行号
    el.className = 'item' + (g._new ? ' new' : '') + (g.src === 'manual' ? ' man' : '') +
      (activeKey === key ? ' playing' : '');
    g._new = false;
    el.innerHTML = '<i class="pline"></i>' +
      '<input type="checkbox" class="pick" aria-label="选中该回合">' +
      '<div class="rk">' + (i + 1) + '</div><div class="main">' +
      '<div class="tr">' + fmt(g.start) + ' – ' + fmt(g.end) + '</div>' +
      '<div class="meta">' + (g.src === 'manual' ? '<span class="badge">人工</span>'
        : (g.src === 'friend' ? '<span class="badge">朋友</span>' : '')) +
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
  updateListPlayMarker();          // 重排后把当前视频的竖线位置补上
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

/* 切换当前列表时，尽量维持原当前视频与原进度不变。
   newList：新列表（整片模式是一条 _whole 伪条目）
   p：切换前的全局进度（秒）
   返回 {i, t}：新当前视频下标 + 新进度（全局时间）
   优先级：原当前视频仍在新列表 → 新列表含整片 → 原进度落在某条目内 →
   取与原当前视频最接近的条目，并把进度夹进该条目。 */
function remapCurrentVideo(newList, p){
  p = Math.max(0, Math.min(D.duration || p, p));
  if (!newList || !newList.length) return {i: -1, t: p};   // 新列表为空
  const old = curItem();                 // 必须在替换 D.curList 之前调用
  // 1) 原当前视频（按起止时间匹配）仍在新列表里 → 保持视频与进度
  if (old && !isWholeItem(old)){
    const k = rallyKey(old);
    const i = newList.findIndex(g => !g._whole && rallyKey(g) === k);
    if (i >= 0)
      return {i, t: Math.max(newList[i].start, Math.min(newList[i].end, p))};
  }
  // 2) 新列表含整片 → 当前视频变为整片，进度不变
  const wi = newList.findIndex(g => g._whole);
  if (wi >= 0) return {i: wi, t: Math.max(0, Math.min(D.duration || p, p))};
  // 3) 原进度正好落在新列表某个条目内 → 保持进度
  const hit = newList.findIndex(g => p >= g.start - 0.02 && p <= g.end + 0.02);
  if (hit >= 0)
    return {i: hit, t: Math.max(newList[hit].start, Math.min(newList[hit].end, p))};
  // 4) 兜底：取与原当前视频最接近的条目（整片时按进度点算），进度夹进去
  const oldWhole = !old || isWholeItem(old);
  const oS = oldWhole ? p : old.start, oE = oldWhole ? p : old.end;
  let best = 0, bd = Infinity, bt = Infinity;
  newList.forEach((g, k) => {
    const d = oldWhole
      ? Math.max(0, p < g.start ? g.start - p : (p > g.end ? p - g.end : 0))
      : Math.max(0, g.start - oE, oS - g.end);
    const t0 = Math.max(g.start, Math.min(g.end, p));
    const dt = Math.abs(t0 - p);
    if (d < bd - 1e-6 || (Math.abs(d - bd) <= 1e-6 && dt < bt)){
      bd = d; best = k; bt = dt;
    }
  });
  const g = newList[best];
  let t = Math.max(g.start, Math.min(g.end, p));
  if (g.end - g.start > 0.2) t = Math.min(t, g.end - 0.1);   // 避免一开播就到条目末尾
  return {i: best, t};
}

function playRally(g){
  D.batch = null;                               // 单击条目 = 退出批量播放
  // 方式 4：点某个列表条目 → 当前列表只有这一条
  D.curKind = 'list'; D.curList = [g]; D.curI = 0;
  // 进度原本就在这条里就保持（含重复点同一条）；否则从条目开头播
  const p = video.currentTime || 0;
  const inside = p >= g.start - 0.02 && p <= g.end + 0.02;
  playOne(g, inside ? Math.max(g.start, Math.min(g.end, p)) : g.start);
}
function playOne(g, from){
  if (!D.path) return;
  if (D.det && D.det.running) D.follow = false;   // 用户接管画面，不再跟随检测
  // 当前列表里能找到这条就沿用（列表播放 / 批量续播），否则退化为单条
  let i = D.curList ? D.curList.findIndex(x => rallyKey(x) === rallyKey(g)) : -1;
  if (i < 0){ D.curList = [g]; D.curKind = 'list'; D.curI = 0; i = 0; }
  D.curI = i;
  if (D.batch && D.batch.list === D.curList) D.batch.i = i;
  // g.start / g.end 已经是「标注时间前后各 +1s」的结果，这里不再额外加余量
  const a = Math.max(0, from != null ? from : g.start);
  const aIn = Math.max(g.start, Math.min(g.end, a));
  const b = Math.min(D.duration, g.end);
  D.playTo = b;
  D.playingKey = rallyKey(g);
  seeking = false; seekTarget = null; clearTimeout(seekTimer);
  if (Math.abs(video.currentTime - aIn) > 0.06) video.currentTime = aIn;
  video.play().catch(() => {});
  if (D.view0 + D.span < g.start || D.view0 > g.end)
    D.view0 = Math.max(0, Math.min(Math.max(0, D.duration - D.span), g.start - D.span * 0.3));
  D.listActiveKey = null;          // 主动播放：无论高亮条目是否变化都滚回视口
  markPlayingRow(); draw(); saveCurState();
}
function playBatch(list){
  if (!D.path) return toast('先打开视频');
  if (!list.length) return toast('没有可播放的条目');
  // 方式 3：列表下方「播放」→ 当前列表 = 传入的整份列表（全部或勾选）
  // 尽量维持原当前视频与进度：从维持后的条目/进度继续播，而不是从第一条开头
  const p = video.currentTime || 0;
  const next = list.slice();
  const m = remapCurrentVideo(next, p);
  D.curKind = 'list'; D.curList = next; D.curI = m.i;
  D.batch = {list: next, i: m.i};
  playOne(next[m.i], m.t);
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

/* ---------- 当前列表 / 当前视频的记忆 ----------
   按视频路径存到 localStorage；当前进度本身已由服务端 app_state 记忆。
   下次打开同一视频时恢复列表、当前视频下标与播放位置；
   从未播放过（或记录已失效）时缺省情况 1：当前列表 = 整个视频。 */
const CUR_STATE_KEY = 'tl.curState.v1';
function loadCurMap(){
  try{ return JSON.parse(localStorage.getItem(CUR_STATE_KEY) || '{}') || {}; }
  catch(_){ return {}; }
}
function saveCurState(){
  if (!D.path || !D.curList || !D.curList.length) return;
  try{
    const m = loadCurMap();
    m[D.path] = {
      kind: D.curKind, i: D.curI,
      list: D.curList.map(g => [+(+g.start).toFixed(2), +(+g.end).toFixed(2), g._whole ? 1 : 0])
    };
    localStorage.setItem(CUR_STATE_KEY, JSON.stringify(m));
  }catch(_){}
}
function restoreCurState(t){
  let saved = null;
  try{ saved = loadCurMap()[D.path] || null; }catch(_){}
  const dur = Math.max(0, D.duration || 0);
  const whole = () => {
    D.curKind = 'whole';
    D.curList = [{start: 0, end: dur, duration: dur, _whole: true}];
    D.curI = 0;
  };
  // 情况 3/4：按记住的列表原样恢复，但剔除当前已经不存在的回合
  if (saved && saved.kind === 'list' && Array.isArray(saved.list) && saved.list.length){
    const keys = new Set(listSorted().map(rallyKey));
    const list = saved.list.map(g => ({
      start: +g[0], end: +g[1], duration: +(+g[1] - +g[0]).toFixed(2)
    })).filter(g => isFinite(g.start) && isFinite(g.end) && g.end > g.start && keys.has(rallyKey(g)));
    if (list.length){
      D.curKind = 'list'; D.curList = list;
      D.curI = Math.max(0, Math.min(list.length - 1, Number(saved.i) || 0));
      return;
    }
  }
  // 情况 2：按当前的全部（长）回合重建，当前视频由记住的播放位置决定
  if (saved && saved.kind === 'time'){
    const list = effectiveRallies().map(g => Object.assign({}, g));
    if (list.length){
      D.curKind = 'time'; D.curList = list;
      D.curI = listIndexOfTime(list, +t || 0, -1);
      return;
    }
  }
  // 从未播放 / 记录失效：缺省情况 1（整个视频）
  whole();
}

/* 回合条目高亮 + 条目里的进度竖线（与时间轴播放头同色同形） */
function updateListPlayMarker(){
  const box = $('rallies');
  if (!box) return;
  const rows = box.querySelectorAll('.item');
  if (!rows.length) return;
  const it = curItem();
  const active = it && !isWholeItem(it) ? rallyKey(it) : null;
  const t = video.currentTime || 0;
  let f = 0;
  if (it && !isWholeItem(it)){
    const d = Math.max(0.001, it.end - it.start);
    f = Math.max(0, Math.min(1, (t - it.start) / d));
  }
  let followRow = null, activeRow = null;
  for (const row of rows){
    const on = active != null && row.dataset.key === active;
    if (on) activeRow = row;
    row.classList.toggle('playing', on);
    /* 联动：播放进度落在该条目区间内、且该条目不是当前高亮条目时，虚线蓝框提示 */
    let inRange = false;
    const key = row.dataset.key || '';
    const cut = key.indexOf('|');
    if (!on && cut > 0){
      const rs = parseFloat(key), re = parseFloat(key.slice(cut + 1));
      inRange = isFinite(rs) && isFinite(re) && t >= rs && t <= re;
      if (inRange) followRow = row;
    }
    row.classList.toggle('follow', inRange);
    const ln = row.querySelector('.pline');
    if (!ln) continue;
    if (on){
      ln.style.display = 'block';
      ln.style.left = 'calc(' + (f * 100).toFixed(2) + '% - 1px)';
    } else {
      ln.style.display = 'none';
    }
  }
  /* 只在联动条目发生变化时滚动，避免和用户手动滚动打架；
     条目已完整可见时不滚动 */
  if (followRow){
    const k = followRow.dataset.key;
    if (D.listFollowKey !== k){
      D.listFollowKey = k;
      scrollListRowIntoView(followRow, box);
    }
  } else {
    D.listFollowKey = null;
  }
  /* 高亮条目变化时同样要滚进视口：点列表「播放」或连播切到下一条时，
     高亮行可能还在视口外 */
  if (active != null){
    if (D.listActiveKey !== active){
      D.listActiveKey = active;
      if (activeRow) scrollListRowIntoView(activeRow, box);
    }
  } else {
    D.listActiveKey = null;
  }
}
/* 条目未完整可见时滚动列表，让整行落在视口内 */
function scrollListRowIntoView(row, box){
  const rb = row.getBoundingClientRect(), cb = box.getBoundingClientRect();
  if (rb.top < cb.top) box.scrollTop += rb.top - cb.top - 4;
  else if (rb.bottom > cb.bottom) box.scrollTop += rb.bottom - cb.bottom + 4;
}
function markPlayingRow(){ updateListPlayMarker(); }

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
      body: JSON.stringify({start: g.start, end: g.end, path: D.path})});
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

/* 人标轨道菜单：空白处添加事件；已有标注可改类型或删除 */
function openManMenu(t, x, clientX, clientY){
  const G = geom();
  if (!D.showMan || !G.man) return;
  let idx = -1, bd = 8;
  D.manEvents.forEach((e, i) => {
    const d = Math.abs(xOf(e.t) - x);
    if (d < bd){ bd = d; idx = i; }
  });
  const ct = +Math.max(0, Math.min(D.duration || t, t)).toFixed(2);
  menu.innerHTML = '';
  const head = document.createElement('div');
  head.className = 'head';
  head.textContent = (idx >= 0 ? '修改标注 · ' : '添加标注 · ') + fmt(ct);
  menu.appendChild(head);
  for (const type of MAN_EVENT_ORDER){
    const def = MAN_EVENT_TYPES[type];
    const cur = idx >= 0 && D.manEvents[idx].type === type;
    const d = document.createElement('div');
    const roleTag = def.role === 'serve' ? '回合起'
      : def.role === 'dead' ? '回合止'
      : def.role === 'practice_start' ? '练球起'
      : def.role === 'practice_end' ? '练球止' : '';
    const tag = [def.hollow ? '空心' : '实心', roleTag]
      .filter(Boolean).join(' · ');
    d.innerHTML = '<i class="sw" style="background:' + def.color + '"></i>' + def.label +
      ' <small>' + tag + ' · ' + def.key + (cur ? ' · 当前' : '') + '</small>';
    d.onclick = ev => {
      ev.stopPropagation(); menu.style.display = 'none';
      if (idx >= 0){
        if (cur) return;
        D.manEvents[idx].type = type;
        syncManDerived(); saveManual(); renderManInfo(); renderList(); draw();
        toast('已改为 ' + def.label + ' @ ' + fmt(ct), 1200);
      } else {
        D.manEvents.push({t: ct, type});
        syncManDerived(); saveManual(); renderManInfo(); renderList(); draw();
        toast('已标注 ' + def.label + ' @ ' + fmt(ct), 1100);
      }
    };
    menu.appendChild(d);
  }
  if (idx >= 0){
    const sep = document.createElement('div'); sep.className = 'sep'; menu.appendChild(sep);
    const del = document.createElement('div');
    del.textContent = '✕ 删除该标注';
    del.onclick = ev => {
      ev.stopPropagation(); menu.style.display = 'none';
      const e0 = D.manEvents[idx];
      D.manEvents.splice(idx, 1);
      syncManDerived(); saveManual(); renderManInfo(); renderList(); draw();
      toast('已删除 ' + (MAN_EVENT_TYPES[e0.type] ? MAN_EVENT_TYPES[e0.type].label : '标注') +
            ' @ ' + fmt(e0.t), 1200);
    };
    menu.appendChild(del);
  }
  menu.style.display = 'block';
  const rect = menu.getBoundingClientRect();
  menu.style.left = Math.min(clientX, window.innerWidth - rect.width - 8) + 'px';
  menu.style.top = Math.min(clientY, window.innerHeight - rect.height - 8) + 'px';
}
document.addEventListener('click', e => {
  if (e.target.closest('#menu') || e.target.closest('#cv')) return;
  menu.style.display = 'none';
});
document.addEventListener('contextmenu', e => {
  if (e.target.closest('.item') || e.target.closest('#menu') || e.target.closest('#cv')) return;
  menu.style.display = 'none';
});

async function pollClip(){
  const t0 = Date.now();
  for(;;){
    await sleep(350);
    let s;
    try{ s = await (await fetch(apiUrl('/api/clip/status'))).json(); }catch(e){ continue; }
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
      body: JSON.stringify({start: g.start, end: g.end, path: D.path})});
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
  const paths = [], errs = [];
  try{
    toast('正在导出 ' + list.length + ' 个回合…', 60000);
    for (let i = 0; i < list.length; i++){
      const g = list[i];
      try{
        const r = await fetch('/api/clip/start', {method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({start: g.start, end: g.end, path: D.path})});
        const j = await r.json();
        if (!j.ok){
          const msg = j.error || ('HTTP ' + r.status);
          errs.push(fmt(g.start) + '：' + msg);
          toast('第 ' + (i + 1) + ' 个导出失败：' + msg, 4000);
          continue;
        }
        const p = j.cached ? j.path : await pollClip();
        if (p){ paths.push(p); D.clipPaths[g.start] = p; }
        else errs.push(fmt(g.start) + '：导出未完成');
      }catch(e){
        errs.push(fmt(g.start) + '：' + e.message);
        toast('第 ' + (i + 1) + ' 个导出失败：' + e.message, 4000);
      }
    }
    if (!paths.length){
      return toast('导出失败：' + (errs[0] || '未知原因') +
        (errs.length > 1 ? '（共 ' + errs.length + ' 个回合失败）' : ''), 8000);
    }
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

/* 轨道几何：人标轨道在最上端、高度加倍（勾选「人标」时显示）；
   「机标」轨道紧跟其后，同样高度加倍：上半部发球画/死球画，下半部击球声。
   §2026-12-06：3 条 YLP 实验轨道高度加倍（16→32），声音频谱高度减半（120→60）；
   频谱是最后一条轨道，画布高度按几何收紧（见 fitCanvas），频谱直接贴住窗口底部。 */
function geom(){
  const gap = 4;
  let y = 10;
  const g = {};
  if (D.showMan){ g.man = {y, h: 32}; y += 32 + gap; }
  g.mix = {y, h: 32}; y += 32 + gap;
  g.px = [];
  for (let i = 0; i < 3; i++){ g.px.push({y, h: 32}); y += 32 + gap; }
  g.gdiff = {y, h: 16}; y += 16 + gap;
  g.gflow = {y, h: 16}; y += 16 + gap;
  g.spec = {y, h: 60}; y += 60 + 4;
  g.axis = y;
  return g;
}

function fitCanvas(){
  // 画布高度跟着轨道几何走：频谱是最后一条轨道，下面只留时间刻度那一行（20px），
  // 不再留几十~一百多像素的空白；切换「人标」轨道时要重新调用一次。
  const need = Math.round(geom().axis + 20);
  if (need > 0 && Math.round(parseFloat(cv.style.height) || 0) !== need){
    cv.style.height = need + 'px';
  }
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
  ctx.fillStyle = '#2a313a';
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

/* 球落轨道：倒三角（球往下落），橙色，和人标击球的红、机标击球（声音）的黄都分得开 */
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

function drawAutoLandLane(lane, list){
  ctx.fillStyle = '#8b97a6'; ctx.font = '10.5px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
  ctx.fillText('机标球落（声音）', 4, lane.y + lane.h / 2);
  ctx.fillStyle = 'rgba(255,255,255,.04)';
  ctx.fillRect(PADL, lane.y, Math.max(0, W - PADL - PADR), lane.h);
  if (!list || !list.length) return;
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  const r = Math.min(4.2, lane.h * 0.40);
  ctx.fillStyle = 'rgba(110,200,255,.95)';
  for (const t of list){
    if (typeof t !== 'number' || !isFinite(t) || t < t0 || t > t1) continue;
    const x = Math.round(xOf(t)) + .5, y = lane.y + lane.h * 0.18;
    ctx.beginPath();
    ctx.moveTo(x - r, y); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r * 1.7);
    ctx.closePath(); ctx.fill();
  }
}

function drawMarkLane(lane, list, label, col, autoList){
  ctx.fillStyle = '#8b97a6'; ctx.font = '10.5px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
  ctx.fillText(label, 4, lane.y + lane.h / 2);
  ctx.fillStyle = '#2a313a';
  ctx.fillRect(PADL, lane.y, Math.max(0, W - PADL - PADR), lane.h);
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  const draw = (arr, alpha) => {
    if (!arr || !arr.length) return;
    ctx.globalAlpha = alpha; ctx.fillStyle = col;
    for (const t of arr){
      if (typeof t !== 'number' || !isFinite(t) || t < t0 || t > t1) continue;
      const x = Math.round(xOf(t)) + .5;
      ctx.fillRect(x - 1.5, lane.y + 2, 3, lane.h - 4);
    }
    ctx.globalAlpha = 1;
  };
  draw(autoList, 0.42);   // 机标（实时）
  draw(list, 1);          // 人标（手工点击）
}

/* 合并轨道：上半部机标竖线，下半部人标三角 */
function laneBg(lane, label){
  ctx.fillStyle = '#8b97a6'; ctx.font = '11px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
  ctx.fillText(label, 4, lane.y + lane.h / 2);
  ctx.fillStyle = '#2a313a';                     // 轨道内部：灰色，和时间轴的黑底分开
  ctx.fillRect(PADL, lane.y, Math.max(0, W - PADL - PADR), lane.h);
  return lane.y + lane.h / 2;
}

function drawSplitLane(lane, label, machine, mcol){
  laneBg(lane, label);
  if (!machine || !machine.length) return;
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  const top = lane.y + 2, lineBot = lane.y + lane.h - 2;
  ctx.fillStyle = mcol;
  for (const h of machine){
    const t = hitTime(h);
    if (typeof t !== 'number' || !isFinite(t) || t < t0 || t > t1) continue;
    // 竖线从底部往上长：高度 = 该事件的信心（1 = 满格；旧数据没有信心时按满格画）
    const conf = Array.isArray(h) && isFinite(h[1])
      ? Math.min(1, Math.max(0, h[1])) : 1;
    const x = Math.round(xOf(t)) + .5;
    const hgt = Math.max(2, (lineBot - top) * conf);
    ctx.fillRect(x - 1, lineBot - hgt, 2, hgt);
  }
}

/* 人标轨道：分上下两层——上层发球/死球/练球，下层击球；三角为瘦长等腰三角形。
   背景：练球区间灰色，回合计时段红色（短回合深红、长回合浅红）。
   空心三角用更小的几何尺寸和更细的线宽，避免看起来比实心三角大。 */
function drawManLane(lane){
  laneBg(lane, '人标');
  // 练球区间：灰色背景
  for (const [a, b] of practiceMerged()) laneBar(a, b, lane, 'rgba(150,158,170,.16)', null);
  // 回合区间：短回合深红、长回合浅红（与列表/机标条同一套阈值）
  for (const [a, b] of D.manual){
    const fill = (b - a) >= SHORT_RALLY ? 'rgba(255,104,104,.26)' : 'rgba(116,20,28,.55)';
    laneBar(a, b, lane, fill, null);
  }
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  const topCy = lane.y + 8.5;                // 上层：发球 / 死球 / 练球
  const botCy = lane.y + lane.h - 8.5;       // 下层：击球 / 邻场击球
  for (const e of D.manEvents){
    if (e.t < t0 || e.t > t1) continue;
    const def = MAN_EVENT_TYPES[e.type];
    if (!def) continue;
    const upper = def.role === 'serve' || def.role === 'dead' ||
                  def.role === 'practice_start' || def.role === 'practice_end';
    const cy = upper ? topCy : botCy;
    // 高度保持不变、底边收窄：瘦长等腰三角形
    // 空心三角用略小的几何尺寸抵消描边外扩，避免看起来比实心三角大
    const hh = def.hollow ? 5.7 : 6.0;       // 半高
    const hw = def.hollow ? 1.9 : 2.5;       // 底边半宽
    const x = Math.round(xOf(e.t)) + .5;
    ctx.beginPath();
    if (e.type === 'dead' || e.type === 'practice_end'){   // 死球/练球结束：空心倒三角
      ctx.moveTo(x - hw, cy - hh); ctx.lineTo(x + hw, cy - hh); ctx.lineTo(x, cy + hh);
    } else {                         // 其余：正三角
      ctx.moveTo(x, cy - hh); ctx.lineTo(x - hw, cy + hh); ctx.lineTo(x + hw, cy + hh);
    }
    ctx.closePath();
    if (def.hollow){
      ctx.strokeStyle = def.color; ctx.lineWidth = 1; ctx.stroke();
    } else {
      ctx.fillStyle = def.color; ctx.fill();
    }
  }
}

/* 「机标」轨道：把机标回合、发球画、死球画、击球声合并成一条，图例照人标轨道：
   背景=回合区间（红），上层=发球画（空心正三角）/ 死球画（空心倒三角），
   下层=击球声（实心正三角）。 */
function drawMixLane(lane){
  laneBg(lane, '机标');
  // 机标回合：短回合深红、长回合浅红（与人标区间同一套阈值）
  for (const g of D.auto){
    const dur = g.end - g.start;
    const fill = dur >= SHORT_RALLY ? 'rgba(255,104,104,.26)' : 'rgba(116,20,28,.55)';
    laneBar(g.start, g.end, lane, fill, null);
  }
  // 检测中还没成为正式片段的进行中回合：浅红虚线框
  const live = (D.det && D.det.running) ? D.det.live : null;
  if (live){
    const covered = D.auto.some(g => Math.min(g.end, live.end) - Math.max(g.start, live.start) > 0.15);
    if (!covered && live.end > live.start){
      const xa = Math.max(xOf(live.start), PADL), xb = Math.min(xOf(live.end), W - PADR);
      if (xb > xa){
        ctx.fillStyle = 'rgba(255,104,104,.18)';
        ctx.fillRect(xa, lane.y, Math.max(1, xb - xa), lane.h);
        ctx.strokeStyle = 'rgba(255,140,140,.9)'; ctx.lineWidth = 1; ctx.setLineDash([4, 3]);
        ctx.strokeRect(xa + .5, lane.y + .5, Math.max(1, xb - xa - 1), lane.h - 1);
        ctx.setLineDash([]);
      }
    }
  }
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  const topCy = lane.y + 8.5;                // 上层：发球画 / 死球画
  const botCy = lane.y + lane.h - 8.5;       // 下层：击球声
  const tri = (t, cy, hollow, up, color) => {
    if (typeof t !== 'number' || !isFinite(t) || t < t0 || t > t1) return;
    const hh = hollow ? 5.7 : 6.0;
    const hw = hollow ? 1.9 : 2.5;
    const x = Math.round(xOf(t)) + .5;
    ctx.beginPath();
    if (up){ ctx.moveTo(x, cy - hh); ctx.lineTo(x - hw, cy + hh); ctx.lineTo(x + hw, cy + hh); }
    else   { ctx.moveTo(x - hw, cy - hh); ctx.lineTo(x + hw, cy - hh); ctx.lineTo(x, cy + hh); }
    ctx.closePath();
    if (hollow){ ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.stroke(); }
    else { ctx.fillStyle = color; ctx.fill(); }
  };
  for (const e of (D.gonsets || [])) tri(e && e[0], topCy, true, true, '#66bb6a');   // 发球画
  for (const e of (D.gdeads || []))  tri(e && e[0], topCy, true, false, '#66bb6a');  // 死球画
  for (const h of (D.ahitsConf || [])){                                             // 击球声
    const t = hitTime(h);
    tri(t, botCy, false, true, '#ef5350');
  }
}

function drawVhitSplit(lane){
  laneBg(lane, '击球画');
  if (!D.vscore.length && !(D.vevents || []).length){
    ctx.fillStyle = '#5b6573'; ctx.font = '10.5px "Segoe UI",sans-serif';
    ctx.fillText('未生成', 112, lane.y + lane.h / 2);
    return;
  }
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  const top = lane.y + 2, lineBot = lane.y + lane.h - 2;
  ctx.fillStyle = 'rgba(245,197,24,.95)';
  for (const h of (D.veventsConf || [])){
    const t = hitTime(h);
    if (typeof t !== 'number' || !isFinite(t) || t < t0 || t > t1) continue;
    const conf = Array.isArray(h) && isFinite(h[1])
      ? Math.min(1, Math.max(0, h[1])) : 1;
    const x = Math.round(xOf(t)) + .5;
    const hgt = Math.max(2, (lineBot - top) * conf);
    ctx.fillRect(x - 1, lineBot - hgt, 2, hgt);
  }
}

/* 「发球画」：只画帧差检出的发球——统一黄色竖线（与其他机标轨道一致）。 */
function drawServeLane(lane){
  laneBg(lane, '发球画');
  const gs = D.gonsets || [];
  if (!gs.length){
    ctx.fillStyle = '#5b6573'; ctx.font = '10.5px "Segoe UI",sans-serif';
    ctx.fillText('无发球', 112, lane.y + lane.h / 2);
    return;
  }
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  ctx.strokeStyle = 'rgba(245,197,24,.92)'; ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (const e of gs){
    const t = e[0];
    if (typeof t !== 'number' || !isFinite(t) || t < t0 || t > t1) continue;
    const x = Math.round(xOf(t)) + .5;
    ctx.moveTo(x, lane.y + 1); ctx.lineTo(x, lane.y + lane.h - 1);
  }
  ctx.stroke();
}

/* 「死球画」：地面活动连续安静 >=1 s 的时刻（灰白竖线）。
   机标回合用它切段：持续有邻场击球声但本场已经没人动时，按时死球结束本回合。 */
function drawDeadLane(lane){
  laneBg(lane, '死球画');
  const ds = D.gdeads || [];
  if (!ds.length){
    ctx.fillStyle = '#5b6573'; ctx.font = '10.5px "Segoe UI",sans-serif';
    ctx.fillText('无死球', 112, lane.y + lane.h / 2);
    return;
  }
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  ctx.strokeStyle = 'rgba(200,210,224,.92)'; ctx.lineWidth = 1.4;
  ctx.setLineDash([3, 2]);
  ctx.beginPath();
  for (const e of ds){
    const t = e[0];
    if (typeof t !== 'number' || !isFinite(t) || t < t0 || t > t1) continue;
    const x = Math.round(xOf(t)) + .5;
    ctx.moveTo(x, lane.y + 1); ctx.lineTo(x, lane.y + lane.h - 1);
  }
  ctx.stroke();
  ctx.setLineDash([]);
}
function drawComboLane(lane){
  laneBg(lane, '融合击球');
  const list = D.comboEvents || [];
  if (!list.length){
    ctx.fillStyle = '#5b6573'; ctx.font = '10.5px "Segoe UI",sans-serif';
    ctx.fillText('阈值 ' + HIT_CAL.thr.toFixed(2), 112, lane.y + lane.h / 2);
    return;
  }
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  const top = lane.y + 2, lineBot = lane.y + lane.h - 2;
  ctx.fillStyle = 'rgba(245,197,24,.95)';
  for (const [t, p] of list){
    if (t < t0 || t > t1) continue;
    const x = Math.round(xOf(t)) + .5;
    const hgt = Math.max(2, (lineBot - top) * Math.min(1, Math.max(0, p)));
    ctx.fillRect(x - 1, lineBot - hgt, 2, hgt);
  }
}

function drawPeopleLane(lane){
  laneBg(lane, '人形检测');
  const list = D.gpeople || [];
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  if (!list.length){
    ctx.fillStyle = '#5b6573'; ctx.font = '10.5px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
    ctx.fillText('开始机标扫描后显示人数', PADL + 4, lane.y + lane.h / 2);
    return;
  }
  const top = lane.y + 2, bot = lane.y + lane.h - 1;
  const cols = new Map();
  let maxN = 1;
  for (const [t, boxes] of list){
    if (t < t0 || t > t1) continue;
    const n = (boxes || []).length;
    if (n > maxN) maxN = n;
    cols.set(Math.round(xOf(t)), n);
  }
  if (cols.size){
    const xs = [...cols.keys()].sort((a, b) => a - b);
    ctx.beginPath();
    ctx.moveTo(xs[0], bot);
    for (const x of xs) ctx.lineTo(x, bot - (bot - top) * (cols.get(x) / maxN));
    ctx.lineTo(xs[xs.length - 1], bot);
    ctx.closePath();
    ctx.fillStyle = 'rgba(255,159,67,.28)'; ctx.fill();
    ctx.strokeStyle = 'rgba(255,159,67,.95)'; ctx.lineWidth = 1.1; ctx.stroke();
  }
  ctx.fillStyle = '#8b97a6'; ctx.font = '10.5px "Segoe UI",sans-serif';
  ctx.textBaseline = 'middle';
  ctx.fillText('最多 ' + maxN + ' 人', 112, lane.y + lane.h / 2);
}

function drawPoseExpLane(lane, i){
  const m = POSE_META[i];
  laneBg(lane, m.lane || m.label);
  if (!D.pexp){ if (!_pexpLoading && !D.pexpFailed) ensurePoseExp(); return; }
  const list = (D.pexp && D.pexp.people) ? (D.pexp.people[m.key] || []) : [];
  if (!list.length){
    ctx.fillStyle = '#5b6573'; ctx.font = '10.5px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
    ctx.fillText('勾选 debug 里的姿态实验加载第二步数据', PADL + 4, lane.y + lane.h / 2);
    return;
  }
  ensurePoseWrist();
  const sig = (D.pexpWrist && D.pexpWrist[m.key]) || [];
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  const top = lane.y + 2, bot = lane.y + lane.h - 1;
  if (sig.length){
    let maxS = 1e-6;
    for (const q of sig) if (q[1] > maxS) maxS = q[1];
    let started = false, lastX = null;
    ctx.beginPath();
    for (const [t, v] of sig){
      if (t < t0 || t > t1) continue;
      const x = xOf(t);
      const y = bot - Math.min(1, v / maxS) * (bot - top);
      if (!started){ ctx.moveTo(x, bot); ctx.lineTo(x, y); started = true; }
      else ctx.lineTo(x, y);
      lastX = x;
    }
    if (started){
      if (lastX != null) ctx.lineTo(lastX, bot);
      ctx.closePath();
      ctx.fillStyle = m.color + '33'; ctx.fill();
      ctx.strokeStyle = m.color; ctx.lineWidth = 1.1; ctx.stroke();
    }
    // 脚点超限：用该变体自己的追踪结果标红
    const tr = ensureVariantTracks(m.key);
    let nBad = 0;
    const badCols = new Set();
    const tEnd = (D.pexp && D.pexp.t1) ? D.pexp.t1 : 10;
    for (const [t, , viol] of ((tr && tr.foot) || [])){
      if (t > tEnd) break;
      if (!viol) continue;
      nBad++;
      badCols.add(Math.round(xOf(t)));
    }
    ctx.fillStyle = 'rgba(255,59,48,.95)';
    for (const x of badCols) ctx.fillRect(x - 1, lane.y + 1, 2, lane.h - 2);
    ctx.fillStyle = '#8b97a6'; ctx.font = '10.5px "Segoe UI",sans-serif';
    ctx.textBaseline = 'middle';
    ctx.fillText('腕速峰 ' + maxS.toFixed(1) + ' · 脚点超限 ' + nBad,
                 112, lane.y + lane.h / 2);
    return;
  }
  const cols = new Map();
  const maxN = 4;
  for (const row of list){
    const t = row[0];
    if (t < t0 || t > t1) continue;
    cols.set(Math.round(xOf(t)), (row[1] || []).length);
  }
  if (cols.size){
    const xs = [...cols.keys()].sort((a, b) => a - b);
    ctx.beginPath();
    ctx.moveTo(xs[0], bot);
    for (const x of xs) ctx.lineTo(x, bot - (bot - top) * Math.min(1, cols.get(x) / maxN));
    ctx.lineTo(xs[xs.length - 1], bot);
    ctx.closePath();
    ctx.fillStyle = m.color + '44'; ctx.fill();
    ctx.strokeStyle = m.color; ctx.lineWidth = 1.1; ctx.stroke();
  }
  ctx.fillStyle = '#8b97a6'; ctx.font = '10.5px "Segoe UI",sans-serif';
  ctx.textBaseline = 'middle';
  ctx.fillText('第二步实验', 112, lane.y + lane.h / 2);
}

/* 轨道离屏缓存：播放时只有播放头在动，轨道内容不变。
   整片视图下每条轨道有 1.8 万个点，逐帧重画全部轨道约 12 ms，
   会把主线程占满导致视频掉帧；签名不变时直接贴缓存图。 */
const laneCache = new Map();
function laneCached(key, lane, sig, fn){
  let e = laneCache.get(key);
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const h = Math.max(1, Math.round(lane.h));
  const cw = Math.max(1, Math.round(W * dpr));
  const ch = Math.max(1, Math.round(h * dpr));
  if (!e){
    e = { cv: document.createElement('canvas'), ctx: null, cw: 0, ch: 0, sig: null };
    laneCache.set(key, e);
  }
  if (e.cw !== cw || e.ch !== ch){
    e.cv.width = cw; e.cv.height = ch;
    e.cw = cw; e.ch = ch; e.sig = null;
    e.ctx = e.cv.getContext('2d');
  }
  let same = !!e.sig && e.sig.length === sig.length;
  if (same){
    for (let i = 0; i < sig.length; i++){
      if (e.sig[i] !== sig[i]){ same = false; break; }
    }
  }
  if (!same){
    const c2 = e.ctx;
    c2.setTransform(1, 0, 0, 1, 0, 0);
    c2.clearRect(0, 0, cw, ch);
    c2.setTransform(dpr, 0, 0, dpr, 0, -lane.y * dpr);
    const prev = ctx;
    ctx = c2;
    try { fn(); } finally { ctx = prev; }
    e.sig = sig.slice();
  }
  ctx.drawImage(e.cv, 0, lane.y, W, h);
}

function drawGroundLane(lane, label, list, color){
  laneBg(lane, label);
  list = list || [];
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  if (!list.length){
    ctx.fillStyle = '#5b6573'; ctx.font = '10.5px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
    ctx.fillText('开始机标扫描后显示', PADL + 4, lane.y + lane.h / 2);
    return;
  }
  const top = lane.y + 2, bot = lane.y + lane.h;
  // 每个像素列取最大值，避免采样点过密
  const cols = new Map();
  for (const [t, s] of list){
    if (t < t0 || t > t1) continue;
    const x = Math.round(xOf(t));
    const v = cols.get(x);
    if (v == null || s > v) cols.set(x, s);
  }
  if (cols.size){
    const xs = [...cols.keys()].sort((a, b) => a - b);
    const vals = [...cols.values()].sort((a, b) => a - b);
    // 按可见区间的 95 分位自适应纵轴，弱信号时也能看清起伏
    const scale = Math.max(0.05, vals[Math.min(vals.length - 1, Math.floor(vals.length * 0.95))]);
    ctx.beginPath();
    ctx.moveTo(xs[0], bot);
    for (const x of xs) ctx.lineTo(x, bot - (bot - top) * Math.min(1, cols.get(x) / scale));
    ctx.lineTo(xs[xs.length - 1], bot);
    ctx.closePath();
    ctx.globalAlpha = 0.30; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha = 1;
    ctx.strokeStyle = color; ctx.lineWidth = 1.1; ctx.stroke();
  }
}

function drawSpecLane(lane){
  ctx.fillStyle = '#8b97a6'; ctx.font = '10.5px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
  ctx.fillText('声音频谱', 4, lane.y + lane.h / 2);
  ctx.fillStyle = 'rgba(255,255,255,.04)';
  ctx.fillRect(PADL, lane.y, Math.max(0, W - PADL - PADR), lane.h);
  if (!D.specImg || !(D.specDur > 0)) return;
  const dur = D.specDur, IW = D.specImg.width, IH = D.specImg.height;
  const t0 = Math.max(0, D.view0), t1 = Math.min(dur, D.view0 + D.span);
  if (t1 <= t0) return;
  const sx = t0 / dur * IW, sw = Math.max(1, (t1 - t0) / dur * IW);
  const dx = xOf(t0), dw = Math.max(1, xOf(t1) - xOf(t0));
  ctx.save();
  ctx.beginPath(); ctx.rect(PADL, lane.y, W - PADL - PADR, lane.h); ctx.clip();
  ctx.drawImage(D.specImg, sx, 0, sw, IH, dx, lane.y, dw, lane.h);
  ctx.restore();
  ctx.strokeStyle = 'rgba(0,0,0,.55)';
  ctx.strokeRect(PADL, lane.y, W - PADL - PADR, lane.h);
  // 纵轴频率刻度（和表格里的频谱图一致：下 0，上 16 kHz；亮度=能量）。
  // 轨道矮时（60px）只标 0/8/16 kHz，避免 5 个刻度挤在一起。
  ctx.font = '9px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
  const khzTicks = lane.h >= 90 ? [0, 4, 8, 12, 16] : [0, 8, 16];
  for (const khz of khzTicks){
    const yy = lane.y + lane.h * (1 - khz / 16);
    const ty = Math.min(lane.y + lane.h - 6, Math.max(lane.y + 6, yy));
    ctx.fillStyle = 'rgba(0,0,0,.55)'; ctx.fillRect(PADL, ty - 6, 22, 12);
    ctx.fillStyle = '#dfe6ee'; ctx.fillText(khz + 'k', PADL + 2, ty);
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
  if (D.det){
    const pr = D.det.processed;
    if (D.det.running){
    // 已扫过的区间：一律按作业自己的扫描段来画。
    // （旧写法假设「先扫 [起点,片尾] 再回 [0,起点]」两段，
    //   缺口调度把缺口按播放头切成两段后就不准了。）
    let ranges;
    if (D.det.passes && D.det.passes.length){
      const pi = D.det.pass_i || 0;
      ranges = D.det.passes.map((p, i) =>
        i < pi ? p : (i === pi ? [p[0], pr] : null)).filter(Boolean);
    } else {
      ranges = (D.det.pass_i || 0) >= 1
        ? [[D.det.start, D.det.end], [0, pr]]
        : [[D.det.start, pr]];
    }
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
    }
  }

  // 人标轨道（仅在勾选「人标」时显示）：六类事件用不同颜色的三角形表示
  if (G.man) laneCached('man', G.man,
    [D.showMan, D.view0, D.span, D.duration, D.manual, (D.manual || []).length,
     D.manEvents, (D.manEvents || []).length], () => drawManLane(G.man));

  // 机标轨道：机标回合（红底）+ 发球画 + 死球画 + 击球声
  laneCached('mix', G.mix,
    [D.view0, D.span, D.duration, D.auto, (D.auto || []).length,
     D.gonsets, (D.gonsets || []).length, D.gdeads, (D.gdeads || []).length,
     D.ahitsConf, (D.ahitsConf || []).length,
     D.det && D.det.live, D.det && D.det.running], () => drawMixLane(G.mix));

  for (let i = 0; i < 3; i++){
    laneCached('px' + i, G.px[i],
      [i, D.view0, D.span, D.duration, D.pexp, D.pexpWrist, D.vtracks],
      () => drawPoseExpLane(G.px[i], i));
  }
  laneCached('gdiff', G.gdiff,
    [D.view0, D.span, D.duration, D.gdiff, (D.gdiff || []).length],
    () => drawGroundLane(G.gdiff, '地面活动（帧差）', D.gdiff, '#3b82f6'));
  laneCached('gflow', G.gflow,
    [D.view0, D.span, D.duration, D.gmov, (D.gmov || []).length],
    () => drawGroundLane(G.gflow, '地面活动（位移）', D.gmov, '#a855f7'));
  laneCached('spec', G.spec,
    [D.view0, D.span, D.duration, D.specImg, D.specDur], () => drawSpecLane(G.spec));

  // 机标数据轨道的进展位置（不再画随播放走的播放头）。
  // 必须画在轨道背景之后：轨道底色是灰色，先画会被盖住。
  const pr = D.det ? D.det.processed : 0;
  const marks = [
    [D.det && D.det.processed_motion, G.mix, '#c8d2e0'],
    [pr, G.mix, '#f5c518'],
    [pr, G.spec, '#f5c518'],
  ];
  for (const [pt, lane, col] of marks){
    if (pt == null || !lane || !(pt > 0)) continue;
    if (!(pt >= D.view0 - 0.5 && pt <= D.view0 + D.span + 0.5)) continue;
    const xe = xOf(pt);
    ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(xe, lane.y - 2); ctx.lineTo(xe, lane.y + lane.h + 2); ctx.stroke();
    ctx.setLineDash([]);
  }

  // 信号轨道（击球声强度 / 画面运动量两条原始曲线）已按用户要求从时间轴撤掉：
  // 勾选框和绘图都删了，D.hits / D.motion 仍照旧采集，留着以后核对用。

  // 「击球画」：上半部曲线/峰点（机标），下半部三角（人标）

  // 悬停
  if (hoverX !== null && hoverX > PADL && hoverX < W - PADR){
    ctx.strokeStyle = 'rgba(255,255,255,.2)';
    ctx.beginPath(); ctx.moveTo(Math.round(hoverX) + .5, 6); ctx.lineTo(Math.round(hoverX) + .5, G.axis); ctx.stroke();
    // 鼠标所在时间（HH:MM:SS.cc）：跟着竖线走的浮标
    const th = tOf(hoverX);
    if (isFinite(th) && th >= 0){
      const txt = fmtHMSC(th);
      ctx.font = '11px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
      const tw = ctx.measureText(txt).width;
      let bx = hoverX + 6;
      if (bx + tw + 10 > W - PADR) bx = hoverX - tw - 16;
      const by = 2, bh = 16;
      ctx.fillStyle = 'rgba(15,20,26,.92)';
      ctx.strokeStyle = 'rgba(255,255,255,.22)'; ctx.lineWidth = 1;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(bx, by, tw + 10, bh, 3);
      else ctx.rect(bx, by, tw + 10, bh);
      ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#eaf2ff';
      ctx.fillText(txt, bx + 5, by + bh / 2 + .5);
    }
  }

  // 播放头（实线，跟播放画面联动）
  const tp = video.currentTime || 0;
  if (tp >= D.view0 && tp <= D.view0 + D.span){
    const x = xOf(tp);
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
  if (e.button === 2) return;              // 右键在 contextmenu 里单独处理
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
  if (e.button === 2) return;
  if (moved < 4 && x > PADL && D.path){
    const G = geom();
    const inLane = ln => ln && y >= ln.y - 3 && y <= ln.y + ln.h + 3;
    // 「人标」轨道：左键点空白/已有标注都弹菜单
    if (D.showMan && inLane(G.man)){
      openManMenu(tOf(x), x, e.clientX, e.clientY);
      return;
    }
    // 其它轨道不再支持人标：点击只是定位（不改变当前列表）
    D.playTo = null;
    if (D.det && D.det.running && D.follow){
      D.follow = false;
      toast('已暂停画面跟随（检测仍在继续）', 2000);
    }
    menu.style.display = 'none';
    video.currentTime = Math.max(0, Math.min(D.duration, tOf(x)));
    D.userSeekHold = true;     // 点时间轴定位：同样先尊重用户落点，进入回合后再恢复跳过
  }
});
/* 时间轴右键：只在「人标」轨道上弹菜单（增/改/删），其它位置什么都不做 */
cv.addEventListener('contextmenu', e => {
  e.preventDefault();
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  const G = geom();
  if (!D.path || !D.showMan || x < PADL || !G.man ||
      y < G.man.y - 3 || y > G.man.y + G.man.h + 3){
    menu.style.display = 'none';
    return;
  }
  openManMenu(tOf(x), x, e.clientX, e.clientY);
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

/* ---------- 播放时跳过回合间 / 后台检测 ---------- */
function inAnyRally(t, rs){
  return rs.some(g => t >= g.start - 0.05 && t <= g.end + 0.02);
}
function maybeSkipIdle(force){
  if (!D.path || !D.skipIdle) return;
  if (D.fpsMode) return;                         // 逐帧核对时不跳回合间
  if (!force && video.paused) return;
  if (D.playTo != null) return;                  // 点列表「播完这一回合」时不打扰
  if (Date.now() - D.lastSeekAt < 700) return;   // 刚手动拖过，先顺着用户
  const rs = effectiveRallies();
  if (!rs.length) return;
  const t = video.currentTime || 0;
  if (inAnyRally(t, rs)){ D.userSeekHold = false; return; }
  // 用户刚手动把播放头放到回合间（比如拖到 0 秒）：先按用户的位置走，
  // 等播放进入某个回合后再恢复「跳过回合间」，避免拖到 0 秒立刻被弹到第一个回合。
  if (D.userSeekHold) return;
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
/* 播放时：把播放位置报给服务端，由服务端按「缺口」调度机标。
   规则（服务端）：盯着「当前播放位置后面 0~30s」有没有机标数据缺口，
   有就切过去补，补完跳下一个缺口，直到整片补齐。 */
function maybeStartBgDetect(){
  if (!D.path) return;
  reportPlayhead(video.currentTime || 0, true, true);   // resume：解除之前「终止」的禁令
  pollDetect();
}
video.addEventListener('play', () => {
  // 别的入口（点列表、批量播放）直接 video.play()：退出逐帧，按倍速正常播
  if (D.fpsMode){ const r = D.rate || 1; fpsModeExit(); setRate(r); }
  maybeSkipIdle(true); maybeStartBgDetect();
});
video.addEventListener('pause', () => {
  // 用户按了暂停：立刻交还画面控制权。
  // 机标照跑，但绝不能继续把播放头往扫描进度上拽（那是劫持播放）。
  // D.selfPause = 程序自己发的 pause（前台机标会主动暂停画面）→ 不算用户接管。
  if (!D.selfPause){
    D.follow = false;
    seekTarget = null;               // 丢掉排队中的自动定位
  }
  reportPlayhead(video.currentTime || 0, false);
});
video.addEventListener('timeupdate', () => {
  if (video.paused) return;
  reportPlayhead(video.currentTime || 0, true);
});
/* 播放条上的三个筛选复选框：
   回合 = 只播回合（跳过回合间），长回合 = 只播 ≥5s 的回合，人工 = 人工标注优先 */
function savePlayFilters(){
  try{
    localStorage.setItem('tl.playRally', D.skipIdle ? '1' : '0');
    localStorage.setItem('tl.playLong', D.skipShort ? '1' : '0');
    // 新键：旧版「人工」默认未选中，会把 '0' 写进老键；这里换键保证缺省选中
    localStorage.setItem('tl.playManual2', D.useManual ? '1' : '0');
  }catch(_) {}
}
$('playRally').onchange = e => {
  D.skipIdle = e.target.checked;
  // 长回合是回合的子集：取消「回合」时一并取消「长回合」
  if (!D.skipIdle && D.skipShort){ D.skipShort = false; $('playLong').checked = false; }
  D.userSeekHold = false;        // 用户主动开启「跳过回合间」：以跳过为准
  savePlayFilters(); renderList(); draw();
  if (D.skipIdle) maybeSkipIdle(true);
};
$('playLong').onchange = e => {
  D.skipShort = e.target.checked;
  // 勾选「长回合」自动勾选「回合」
  if (D.skipShort && !D.skipIdle){ D.skipIdle = true; $('playRally').checked = true; }
  D.userSeekHold = false;        // 用户主动开启「跳过回合间」：以跳过为准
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
  // 「人工」缺省选中：没存过就按选中处理，用户取消后才记住 0
  D.useManual  = localStorage.getItem('tl.playManual2') !== '0';
  D.preservePitch = localStorage.getItem('tl.preservePitch') !== '0';
  const _sv = localStorage.getItem('tl.slowVariant');
  if (['crisp','mixed','smooth','long'].includes(_sv)) D.slowVariant = _sv;
  const _rv = parseFloat(localStorage.getItem('tl.rate'));
  if (RATES.includes(_rv)) D.rate = _rv;
}catch(_){ D.skipIdle = true; D.skipShort = true; D.useManual = true; }
$('playRally').checked = D.skipIdle;
$('playLong').checked = D.skipShort;
$('playManual').checked = D.useManual;
$('pitchChk').checked = D.preservePitch;
$('slowVariant').value = D.slowVariant;
/* 回合列表底部：选择用哪套机标回合算法填列表（auto=本程序机标） */
try{
  const _la = localStorage.getItem('tl.listAlgo');
  if (_la === 'auto' || _la === 'friend-classic' || _la === 'friend-two') D.listAlgo = _la;
}catch(_){}
$('listAlgoSel').value = D.listAlgo;
$('listAlgoSel').onchange = e => {
  const v = e.target.value;
  D.listAlgo = (v === 'friend-classic' || v === 'friend-two') ? v : 'auto';
  try{ localStorage.setItem('tl.listAlgo', D.listAlgo); }catch(_){}
  if (D.listAlgo !== 'auto'){
    D.friendMode = D.listAlgo === 'friend-two' ? 'two' : 'classic';
    if (D.path) loadFriendRallies(false);
  }
  D.selected.clear();
  renderList(); draw();
};
/* 恢复上次的音量与静音状态；速度在 setRate 里统一套用（含标签与菜单高亮） */
try{
  const _vv = parseFloat(localStorage.getItem('tl.volume'));
  const _vm = localStorage.getItem('tl.muted') === '1';
  if (isFinite(_vv)) video.volume = Math.max(0, Math.min(1, _vv));
  video.muted = _vm || video.volume === 0;
}catch(_){}
D.userMuted = video.muted;
$('vol').value = video.muted ? 0 : video.volume;
syncVolIcon();
setRate(D.rate);
renderList();

/* ---------- 位置记忆 ---------- */
function saveSoon(force){
  const now = Date.now();
  if (!force && now - D.lastSave < 2500) return;
  D.lastSave = now;
  if (!D.path) return;
  saveCurState();                 // 当前列表 / 当前视频下标随播放进度一起记住
  // auto / detectedUntil 由服务端维护（检测作业与清空接口），前端只记播放位置，
  // 避免多个标签页互相覆盖检测结果
  fetch('/api/state', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({time: video.currentTime || 0, viewStart: D.view0, viewSpan: D.span,
                          path: D.path})})
    .catch(() => {});
}
setInterval(() => saveSoon(), 3000);
/* 1fps 逐帧每秒 seek 一次，不必每次都把播放位置写回服务端 */
video.addEventListener('seeked', () => { if (!(D.det && D.det.running) && !D.fpsMode) saveSoon(true); });
window.addEventListener('beforeunload', () => {
  if (!D.path) return;
  saveCurState();
  try{
    navigator.sendBeacon('/api/state', new Blob([JSON.stringify({
      time: video.currentTime || 0, viewStart: D.view0, viewSpan: D.span, path: D.path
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
    // 每个标签页记住自己打开的视频（sessionStorage 按标签页隔离），
    // 这样两个网页各自刷新都不会被另一个网页「最后打开的视频」顶掉。
    let tabPath = '';
    try{ tabPath = sessionStorage.getItem('tn_tab_path') || ''; }catch(e){}
    const s = await (await fetch('/api/state')).json();
    const want = tabPath || (s.open && s.path ? s.path : (s.last || ''));
    if (want){
      const info = await (await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({path: want})})).json();
      if (!info.cancelled) applyOpen(info); else if (info.error) toast(info.error);
    }
  }catch(e){}
})();
