
'use strict';

const $ = id => document.getElementById(id);
const video = $('v'), cv = $('cv');
let ctx = cv.getContext('2d');
/* 0.25× 保音高慢放音轨（声明放前面：音量初始化会用到 slowAudActive） */
const slowAud = $('slowAudio');
const SLOW_RATE = 0.25;
const SLOW_FACTOR = 1 / SLOW_RATE;      // 慢放文件长度 = 原片 × 4
let slowAudActive = false, slowAudUrl = '', slowAudTimer = null;
/* 当前项目的摘要（服务端才是真相）。★ 声明必须在这儿：renderList 要读 PROJ.open
   判断「空项目」，而 renderList 比后面那段项目代码更早可能被执行，放那儿会撞 TDZ。 */
let PROJ = {open: false, name: '', path: '', main: '', dirty: false};
const D = {
  path: null, name: '', duration: 0, token: null, proxyToken: null,
  fps: 30, rate: 1,
  fpsMode: false,     // 速度档「1fps」：不是倍速，而是每秒推进一帧（见 setFpsMode）
  fpsPlay: false,     // 1fps 模式下是否正在推进（视频元素本身是暂停的）
  manual: [], auto: [], manEvents: [], showMan: false,
  view0: 0, span: 600, spanFull: true,   // spanFull：没手动缩放过 → 始终显示全部轨道范围
  tlFold: false,      // 时间轴折叠（收起所有轨道，只留标题栏；见 applyTlFold）
  vbtn: [],           // 「视频」标题行上「+」/「偏移调整」的命中矩形（每次重绘重建）
  vname: [],          // 视频轨道名的命中矩形（名字被「…」截断时 hover 显示全名，见 vnameAt）
  vhover: null,       // 鼠标停在哪颗标题行小按钮上（'+' / '偏移调整' / null）
  offAdj: false,      // 「偏移调整」：勾上才允许左右拖动轨道改偏移（防止误拖；每次开项目重置为不勾）
  trkHot: null,       // 鼠标停在哪条轨道的哪个图标上（{kind,i} / null，见 trackCtrlHit）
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
  tlHold: false,             // 拖主轨后重载信号期间：禁止 gateAutoRounds 重算回合
  hits: [], motion: [],      // 检测过程中回传的击球声/运动量曲线（时间轴时间）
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
  gdiff: [],                 // 俯视灰度差分 [[时间, 0~1], ...]（发球检测用）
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
  slowVariant: 'crisp',      // 慢放音色（rubberband 参数）：crisp/mixed/smooth/long
  /* 多视频轨道：tracks[0] 恒为主视频（可删：删掉由第二轨继承）。每条轨道都能有多条
     场地标定；机标只认主轨第一条（courts[0]），其余只影响裁剪 / 显示。
     offset = 该视频自己的 0:00 落在时间轴上的位置（秒，可负）。 */
  tracks: [], tdrag: null, trackCell: [], courtPick: null, courtTrack: 0, ph: null, thumbTick: 0,
  courtMove: null,           // 「移动球场标定」：{i, k, x}，等鼠标点左右落点（改生效时间）
  /* 项目时钟：主视频没有内容的区间，由它按墙钟推进播放头（见 clockTick） */
  clk: {on: false, t: 0, wall: 0, raf: 0, rep: 0, playTry: 0},
  alignBusy: null            // 正在对齐哪条轨道（轨道下标 / null）；对齐图标据此置灰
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
/* 播放进度条显示的是「项目时间」（独立时钟）：跨所有视频轨道，
   第一视频只占时间轴上的一段。 */
function syncTimeBar(){
  const r = tlRange();
  const ph = dragTime != null ? dragTime : phNow();
  $('vtime').textContent = fmtHMSC(Math.max(0, ph));
  $('vremain').textContent = '-' + fmtHMSC(Math.max(0, r[1] - ph));
  const bar = $('seekbar');
  const dur = Math.max(0.001, r[1] - r[0]);
  bar.value = Math.round(Math.max(0, Math.min(1, (ph - r[0]) / dur)) * 1000);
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
  // 回合时间与播放头都是时间轴时间；片头/片尾用主视频在时间轴上的区间
  const lo = mainLo(), hi = mainHi();
  const raw = list.map(g => ({a: g.start, b: g.end}));
  list.forEach((g, i) => {
    let a = Math.max(lo, g.start - RALLY_PAD);
    let b = Math.min(hi, g.end + RALLY_PAD);
    if (i > 0){
      const m = (raw[i - 1].b + raw[i].a) / 2;
      a = Math.min(Math.max(a, m), g.start);
    }
    if (i < list.length - 1){
      const m = (raw[i].b + raw[i + 1].a) / 2;
      b = Math.max(Math.min(b, m), g.end);
    }
    g.start = +Math.max(lo, a).toFixed(2);
    g.end = +Math.min(hi, b).toFixed(2);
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
  const t = phNow();                     // 回合 / 击球都是时间轴时间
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
  const tt = phNow();                           // 时间轴时间（可超出第一视频）
  const v0 = D.view0, v1 = v0 + D.span;
  if (tt >= v0 && tt <= v1){ D.viewAuto = true; return; }
  if (!D.viewAuto) return;
  const r = tlRange();
  if (D.span >= (r[1] - r[0]) - 0.01){ D.view0 = r[0]; return; }
  const frac = tt < v0 ? 0.08 : 0.92;
  D.view0 = Math.max(r[0], Math.min(r[1] - D.span, tt - D.span * frac));
}

/* 播放/暂停图标切换 */
function syncPlayBtn(){
  // 1fps 模式下视频元素本身是暂停的，按钮要跟「是否在逐帧推进」走；
  // 项目时钟在跑时 video 也是暂停的，同样是「正在播放」
  const paused = D.fpsMode ? !D.fpsPlay : !projectPlaying();
  $('playIcon').style.display = paused ? 'block' : 'none';
  $('pauseIcon').style.display = paused ? 'none' : 'block';
  $('playBtn').title = (paused ? '播放' : '暂停') + ' (空格)';
  $('playBtn').setAttribute('aria-label', paused ? '播放' : '暂停');
}
/* 播放窗口的播放键开始播放时，按「回合 / 长回合」复选框确定当前列表：
   未勾「回合」= 整片一条；勾了 = 全部（长）条目，按时间排序（没有就是空列表）。 */
function beginOverlayPlayback(){
  if (!D.path) return;
  const p = phNow();                                   // 时间轴时间（标注时间基）
  D.batch = null;
  let kind = 'whole';
  let list = [{start: mainLo(), end: mainHi(), duration: D.duration || 0, _whole: true}];
  if (D.skipIdle){
    kind = 'time';
    list = effectiveRallies().map(g => Object.assign({}, g));
  }
  // 尽量维持原当前视频与原进度
  const m = remapCurrentVideo(list, p);
  D.curKind = kind; D.curList = list; D.curI = m.i;
  D.playTo = null;
  if (Math.abs(m.t - p) > 0.03){
    D.autoSeekTo = m.t - OFF0();       // 程序自己夹紧进度，不算用户改位置（seeked 比的是视频本地时间）
    seekProject(m.t);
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
  if (projectPlaying()) projectPause(); else projectPlay();
}
/* overlay 播放键：开始播放时按「回合 / 长回合」复选框确定当前列表，
   再把原当前视频与原进度尽量映射过去；暂停时只暂停，不改变列表。 */
function overlayPlayToggle(){
  if (D.fpsMode){ fpsToggle(); return; }
  if (projectPlaying()){ projectPause(); return; }
  // 播放头在主视频之外（副机位更长 / 第一视频偏移）：直接走项目时钟，
  // 不要走 beginOverlayPlayback —— 那会把播放头按主视频的回合表拉回去。
  const tt = phNow(), lo = mainLo(), hi = mainHi();
  if (tt >= hi - 0.05 || tt < lo - 1e-3){ clockStart(tt); return; }
  beginOverlayPlayback();
  projectPlay();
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
  if (!D.path) return;
  const r = tlRange();
  dragTime = r[0] + (+e.target.value / 1000) * (r[1] - r[0]);   // 项目时间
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
  seekProject(t);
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
  /* 时间轴第一轨的小喇叭画的是 tr.muted（见 draw 的轨道栏）：
     主轨没有自己的独立状态，永远跟播放条这条真实状态走。
     否则会出现「图标显示有声音、实际已静音」或反过来。 */
  if (D.tracks && D.tracks[0] && D.tracks[0].muted !== muted){
    D.tracks[0].muted = muted;
    if (typeof draw === 'function'){
      try { draw(); } catch(_){}
    }
  }
}
/* 记住音量与静音状态（localStorage，跨视频、跨刷新生效） */
function saveVolState(){
  try{
    localStorage.setItem('tl.volume', String(video.volume));
    localStorage.setItem('tl.muted', D.userMuted ? '1' : '0');
  }catch(_){}
  saveUISoon(600);          // 音量 / 静音也进项目文件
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
/* 速度档位：与弹出菜单一致，+/- 在这个序列里前后跳一档
   （0.1× 是最慢一档，再往慢按 - 就进 1fps 逐帧） */
const RATES = [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 4, 8];
/* 交叉淡化补帧只对 0.25~0.75× 有意义：一帧只停 40~130 ms，浏览器会把同一源帧重复显示，
   淡化能把跳动糊平。0.1× 一帧要停 1/3 秒，淡化只会把相邻两帧糊成重影（击球点更难看清），
   所以 0.1× 不启用。 */
function smoothWanted(rate){ return rate < 1 && rate >= 0.2; }
function setRate(rate){
  /* 改速前先记住「画面是不是在往前走」：
     1fps 逐帧时 video 元素本身是暂停的（靠 1 秒定时器推帧），用户看到的却是在放。
     改速必须先退出逐帧，退出后 video 仍是暂停状态——不接回去就会出现
     「速度标签变了、画面却不动」（从 1fps 按 + 回 0.25× 就是这样）。 */
  const wasPlaying = D.fpsMode ? !!D.fpsPlay : projectPlaying();
  fpsModeExit();                       // 选任何倍速都退出「1fps 逐帧」
  D.rate = rate;
  video.playbackRate = rate;
  // 有的浏览器把 playbackRate 钳在最慢 0.25×（Firefox），回读一次别让标签骗人
  const applied = video.playbackRate;
  if (applied > 0 && Math.abs(applied - rate) > 0.005){
    toast('这个浏览器最慢只能到 ' + applied + '×', 3000);
    rate = applied; D.rate = applied;
  }
  try{ localStorage.setItem('tl.rate', String(rate)); }catch(_){}
  saveUISoon(600);                     // 速度也进项目文件
  // 只有勾选「保音高」才做音高保持：≥0.5× 用浏览器自带（可用），
  // 0.25× 用服务端生成的 rubberband 慢放音轨（浏览器自带在 4× 拉伸下会吞样本）。
  const pp = !!D.preservePitch;
  try { video.preservesPitch = pp && rate >= 0.5; } catch(e){}
  try { video.webkitPreservesPitch = pp && rate >= 0.5; } catch(e){}
  $('speedLabel').textContent = String(rate) + '×';
  document.querySelectorAll('.vb-pop.speedpop button')
    .forEach(b => b.classList.toggle('on', Math.abs(+b.dataset.rate - rate) < 1e-3));
  if (smoothWanted(rate)) smoothEnable(); else smoothDisable();
  // 0.25×：勾选保音高时后台生成/使用慢放音轨；未勾选就用视频自带声音（连贯但降调）
  if (rate === SLOW_RATE && pp && slowAudioSupported()) ensureSlowAudio();
  else stopSlowAudio();
  // 原来在放（含 1fps 逐帧推进）→ 改速后接着放；原本就暂停的不自动开播。
  // 项目时钟在跑时它自己会按新倍速推进（D.rate），这里不要另起一个播放。
  if (wasPlaying && !D.clk.on && video.paused) video.play().catch(() => {});
}

/* ---------- 1fps 逐帧播放 ----------
   浏览器把 playbackRate 钳在 [0.0625, 16]（Chrome）/ [0.25, 5]（Firefox），
   30 fps 视频的「1 帧/秒」= 0.033× 根本到不了（会被钳到约 2 帧/秒）。
   所以 1fps 不是一个倍速档：视频保持暂停，用 1 秒的定时器按帧号推进
   currentTime，每秒只显示一帧、没有声音。

   ★ 目标时间不能正好压在帧边界上（k/fps）：浏览器会把这种「刚好落在
   某帧起点」的定位解析成上一帧，这一次 seek 就等于没换画面。实测 30 fps
   每秒推一帧时约每 3 次有 1 次画面不动，看着就是「2 秒才变一次」。
   把目标放进下一帧内部 FPS_SEEK_OFFSET 个帧周期处，帧号就没有歧义。 */
const FPS_MODE_PERIOD = 1000;          // 每秒推进一帧
const FPS_SEEK_OFFSET = 0.25;          // 定位落在下一帧内 1/4 处（30fps 约 8 ms）
let fpsTimer = null;
function fpsModeTick(){
  const fps = Math.max(1, D.fps || 30);
  const dur = D.duration || video.duration || 0;
  const f = Math.round((video.currentTime || 0) * fps);
  const next = (f + 1 + FPS_SEEK_OFFSET) / fps;
  if (!(next < dur - 1e-3)){ fpsModeStopTimer(); return; }   // 到片尾就停
  setVideoTime(next);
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
  if (!D.fpsMode && smoothWanted(D.rate)) smoothEnable();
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
    if (dragTime != null || projectPlaying() || D.fpsMode){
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
  if (!D.span) D.span = (tlRange()[1] - tlRange()[0]);
  clampView();
  syncTimeBar(); fitCanvas();
};
video.addEventListener('durationchange', syncTimeBar);

/* ---------- 播放窗口球场标定叠加层 ----------
   自动检测场内白色长线，每条线可拖动端点/线身，右键指定类别。
   远区/近区由「左边线 + 右边线 + 球网投影 + 近/远底线」求交后派生。 */
const roiCv = $('roiCv'), roiCtx = roiCv.getContext('2d');
const dbgCv = $('dbgCv'), dbgCtx = dbgCv.getContext('2d');
const capCv = document.createElement('canvas');
const capCtx = capCv.getContext('2d');
/* ---------- 场地地面活动：服务端俯视光流，前端只读曲线与 group ---------- */
// 「场地活动」由服务端扫描算出（俯视光流的 group 聚类），前端只读 /api/ground。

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
const magCv = $('magCv'), magCtx = magCv.getContext('2d');
/* debug 放大镜状态：on=勾选、zoom=倍率、pt=上一次悬停位置（client 坐标）、inFrame=是否在画面里 */
const MAG = {on: false, zoom: 4, pt: null};
const COURT_TYPES = ['left', 'right', 'near', 'far', 'net', 'net_band', 'post_l', 'post_r'];
const COURT_TYPE_NAMES = {left: '左边线', right: '右边线', near: '近端底线', far: '远端底线',
  net: '球网投影', net_band: '网带', post_l: '左立柱', post_r: '右立柱'};
/* ★ 用户自己加的参考线：type='extra'，只画出来、不参与单应/分区，靠 name 区分。
   内建标线的名字（左边线…右立柱）是保留字：自定义线不许跟它们重名，
   改内建线的名字也不许撞上它们（见 courtNameTaken）。 */
const COURT_EXTRA_TYPE = 'extra';
/* ★ 已下线的内建参考线（2026-12-08 用户要求去掉「远端发球底线 / 近端发球底线」）：
   旧页面/旧状态里可能还带着，normCourt 一律丢掉，免得又被画出来。 */
const COURT_RETIRED = ['service_near', 'service_far'];
const COURT_RETIRED_NAMES = ['近端发球底线', '远端发球底线'];
const COURT_BUILTIN_NAMES = COURT_TYPES.map(t => COURT_TYPE_NAMES[t]);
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
/* 满窗标定：编辑 / 新增场地标定时，把该轨道的原片铺满窗口（见 applyLayout 的 courtMax 分支）。
   标定结果先放在 courtDraft 里，只有点「保存」才写回 D.tracks ——
   这样拖线时轨道缩略图不会跟着变（用户 2026-12-08 报的 bug）。 */
let courtMax = false;
let courtDraft = null;
let courtDrag = null;
let courtSaveT = 0;
let courtSnapInfo = '';     // 上一次端点吸附的类型（浮条上显示「吸附：白色块中心 / 黄色块」）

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
  const best = {}, extras = [];
  for (const ln of src.slice(0, 40)){
    if (!ln || typeof ln !== 'object') continue;
    const p1 = normPt(ln.p1), p2 = normPt(ln.p2);
    if (!p1 || !p2) continue;
    if (COURT_RETIRED.includes(ln.type) ||
        COURT_RETIRED_NAMES.includes(String(ln.name || '').trim())) continue;  // 已下线的发球底线
    const cp = clipSegNorm(p1, p2);
    if (!cp) continue;
    const [q1, q2] = cp;
    const len = Math.hypot(q2[0] - q1[0], q2[1] - q1[1]);
    if (COURT_TYPES.includes(ln.type)){
      // 内建标线：同一类别只留最长的一条（同一份标定里不许有两条「左边线」）
      if (!best[ln.type] || len > best[ln.type].len)
        best[ln.type] = {p1: q1, p2: q2, len, name: String(ln.name || '').trim().slice(0, 14)};
    } else {
      // 自定义参考线：必须有名字（否则认不出是哪条），先原样收着，下面统一查重
      const nm = String(ln.name || '').trim().slice(0, 14);
      if (nm) extras.push({p1: q1, p2: q2, type: COURT_EXTRA_TYPE, name: nm});
    }
  }
  const lines = [], used = new Set(COURT_BUILTIN_NAMES);
  for (const t of ['net', 'net_band', 'post_l', 'post_r', 'left', 'right', 'near', 'far']){
    const b = best[t];
    if (!b) continue;                      // ★ 用户删掉的内建线不再自动补回来（2026-12-08）
    const ln = {p1: b.p1, p2: b.p2, type: t};
    // 内建线可以改名（名字只是显示用，几何仍按 type 认），但撞名就退回默认名
    if (b.name && b.name !== COURT_TYPE_NAMES[t] && !used.has(b.name)){ ln.name = b.name; used.add(b.name); }
    lines.push(ln);
  }
  for (const e of extras){
    if (used.has(e.name)) continue;        // 与已存标线重名：丢掉这条（前端改名时就拦住了）
    used.add(e.name);
    lines.push(e);
  }
  /* 网高像素：服务端存 net_px，前端对象里叫 netPx（老代码只认 net_px → 每次 setTracks
     重新 normCourt 都会把它读成 null，刷新一次就把自动检测的网高丢了）。两个键都认。 */
  const npxRaw = c ? (c.net_px != null ? c.net_px : c.netPx) : null;
  const npx = npxRaw != null && isFinite(Number(npxRaw)) && Number(npxRaw) > 0 ? Number(npxRaw) : null;
  return {lines, netPx: npx};
}
/* 画在画面上的名字：自定义线用 name，内建线用类别名 */
function courtLineName(l){
  if (!l) return '';
  const n = String(l.name || '').trim();
  if (n) return n;
  return COURT_TYPE_NAMES[l.type] || (l.type === COURT_EXTRA_TYPE ? '标线' : String(l.type || ''));
}
/* 改名查重：内建名是保留字（只有它自己可以叫这个名）；其余按现有标线的显示名比 */
function courtNameTaken(name, except){
  const n = String(name || '').trim();
  if (!n) return 'empty';
  const self = courtData.lines[except];
  const selfDefault = self ? COURT_TYPE_NAMES[self.type] : '';
  if (COURT_BUILTIN_NAMES.includes(n) && n !== selfDefault) return 'builtin';
  for (let i = 0; i < courtData.lines.length; i++){
    if (i === except) continue;
    if (courtLineName(courtData.lines[i]) === n) return 'used';
  }
  return '';
}
/* 自动起名：标线1、标线2…（跳过已占用的） */
function courtAutoName(){
  const used = new Set(courtData.lines.map(courtLineName));
  COURT_BUILTIN_NAMES.forEach(n => used.add(n));
  for (let k = 1; k < 999; k++){
    const n = '标线' + k;
    if (!used.has(n)) return n;
  }
  return '标线' + Date.now();
}
/* ★ 标定一变，所有依赖地面单应的缓存全部作废（2026-12-07 修）。
   原来只有 setCourt 清 D.vtracks，且**漏清 D.vfix**；而「自动检测线」「手动改线类别」
   「加线/删线」这几处根本不清 ⇒ 标定改了，叠加层还在用旧单应算出来的地面坐标，
   投回图像就与画面错位（用户截图里那些飘在空地上的黄菱形/粉圆就是这个）。
   注意：清缓存后 trackRows 要重算一次（约 1~2 s），只在下一次绘制时触发。 */
function invalidateGroundCache(){
  D.vtracks = null;
  D.vfix = null;
  if (D.pexp){
    /* 追踪与脚点修正都从 D.pexp 重算即可，不需要重新拉姿态数据 */
  }
}
function setCourt(c){
  courtData = normCourt(c);
  invalidateGroundCache();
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
function courtVolume(z, vw0, vh0){
  const Hg = homographyFromCourt(z);
  if (!Hg) return null;
  const e = BASELINE_EXPAND;
  const meter = [[0, -e], [COURT_W, -e], [COURT_W, COURT_L + e], [0, COURT_L + e]];
  // 多机位：每个窗口的尺寸不一样，按调用方传进来的画面尺寸算（不传还是主视频）
  const vw = vw0 || video.videoWidth || 1920, vh = vh0 || video.videoHeight || 1080;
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
/* roiVisible 在画标线那一节（roiLayout 旁边）：多机位要按每个窗口判，挪过去一起算 */
/* 标定层贴在「正在标定的那条轨道」的画面上。
   轨道元素是「原片放大后的完整矩形 + clipPath」，所以它的归一化坐标可以直接乘 rect。 */
function courtTargetEl(){
  const i = D.courtTrack || 0;
  if (i > 0){
    const host = $('mtracks');
    const el = host && host.children[i - 1];
    if (el && el.style.display !== 'none' && el.getBoundingClientRect().width > 0) return el;
  }
  return video;
}
/* 元素里真正显示画面的矩形（object-fit: contain 会留黑边）。
   宽高比填错时元素比画面宽，按元素矩形换算坐标会整体偏 —— 放大镜踩过。 */
function mediaRect(el){
  const r = el.getBoundingClientRect();
  const vw = el.videoWidth || 0, vh = el.videoHeight || 0;
  if (!(vw > 0) || !(vh > 0) || !r.width || !r.height) return r;
  const s = Math.min(r.width / vw, r.height / vh);
  const w = vw * s, h = vh * s;
  return {left: r.left + (r.width - w) / 2, top: r.top + (r.height - h) / 2,
          width: w, height: h};
}
function dbgLayout(){
  const on = dbgAny();
  if (courtMax){ dbgCv.style.display = 'none'; return false; }   // 满窗标定：不要调试层挡画面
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
function drawDbgOverlay(){
  if (dbgCv.style.display === 'none') return;
  const w = dbgCv.clientWidth, h = dbgCv.clientHeight;
  dbgCtx.clearRect(0, 0, w, h);
  if (DBG.diff) drawDiffHeat(w, h);
  drawPoseExp(w, h);
  drawFootFixOverlay(w, h);
  drawDbgLegend(w, h);
}
/* COCO 17 关键点连线（0 鼻 1/2 眼 3/4 耳 5/6 肩 7/8 肘 9/10 腕 11/12 髋 13/14 膝 15/16 踝） */
const KPT_EDGES = [[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],[6,8],[8,10],
                   [5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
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
/* ---------- 脚点轨迹：物理约束跟踪（脚点口径见 footPtOf §27，米制位移上限 0.4 m/帧=12 m/s） ---------- */
/* 脚点（唯一入口，口径见《人形检测任务书》§27，三步，不许改）：
   1) a = 两脚踝高度差的一半 = |y(踝15) − y(踝16)| / 2；
   2) M = 躯干中心到框底的垂足 = (躯干 x, 框底 y)；
   3) 脚点 = M 上方距离 a 的点 = (躯干 x, 框底 y − a)。
   退化：没找到脚踝（任一踝缺失/置信度 <0.2）、或两踝重合（a=0）→ 脚点即 M。
   躯干 x = 肩 5/6 + 髋 11/12 中置信度 ≥0.2 的点的水平均值，不足 2 个退回框中点。
   v3 起膝（13/14）不参与。两种数据形状都收：扁平数组 [x1,y1,x2,y2,分数, 17×3] 或 {bbox, kpts}。
   返回 [x, y]，0~1 归一化图像坐标。 */
const FOOT_K = 0.46;   // v2 口径的踝→脚底外推系数；v3 起不再参与计算，留作旧实验脚本引用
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
  /* v3 口径（《人形检测任务书》§27，用户 2026-12-06 20:14 口述）：
     a = 两脚踝高度差的一半；M = 躯干中心到框底的垂足；
     脚点 = M 上方距离 a 的点 = (躯干 x, 框底 y − a)。
     退化（没找到脚踝 / 两踝重合）→ 脚点即 M。膝不参与。 */
  let a = 0;
  if (kp){
    const al = kp[15], ar = kp[16];
    if (al && ar && al[2] >= 0.2 && ar[2] >= 0.2) a = Math.abs(al[1] - ar[1]) / 2;
  }
  const ty = b[3] - a;
  return [tx, ty];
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
   {f:[球场米制x,y], w, h, ix:图像归一化脚点x, iy:图像归一化脚点y, box:图像归一化框}。

   ★ 物理极限重连（2026-12-07）：脚点跳变（摆动腿抬高被读成纵深位移）会撞 MAX_STEP 硬门，
   轨迹被切成两段、换追踪号。一个新出现的检测若同时满足三道门限，就接回原来的追踪号：
     门限 1（跳变）：与「上一帧消失的轨迹」的地面距离 > MAX_STEP×gap
                     ⇒ 位置关联确实判不开（不是普通移动）。
     门限 1b（跳变上限）：该距离 ≤ JUMP_MAX
                     ⇒ 超过就是不同的人，不是同一人跳变。
     门限 2（新人）：出现位置离场边 > V_MAX×gap/FPS
                     ⇒ 它不可能是刚从场边走进来的人 ⇒ 一定是场内已在追踪的某个人。
   三道都过 + 候选唯一 ⇒ 逻辑上没有第三种可能，直接重连。
   实测（ylp640_256，5100 帧）：28 个事件全部单候选，重连后追踪号 66→51、
   寿命中位 61→90 帧。色度（§40）只在多候选时才需要，本片用不上。
   relink=false 可关掉（行为与改动前完全一致）。 */
const RELINK_JUMP_MAX = 1.20;   /* 同一人的脚点跳变上限（米） */
const RELINK_VMAX = 8.0;        /* 冲刺极限（m/s）：走步 1.5 / 小步跑 3 / 交叉步 3.5 */
function courtEdgeDist(f){
  /* 到球场矩形边界的距离（米）；在线外返回 0。 */
  const dx = Math.min(f[0], COURT_W - f[0]), dy = Math.min(f[1], COURT_L - f[1]);
  return (dx < 0 || dy < 0) ? 0 : Math.min(dx, dy);
}
function trackRows(rows, measureOf, relink){
  const MAX_STEP = 0.40, MAX_GAP = 8, MAX_GAP_OCC = 30;
  /* ★ 2026-12-07 用户要求：追踪号严禁复用（一次运行里只能单调增）。
     原来距离门限按 min(gap, MAX_GAP=8) 放大，被遮挡时 gap 还能放宽到 30 帧
     ⇒ 允许 3.25 m 的「瞬移」，#23 就是这样从远端粉色人被接到网前另一个人身上。
     现在：遮挡只放宽**时间**，不放宽**距离** —— 距离一律按 min(gap, GAP_DIST_CAP) 算。 */
  const GAP_DIST_CAP = 3;                 /* 0.40×3+0.05 = 1.25 m，超过就不认是同一个人 */
  const active = [];
  const retired = new Set();              /* 已退役的追踪号：永不再分配、也不许复活 */
  let nextId = 1;
  const out = [], foot = [];
  let nRelink = 0;
  /* 帧率从数据里读（相邻两行的时间差），不写死 30。 */
  let fps = 30;
  for (let i = 1; i < rows.length && i < 200; i++){
    const dt = rows[i][0] - rows[i - 1][0];
    if (dt > 1e-4 && dt < 0.5){ fps = 1 / dt; break; }
  }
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
            const gl = Math.min(gap, GAP_DIST_CAP);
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
      /* ★ 物理极限重连：这个新检测是不是上一帧某个轨迹跳变过来的？
         只看「上一帧（gap=1）消失的轨迹」——gap≥2 实测判别力大幅退化
         （本对色度角中位 8.6° → 40~60°），所以只接相邻帧。 */
      let link = null;
      if (relink && i > 0){
        const edge = courtEdgeDist(it.f);
        const cands = [];
        for (const tr of active){
          if (i - tr.last !== 1) continue;            // 只接上一帧消失的
          const d = Math.hypot(it.f[0] - tr.z[0], it.f[1] - tr.z[1]);
          if (d <= MAX_STEP + 0.05) continue;         // 门限 1：必须是跳变超极限
          if (d > RELINK_JUMP_MAX) continue;          // 门限 1b：超过就是不同的人
          if (edge <= RELINK_VMAX / fps) continue;     // 门限 2：可能是场边新人
          cands.push({tr, d});
        }
        /* 候选唯一才接（多候选要靠色度）。已被本帧别的检测接走的轨迹
           tr.last 已经是 i，会被上面的 gap!==1 排除，不会被抢两次。 */
        if (cands.length === 1) link = cands[0].tr;
      }
      if (link){
        /* 接回原追踪号：卡尔曼按新位置重置（跳变是噪声不是运动），
           避免把假速度带进下一帧。 */
        link.kf = kfNew(it.f[0], it.f[1]);
        link.z = it.f; link.w = it.w; link.h = it.h; link.last = i; link.box = it.box;
        used[j] = true;
        nRelink++;
        cur.push([link.id, it.ix, it.iy, false, it.p]);
        continue;
      }
      /* 追踪号单调增：nextId 只在分配新轨迹时 +1，重连/关联都只沿用仍在 active 的号 */
      const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,
                  w: it.w, h: it.h, last: i, box: it.box};
      active.push(tr);
      cur.push([tr.id, it.ix, it.iy, false, it.p]);
    }
    for (let k = active.length - 1; k >= 0; k--){
      if (i - active[k].last > gapLimitFor(active[k], infos)){
        retired.add(active[k].id);        /* 退役：此后这个号只属于它自己那一段轨迹 */
        active.splice(k, 1);
      }
    }
    out.push([t, cur]); foot.push([t, maxStep, nViol]);
  }
  return {tracks: out, foot, nRelink, nIds: nextId - 1, nRetired: retired.size};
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
  const r = trackRows(rows, measure, true);
  if (!D.vtracks) D.vtracks = {};
  D.vtracks[key] = r;
  dumpPoseTracks(key);
  return r;
}
/* ================= 脚点修正对比：4 套口径（2026-12-07 用户要求） =================
   把脚点分成 4 条轨道分别显示：无修正 / 时域平滑 / 卡尔曼 / 分支A。
   ★ 修正结果**只叠加显示，不抹除原计算脚点**（drawPoseExp 里的原始倒三角保持不变）。

   四套都先换算成「地面米制」再算，算完投回画面，这样彼此可直接比较。
   分支 A = 支撑脚锚定 + 摆动段线性插值（任务书 §33/§34 选定配置：
   AIR_COST=0.5、MINRUN=5；0.5 是 §34.1 降下来的，4.0 会硬把一只脚标成支撑、
   造出错误锚点）。踝高固定 0.08 m ⇒ 支撑段内高度恒定 ⇒ 地面位置无歧义。 */
const FIX_MODES = [
  {k: 'raw', label: '无修正',   color: '#ffffff'},
  {k: 'tri', label: '时域平滑', color: '#4ade80'},
  {k: 'kf',  label: '卡尔曼',   color: '#facc15'},
  {k: 'brA', label: '分支A',    color: '#f472b6'},
];
const FIX_ZA = 0.08;                              /* 踝高（米） */
const FIX_SIG_KP = 2.5;                           /* 踝关键点单帧噪声（px，实测二阶差分 MAD） */
const FIX_SIG_STILL = FIX_SIG_KP * Math.SQRT2;    /* 支撑脚帧间位移的 σ */
const FIX_SIG_SWING = 18.0;                       /* 摆动脚帧间位移的 σ（宽） */
const FIX_SWITCH = 2.2;                           /* 换脚/起落 的对数惩罚 */
const FIX_AIR = 0.5;                              /* 进入/保持双脚腾空 的对数惩罚 */
const FIX_MINRUN = 5;                             /* 最短支撑段（帧） */
const FIX_TRI_K = 3;                              /* 7 点窗（±3 帧）居中三角权 */

function solve3(A, b){
  const M = A.map((r, i) => [r[0], r[1], r[2], b[i]]);
  for (let i = 0; i < 3; i++){
    let p = i;
    for (let r = i + 1; r < 3; r++) if (Math.abs(M[r][i]) > Math.abs(M[p][i])) p = r;
    if (Math.abs(M[p][i]) < 1e-12) return null;
    const tmp = M[i]; M[i] = M[p]; M[p] = tmp;
    const d = M[i][i];
    for (let c = i; c < 4; c++) M[i][c] /= d;
    for (let r = 0; r < 3; r++){
      if (r === i) continue;
      const f = M[r][i]; if (!f) continue;
      for (let c = i; c < 4; c++) M[r][c] -= f * M[i][c];
    }
  }
  return [M[0][3], M[1][3], M[2][3]];
}
/* 相机（投影矩阵 P + 地面单应），标定改了要失效：调用方在重算时清 D._fixCam */
function fixCam(){
  const z = courtZones(); if (!z) return null;
  const Hg = homographyFromCourt(z); if (!Hg) return null;
  const Hn = homographyFromNetPlane();
  const P = Hn ? cameraFromPlanes(Hg, Hn) : null;
  if (!P) return null;
  const col = i => [P[0][i], P[1][i], P[2][i]];
  return {P, c1: col(0), c2: col(1), c3: col(2), p4: col(3), Hg};
}
/* 图像归一化 (u,v) + 离地高度 z → 地面米制 (X,Y)。相机射线与 z 平面求交。
   用 z 平面而不是地面单应：踝在 0.08 m 高处，直接按地面读会把纵深读远
   （放大倍数 H/(H−z) = 1.69/1.61 ≈ 1.05，远端 (Y−Cy)≈5 m ⇒ 0.25 m 偏差）。 */
function groundAtZ(cam, u, v, z){
  const {c1, c2, c3, p4} = cam;
  /* 图像齐次 [u·W, v·W, W] = c1·X + c2·Y + c3·z + p4
     ⇒ c1·X + c2·Y − [u,v,1]·W = −c3·z − p4 */
  const A = [[c1[0], c2[0], -u], [c1[1], c2[1], -v], [c1[2], c2[2], -1]];
  const b = [-c3[0] * z - p4[0], -c3[1] * z - p4[1], -c3[2] * z - p4[2]];
  const s = solve3(A, b);
  if (!s || !isFinite(s[0]) || !isFinite(s[1])) return null;
  return [s[0], s[1]];
}
/* 分支A 支撑检测：双脚联合 Viterbi，4 状态（0=支撑 1=摆动）。
   观测 = 踝关键点**帧间位移**（窗长 1，时间分辨率最高），靠时间结构压噪声。 */
const FIX_STATES = [[0, 0], [0, 1], [1, 0], [1, 1]];
function fixEmit(d, swing){
  const s = swing ? FIX_SIG_SWING : FIX_SIG_STILL;
  return -0.5 * (d / s) * (d / s) - Math.log(s);
}
function fixTrans(a, b){
  let c = 0;
  if (a !== b) c += FIX_SWITCH;
  if (a[0] + a[1] === 2) c += FIX_AIR;
  if (b[0] + b[1] === 2) c += FIX_AIR;
  return c;
}
function fixViterbi(trL, trR){
  /* trL/trR: {帧号: [像素x, 像素y]}。返回 {L:{帧号:是否支撑}, R:{...}} */
  const idx = Object.keys(trL).map(Number).filter(i => i in trR).sort((a, b) => a - b);
  if (idx.length < 4) return null;
  const dL = {}, dR = {};
  for (let k = 1; k < idx.length; k++){
    const a = idx[k - 1], b = idx[k];
    if (b - a !== 1) continue;
    dL[b] = Math.hypot(trL[b][0] - trL[a][0], trL[b][1] - trL[a][1]);
    dR[b] = Math.hypot(trR[b][0] - trR[a][0], trR[b][1] - trR[a][1]);
  }
  const seq = idx.filter(i => i in dL);
  if (seq.length < 4) return null;
  const n = seq.length, S = 4;
  const cost = [], back = [];
  for (let k = 0; k < n; k++){
    const i = seq[k];
    const e = FIX_STATES.map(s => fixEmit(dL[i], s[0]) + fixEmit(dR[i], s[1]));
    const c = new Array(S).fill(0), bk = new Array(S).fill(0);
    if (k === 0){ for (let j = 0; j < S; j++) c[j] = e[j]; }
    else {
      for (let j = 0; j < S; j++){
        let best = -Infinity, bm = 0;
        for (let m = 0; m < S; m++){
          const v = cost[k - 1][m] - fixTrans(FIX_STATES[m], FIX_STATES[j]);
          if (v > best){ best = v; bm = m; }
        }
        c[j] = best + e[j]; bk[j] = bm;
      }
    }
    cost.push(c); back.push(bk);
  }
  let s = 0;
  for (let j = 1; j < S; j++) if (cost[n - 1][j] > cost[n - 1][s]) s = j;
  const path = [s];
  for (let k = n - 1; k > 0; k--) path.push(back[k][path[path.length - 1]]);
  path.reverse();
  const out = {L: {}, R: {}};
  for (let k = 0; k < n; k++){
    out.L[seq[k]] = FIX_STATES[path[k]][0] === 0;
    out.R[seq[k]] = FIX_STATES[path[k]][1] === 0;
  }
  /* 强制最短支撑段 */
  for (const f of ['L', 'R']){
    let cur = [];
    for (const i of seq){
      if (out[f][i]) cur.push(i);
      else {
        if (cur.length && cur.length < FIX_MINRUN) for (const j of cur) out[f][j] = false;
        cur = [];
      }
    }
    if (cur.length && cur.length < FIX_MINRUN) for (const j of cur) out[f][j] = false;
  }
  return out;
}
/* 支撑段锚定（段内中位）+ 摆动段线性插值 → 每帧该脚的地面位置 */
function fixAnchor(cam, tr, flags, z){
  const keys = Object.keys(tr).map(Number).sort((a, b) => a - b);
  const runs = [];
  let cur = [];
  for (const i of keys){
    if (flags[i]) cur.push(i);
    else { if (cur.length){ runs.push([cur[0], cur[cur.length - 1]]); cur = []; } }
  }
  if (cur.length) runs.push([cur[0], cur[cur.length - 1]]);
  const anc = [];
  for (const [i0, i1] of runs){
    const pts = [];
    for (let i = i0; i <= i1; i++){
      if (!(i in tr)) continue;
      const g = groundAtZ(cam, tr[i][0], tr[i][1], z);
      if (g) pts.push(g);
    }
    if (!pts.length) continue;
    const sx = pts.map(p => p[0]).sort((a, b) => a - b);
    const sy = pts.map(p => p[1]).sort((a, b) => a - b);
    anc.push({i0, i1, x: sx[Math.floor(sx.length / 2)], y: sy[Math.floor(sy.length / 2)]});
  }
  if (!anc.length) return null;
  const pf = {};
  for (const i of keys){
    const hit = anc.find(a => a.i0 <= i && i <= a.i1);
    if (hit){ pf[i] = [hit.x, hit.y]; continue; }
    const pv = anc.filter(a => a.i1 < i), nx = anc.filter(a => a.i0 > i);
    if (pv.length && nx.length){
      const a = pv[pv.length - 1], b = nx[0];
      const w = (i - a.i1) / (b.i0 - a.i1);
      pf[i] = [a.x + w * (b.x - a.x), a.y + w * (b.y - a.y)];
    } else if (pv.length){ const a = pv[pv.length - 1]; pf[i] = [a.x, a.y]; }
    else { const b = nx[0]; pf[i] = [b.x, b.y]; }
  }
  return pf;
}
/* 算某个变体的 4 套脚点。返回 {追踪号: {t:[], i:[], raw:[], tri:[], kf:[], brA:[]|null}} */
function footFixTracks(key){
  if (!D.vfix) D.vfix = {};
  if (D.vfix[key]) return D.vfix[key];
  const tr = ensureVariantTracks(key);
  if (!tr) return null;
  const Hi = courtTrackerHi(); if (!Hi) return null;
  const cam = fixCam(); if (!cam) return null;
  const VW = video.videoWidth || 1920, VH = video.videoHeight || 1080;
  const byId = {};
  for (let i = 0; i < tr.tracks.length; i++){
    const row = tr.tracks[i];
    const t = row[0];
    for (const e of (row[1] || [])){
      const p = e[4] || {};
      const b = p.bbox; if (!b || b.length < 4) continue;
      const ft = footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
      const g = applyH(Hi, ft[0], ft[1]);
      if (!g || !isFinite(g[0]) || !isFinite(g[1])) continue;
      const kp = p.kpts || [];
      const ok = j => kp[j] && kp[j][2] >= 0.2;
      (byId[e[0]] = byId[e[0]] || []).push({
        i, t, g, ft,
        aL: ok(15) ? [kp[15][0], kp[15][1]] : null,
        aR: ok(16) ? [kp[16][0], kp[16][1]] : null,
      });
    }
  }
  const out = {};
  for (const id in byId){
    const s = byId[id];
    if (s.length < 3) continue;
    const o = {t: s.map(q => q.t), i: s.map(q => q.i),
               fimg: s.map(q => q.ft)};   /* 图像归一化脚点：raw 档直接用它，不绕场地换算 */
    /* ① 无修正（v3 脚点的地面读数） */
    o.raw = s.map(q => q.g);
    /* ② 时域平滑：7 点居中三角权，只用相邻帧、不跨断点 */
    o.tri = s.map((q, k) => {
      let sw = 0, sx = 0, sy = 0;
      for (let j = -FIX_TRI_K; j <= FIX_TRI_K; j++){
        const m = k + j;
        if (m < 0 || m >= s.length) continue;
        if (Math.abs(s[m].i - q.i) > FIX_TRI_K + 1) continue;
        const w = FIX_TRI_K + 1 - Math.abs(j);
        sw += w; sx += w * s[m].g[0]; sy += w * s[m].g[1];
      }
      return [sx / sw, sy / sw];
    });
    /* ③ 卡尔曼（用页面自己的 KF_* 常量，逐轨迹前向滤波） */
    const kf = kfNew(s[0].g[0], s[0].g[1]);
    o.kf = [];
    for (let k = 0; k < s.length; k++){
      if (k > 0){
        const steps = Math.max(1, s[k].i - s[k - 1].i);
        for (let q = 0; q < steps; q++) kfPredict(kf);
      }
      const r = kfInnovate(kf, s[k].g);
      kfUpdate(kf, r[0], r[1]);
      o.kf.push([kf.p[0], kf.p[1]]);
    }
    /* ④ 分支A：支撑脚锚定 + 摆动段插值，两脚中点 */
    o.brA = null;
    const pxL = {}, pxR = {}, nL = {}, nR = {};
    for (const q of s){
      if (q.aL){ pxL[q.i] = [q.aL[0] * VW, q.aL[1] * VH]; nL[q.i] = q.aL; }
      if (q.aR){ pxR[q.i] = [q.aR[0] * VW, q.aR[1] * VH]; nR[q.i] = q.aR; }
    }
    const stc = fixViterbi(pxL, pxR);
    if (stc){
      const pL = fixAnchor(cam, nL, stc.L, FIX_ZA);
      const pR = fixAnchor(cam, nR, stc.R, FIX_ZA);
      if (pL && pR){
        o.brA = s.map(q => (pL[q.i] && pR[q.i])
          ? [(pL[q.i][0] + pR[q.i][0]) / 2, (pL[q.i][1] + pR[q.i][1]) / 2] : null);
      }
    }
    out[id] = o;
  }
  D.vfix[key] = out;
  return out;
}
/* 调试用：把某个变体的「追踪号 + 轨迹」（含框与关键点）发给服务端落盘到
   sig/pose_tracks_<变体>.json。离线排查时读这份文件即可，追踪号与页面完全一致，
   不必再离线复刻追踪器。控制台里可手动调 dumpPoseTracks('ylp640_256') 重写。 */
/* ★ 必须串行：一次落盘就是十几 MB 的上传，两三个变体并发下发会把浏览器的
   6 条连接全占住，主视频流（/video）排在后面等，首屏就黑半天。
   这里把 dump 串成一条链，同一变体重复触发也只留最后一次。 */
let dumpChain = null;
const dumpPending = new Set();
function dumpPoseTracks(key){
  dumpPending.add(key);
  if (dumpChain) return dumpChain;
  dumpChain = (async () => {
    let last = null;
    while (dumpPending.size){
      const k = dumpPending.values().next().value;
      dumpPending.delete(k);
      last = await dumpOne(k);
    }
    dumpChain = null;
    return last;
  })();
  return dumpChain;
}
async function dumpOne(key){
  const tr = D.vtracks && D.vtracks[key];
  if (!tr || !tr.tracks || !tr.tracks.length) return null;
  const rows = [];
  for (const [t, cur] of tr.tracks){
    const dets = [];
    for (const e of cur){
      const p = e[4] || {};
      dets.push({id: e[0], ix: e[1], iy: e[2], viol: !!e[3],
                 bbox: p.bbox, kpts: p.kpts, score: p.score});
    }
    rows.push({t, dets});
  }
  try{
    const j = await (await fetch('/api/pose_tracks/dump', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({path: D.path || '', variant: key,
                            fps: (D.pexp && D.pexp.fps) || 30,
                            rows, foot: tr.foot}),
    })).json();
    if (j && j.ok){
      console.log('[轨迹落盘] ' + key + ' → ' + j.file + '（' + j.n_frames + ' 帧 / '
                  + j.n_det + ' 个检测 / ' + j.n_ids + ' 个追踪号）');
    } else {
      console.warn('[轨迹落盘] 失败：' + ((j && j.error) || '未知错误'));
    }
    return j;
  }catch(e){
    console.warn('[轨迹落盘] 失败：' + e.message);
    return null;
  }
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
/* 脚点修正对比：4 套口径各自一个独立开关（DBG.fix[k]），叠加层 + 短拖尾。
   ★ 不抹除原始脚点：drawPoseExp 的倒三角照旧画；raw 这一档只画白色拖尾 + 空心圈。
   形状区分：无修正=空心圈、时域平滑=方块、卡尔曼=菱形、分支A=圆。
   ★ 独立通道：不依赖「640+320 / 640+256」那两条轨道是否勾选。 */
function fixVariantKey(){
  let vi = POSE_ON.find(i => DBG.pose[i]);
  if (vi === undefined) vi = POSE_ON[0];
  return POSE_META[vi] ? POSE_META[vi].key : null;
}
function drawFootFixOverlay(w, h){
  if (!DBG.fix.some(Boolean)) return;
  const key = fixVariantKey();
  if (!key) return;
  const fx = footFixTracks(key);
  if (!fx) return;
  const tr = ensureVariantTracks(key);
  if (!tr) return;
  const cam = fixCam(); if (!cam) return;
  const t = video.currentTime || 0;
  const TRAIL = 45;
  /* ★ 遍历源必须与画面框同源：只看「当前这一帧实际存在的检测」。
     原来遍历 fx 的所有追踪号，会把「当前帧已经没有检测、但轨迹里还留着历史点」
     的号也画出来 —— 那些点属于别的时刻，位置自然与画面对不上（用户截图里
     飘在空地上的黄菱形/粉圆）。现在只画 tr.tracks 当前行里真实存在的 e[0]。 */
  const ti = rowIndexAt(tr.tracks, t);
  if (ti < 0) return;
  const cur = tr.tracks[ti][1] || [];
  const seen = new Set();
  for (const e of cur){
    const id = String(e[0]);
    if (seen.has(id)) continue;
    seen.add(id);
    const o = fx[id];
    if (!o) continue;
    /* 当前时刻在轨迹里的下标（o.t 升序） */
    let k = -1;
    for (let j = 0; j < o.t.length; j++){ if (o.t[j] <= t + 1e-6) k = j; else break; }
    if (k < 0 || Math.abs(o.t[k] - t) > 0.12) continue;
    for (let mi = 0; mi < FIX_MODES.length; mi++){
      if (!DBG.fix[mi]) continue;
      const m = FIX_MODES[mi];
      /* ★ raw 档直接用图像脚点（与倒三角同一个数，天然重合，不经过场地单应）；
         其余三档是地面坐标，用 cam.Hg 投回图像。 */
      const arr = m.k === 'raw' ? o.fimg : o[m.k];
      if (!arr) continue;
      const proj = a => (m.k === 'raw' ? a : applyH(cam.Hg, a[0], a[1]));
      const pts = [];
      for (let j = Math.max(0, k - TRAIL); j <= k; j++){
        const a = arr[j];
        if (!a) continue;
        const q = proj(a);
        if (q && isFinite(q[0]) && isFinite(q[1])) pts.push([q[0] * w, q[1] * h]);
      }
      if (!pts.length) continue;
      const span = Math.max(1, pts.length - 1);
      for (let j = 1; j < pts.length; j++){
        dbgCtx.globalAlpha = 0.15 + 0.75 * j / span;
        dbgCtx.strokeStyle = m.color; dbgCtx.lineWidth = 2;
        dbgCtx.beginPath(); dbgCtx.moveTo(pts[j - 1][0], pts[j - 1][1]);
        dbgCtx.lineTo(pts[j][0], pts[j][1]); dbgCtx.stroke();
      }
      const cur = arr[k];
      if (!cur) continue;
      const q = proj(cur);
      if (!q || !isFinite(q[0]) || !isFinite(q[1])) continue;
      const x = q[0] * w, y = q[1] * h;
      dbgCtx.globalAlpha = 1;
      dbgCtx.strokeStyle = '#000'; dbgCtx.lineWidth = 1.5;
      dbgCtx.fillStyle = m.color;
      dbgCtx.beginPath();
      if (m.k === 'tri'){ dbgCtx.rect(x - 5, y - 5, 10, 10); dbgCtx.fill(); dbgCtx.stroke(); }
      else if (m.k === 'kf'){
        dbgCtx.moveTo(x, y - 7); dbgCtx.lineTo(x + 7, y);
        dbgCtx.lineTo(x, y + 7); dbgCtx.lineTo(x - 7, y); dbgCtx.closePath();
        dbgCtx.fill(); dbgCtx.stroke();
      } else if (m.k === 'brA'){
        dbgCtx.arc(x, y, 6, 0, Math.PI * 2); dbgCtx.fill(); dbgCtx.stroke();
      } else {                                   /* raw：空心圈，不盖住原始倒三角 */
        dbgCtx.arc(x, y, 8, 0, Math.PI * 2);
        dbgCtx.strokeStyle = '#fff'; dbgCtx.lineWidth = 1.6; dbgCtx.stroke();
      }
    }
  }
  dbgCtx.globalAlpha = 1;
}
function drawFootTrail(w, h, rows, idx, entry, color){
  if (!rows || idx < 0 || !entry) return;  const TRAIL = 60, DOT_R = 4, LINE_W = DOT_R * 2;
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
  for (const i of POSE_ON){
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
      /* ★ 4 套脚点修正叠加（不抹除上面这个原始倒三角） */
      /* 脚点修正叠加改由 drawFootFixOverlay 独立通道负责（不依赖本轨道开关） */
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
    /* ★ 一致性校验：pose_exp_results.json 是 pose_exp.py 离线对**某一条视频**算的
       （文件里带 video / t0 / t1），后端只是原样转发。换了视频还照画，就会把
       annot.mp4 的人形框和脚点当成当前视频的结果 —— 看起来像「没机标却有数据」。 */
    const base = s => String(s || '').split(/[\\/]/).pop().toLowerCase();
    if (j.video && base(j.video) !== base(D.path || '')){
      D.pexp = null;
      D.pexpFailed = true;
      D.pexpWhy = '数据来自 ' + j.video + '，非本视频';
      toast('这 6 条姿态 / 脚点轨道的数据是 ' + j.video + ' 的离线实验结果，'
            + '不是当前视频的检测结果，已隐藏。', 8000);
      draw(); drawDbgOverlay();
      return;
    }
    D.pexp = j;
    D.pexpWrist = null;
    D.vtracks = {};
    D.vfix = {};                 /* ★ 原来漏清：换视频后修正脚点会停在上一段视频的位置 */
    ensurePoseWrist();
    draw();
    drawDbgOverlay();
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
    if (m.off) continue;   // 已下线的变体不参与腕速计算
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
  let addedSd = false;
  for (const r of rows){
    const t = TL(r && r[0]);          // 服务端按视频本地时间下发 → 升到时间轴
    if (!isFinite(t)) continue;
    const sd = r[3];
    if (sd != null && isFinite(sd)){ upsertByT(D.gdiff, t, +sd, 5e-4); addedSd = true; }
  }
  if (addedSd){
    D.gonsets = computeGroundServes(D.gdiff);
    D.gdeads = computeGroundDead(D.gdiff, D.gonsets, D.ahitsConf || D.ahits);
    gateAutoRounds();
  }
}
/* ---------- 场地地面活动（服务端俯视光流 + group 聚类） ---------- */
async function loadGround(){
  if (!D.path) return;
  try{
    const j = await (await fetch(apiUrl('/api/ground'))).json();
    if (!j) return;
    D.gdiff = (Array.isArray(j.sdiff) ? j.sdiff : []).map(p => [TL(p[0]), p[1]]);
    _g10 = null;   // 新文件/新数据：丢掉 10 Hz 缓存
    D.groundStats = j.stats || {};
    D.groundHint = j.hint || '';
    // 发球检测用俯视灰度差分：光流对发球前的准备动作太敏感，静默特征弱得多
    D.gonsets = computeGroundServes(D.gdiff);
    D.gdeads = computeGroundDead(D.gdiff, D.gonsets, D.ahitsConf || D.ahits);
    gateAutoRounds();
    renderList(); renderDetMemo();     // 门控会改 D.auto，列表/摘要要跟着刷新
    draw();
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
  if (D.tlHold) return;              // 拖主轨重载信号期间：回合是标注，不许被重算挪走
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



/* 热区反向投影：把 48×96 活动热区按 24×48 块贴回球场梯形（半透明） */

/* debug 层图例（颜色避开红色场地线）。 */
function drawDbgLegend(w, h){
  const rows = [];
  if (DBG.diff) rows.push(['#1d4ed8', '地面活动（帧差）：深蓝色 = 变化面积']);
  for (const i of POSE_ON){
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
  const t = phNow();                     // D.gdiff 是时间轴时间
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
  // 当前分数条（0~1）；D.vscore 是时间轴时间
  const t = phNow();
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
  const t = phNow();                       // D.gdiff 是时间轴时间
  for (const [tt, s] of D.gdiff){
    const d = Math.abs(tt - t);
    if (d < bd){ bd = d; scv = s; }
  }
  $('diffInfo').textContent = scv == null ? '' : '帧差分 ' + Math.round(scv * 100) + '%';
  drawDbgOverlay();
}
/* 每个画面窗口各画自己那条轨道的标线（多机位时不再只有一个窗口有）。
   返回 [{i, el, box, court, active}]；box 是排版格子（stage 内坐标，裁剪过的机位要用它裁）。
   正在标定（满窗）时只有一个画面：就是正在标的那条轨道。 */
function courtPanes(){
  const out = [];
  if (courtEdit){
    const el = courtTargetEl();
    if (el && el.getBoundingClientRect().width > 0)
      out.push({i: D.courtTrack || 0, el, box: null, court: courtData, active: true});
    return out;
  }
  const cells = D.trackCell || [];
  const tt = phNow();
  if (!cells.length){                    // 还没排版（刚打开视频）：退回主视频的老口径
    if (video.videoWidth > 0) out.push({i: 0, el: video, box: null, court: courtData, active: true});
    return out;
  }
  for (let i = 0; i < cells.length; i++){
    const c = cells[i];
    if (!c || !c.el || !c.box) continue;
    if (c.el.style.display === 'none' || !(c.el.videoWidth > 0)) continue;
    const tr = D.tracks[i];
    const court = courtOfTrackAt(tr, tt - (+tr.offset || 0)) ||
                  (i === (D.courtTrack || 0) ? courtData : null);
    if (!court) continue;                // 这条轨道还没标定过：没线可画
    out.push({i, el: c.el, box: c.box, court, active: i === (D.courtTrack || 0)});
  }
  return out;
}
/* 「显示球场」勾选 + 「区域」勾选：只控制画不画，标定中恒显示 */
function roiShowFlag(){
  if (courtEdit) return true;
  if (!$('roiChk').checked) return false;
  const show = $('courtShowChk');
  return !(show && !show.checked);
}
function roiVisible(){ return roiShowFlag() && courtPanes().length > 0; }
function roiLayout(){
  dbgLayout();
  const panes = roiShowFlag() ? courtPanes() : [];
  if (!panes.length){ roiCv.style.display = 'none'; drawDbgOverlay(); return; }
  // ★ 画布铺满整个 stage（以前只贴在某一条轨道的画面上 → 多机位只有一个窗口有线）
  const s = $('stage').getBoundingClientRect();
  roiCv.style.display = 'block';
  roiCv.style.left = '0px';
  roiCv.style.top = '0px';
  roiCv.style.width = s.width + 'px';
  roiCv.style.height = s.height + 'px';
  const dpr = window.devicePixelRatio || 1;
  // 尺寸没变就别重设（每 200 ms 重排一次，重设 canvas 宽高会整块重分配）
  const bw = Math.max(1, Math.round(s.width * dpr));
  const bh = Math.max(1, Math.round(s.height * dpr));
  if (roiCv.width !== bw || roiCv.height !== bh){ roiCv.width = bw; roiCv.height = bh; }
  roiCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  roiDraw(panes);
  drawDbgOverlay();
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
/* 一张画布画所有窗口：每个窗口按自己那条轨道的标定画。
   画之前把坐标系挪到「这个窗口的画面矩形」上；裁剪过的机位再按排版格子裁一刀，
   否则线会画到隔壁窗口上。 */
function roiDraw(panes){
  panes = panes || courtPanes();
  const w = roiCv.clientWidth, h = roiCv.clientHeight;
  roiCtx.clearRect(0, 0, w, h);
  const st = $('stage').getBoundingClientRect();
  for (const pane of panes){
    const mr = mediaRect(pane.el);
    if (!(mr.width > 0) || !(mr.height > 0)) continue;
    roiCtx.save();
    if (pane.box){
      roiCtx.beginPath();
      roiCtx.rect(pane.box.x, pane.box.y, pane.box.w, pane.box.h);
      roiCtx.clip();
    }
    roiCtx.translate(mr.left - st.left, mr.top - st.top);
    withCourt(pane.court, () => roiDrawCourt(mr.width, mr.height, pane.active, pane.el));
    roiCtx.restore();
  }
}
function roiDrawCourt(w, h, active, el){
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

    const vol = courtVolume(z, (el && el.videoWidth) || 0, (el && el.videoHeight) || 0);
    /* ★ 编辑标定时不画「场地长方体」这一套派生装饰：外扩 1 m 的两条粗黄虚线、
       顶面、四条竖棱、"底线外扩 1 m"/"2.1 m"/"场地" 文字。
       它们不是能拖的标线，只是拿标线算出来的分析视图，编辑时只会盖住真实球场线
       （用户 2026-12-08 问「编辑时为什么还能看到黄色线」——那两条黄线就是这里的外扩底线）。 */
    if (vol && !courtEdit){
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
    const selected = active && (i === courtSel);
    const color = COURT_COLORS[l.type] || 'rgba(255,255,255,.86)';
    const width = selected ? 5 : 2.8;
    // 画的是「场地角点之间」那一段（线头正好落在角上）；命中判断必须用同一段（courtDrawSeg）
    const [a, b] = courtDrawSeg(l, z, np);
    roiLine(a, b, w, h, color, width, null);
    // 文字位置取**两个标定点中间**（不是画出来那一段的中间：那一段会被角点拉长/挪位，
    // 名字就飘到标定点外面去了）；角度仍按画出来的走向，字贴着线读。
    let ang = Math.atan2((b[1] - a[1]) * h, (b[0] - a[0]) * w);
    if (Math.abs(Math.cos(ang)) >= Math.abs(Math.sin(ang))){
      if (Math.cos(ang) < 0) ang += Math.PI;
    } else {
      if (Math.sin(ang) < 0) ang += Math.PI;
    }
    while (ang > Math.PI) ang -= Math.PI * 2;
    while (ang < -Math.PI) ang += Math.PI * 2;
    const nx = -Math.sin(ang), ny = Math.cos(ang);
    const mx = (l.p1[0] + l.p2[0]) / 2 * w + nx * 12;
    const my = (l.p1[1] + l.p2[1]) / 2 * h + ny * 12;
    roiCtx.save();
    roiCtx.translate(mx, my);
    roiCtx.rotate(ang);
    roiCtx.font = '14px "Segoe UI",sans-serif';
    roiCtx.textAlign = 'center';
    roiCtx.textBaseline = 'middle';
    roiCtx.fillStyle = color;
    roiCtx.fillText(courtLineName(l), 0, 0);
    roiCtx.restore();
    if (courtEdit && active){
      [l.p1, l.p2].forEach((p, e) => {
        // 选中＝白点变红点；正在拖的那一个端点用黄点（区分「选中」和「正在拖」）
        const on = selected && (courtSelEnd === null || courtSelEnd === e);
        const drag = !!(courtDrag && courtDrag.i === i && !courtDrag.whole && courtDrag.e === e);
        roiCtx.beginPath();
        roiCtx.arc(p[0] * w, p[1] * h, on ? 9 : 6, 0, Math.PI * 2);
        roiCtx.fillStyle = drag ? 'rgba(255,225,80,.98)'
                                : (on ? 'rgba(255,86,70,.98)' : 'rgba(255,255,255,.9)');
        roiCtx.fill();
        roiCtx.strokeStyle = 'rgba(0,0,0,.75)'; roiCtx.lineWidth = 1.5; roiCtx.stroke();
      });
    }
  });
  if (!z && courtEdit && active){
    roiCtx.font = '14px "Segoe UI",sans-serif'; roiCtx.textBaseline = 'top';
    roiCtx.fillStyle = 'rgba(255,120,120,.95)';
    roiCtx.fillText('右键空白处：增加标线 · 右键自定义线：改名 / 删除（红色内建线固定）', 10, 10);
  }
}
/* 一条标线「画出来的那一段」：有分区求交时用交点（线头正好落在场地角上），
   否则就是两个标定点。画线、命中判断、右键判定都用它 ——
   以前画用交点、命中用标定点，于是线明明看得见却点不中（用户报的那条）。 */
function courtDrawSeg(l, z, np){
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
  return [a, b];
}
/* 放大镜的几何：源画面 / 源区域 / 十字线位置。
   drawLoupe 与「端点吸附」必须共用同一份 —— 镜里看到的和吸到的那块要是同一块画面，
   各算一套就会差一个常数偏移（放大镜踩过这个坑）。 */
function loupeGeom(clientX, clientY){
  // 放大镜要跟「正在标定的那条轨道」走：标第二机位时取第二机位的画面，
  // 否则放大窗里永远是主视频（用户报的「第二轨没有放大镜」就是这个）。
  const src = courtTargetEl();
  const vw = (src && src.videoWidth) || 0;
  const vh = (src && src.videoHeight) || 0;
  if (!courtEdit || !roiVisible() || !src || !(vw > 0) || !(vh > 0)) return null;
  // ★ 用「画面矩形」而不是元素矩形：元素比画面宽时（object-fit: contain 留黑边，
  //   宽高比填错时就是这样）按元素矩形换算是错的，放大镜里看到的不是鼠标底下那块。
  // ★ 并且要和 courtPointFromEvent 用同一个矩形（courtPaneRect），否则端点坐标
  //   由 A 矩形算出、十字线由 B 矩形算出，两者会差一个常数偏移，镜里的点永远差几像素。
  const r = courtPaneRect();
  const x = clientX - r.left, y = clientY - r.top;
  if (x < 0 || y < 0 || x > r.width || y > r.height) return null;
  const size = 190;
  const vx = x / r.width * vw, vy = y / r.height * vh;
  // 源区域取整：吸附按像素块算，浮点取样会把同一条线糊成两列半像素
  const sw = Math.round(Math.max(24, Math.min(vw, vh, vw * 0.025))), sh = sw;
  const sx = Math.round(Math.max(0, Math.min(vw - sw, vx - sw / 2)));
  const sy = Math.round(Math.max(0, Math.min(vh - sh, vy - sh / 2)));
  return {src, vw, vh, size, vx, vy, sw, sh, sx, sy, scale: size / sw};
}
/* 放大镜上一次的指针位置 + 已经画进去的那一帧（源元素的 currentTime）。
   播放中要按这个位置每帧重画，见 loupeFrameLoop。 */
const LOUPE = {pt: null, t: null, src: null};
function drawLoupe(clientX, clientY){
  LOUPE.pt = [clientX, clientY];
  const g = loupeGeom(clientX, clientY);
  if (!g){ loupeCv.style.display = 'none'; return; }
  const {src, vw, vh, size, vx, vy, sx, sy, sw, sh, scale} = g;
  const dpr = window.devicePixelRatio || 1;
  const bw = Math.round(size * dpr);
  // 尺寸没变就别重设：设 width 会清空并重建画布缓冲，播放中每帧都设会白烧一次分配
  if (loupeCv.width !== bw || loupeCv.height !== bw){
    loupeCv.width = bw; loupeCv.height = bw;
    loupeCv.style.width = size + 'px'; loupeCv.style.height = size + 'px';
  }
  loupeCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  // 放大镜是拿来「对像素」的：关掉插值，放大后能看清线到底几像素宽、黄点压在哪一像素上。
  // 开着平滑时，远处 2~3 px 的细线会被糊成一片灰，看不出吸附得正不正。
  loupeCtx.imageSmoothingEnabled = false;
  try{
    loupeCtx.drawImage(src, sx, sy, sw, sh, 0, 0, size, size);
  } catch(_){
    // 副轨还没解码出画面（preload=metadata）：这一下先不显示，别抛异常
    loupeCv.style.display = 'none'; return;
  }
  LOUPE.t = src.currentTime; LOUPE.src = src;   // 记下画进去的是哪一帧
  courtData.lines.forEach((l, li) => {
    const a = [(l.p1[0] * vw - sx) * scale, (l.p1[1] * vh - sy) * scale];
    const b = [(l.p2[0] * vw - sx) * scale, (l.p2[1] * vh - sy) * scale];
    loupeCtx.strokeStyle = COURT_COLORS[l.type] || 'rgba(255,255,255,.8)';
    loupeCtx.lineWidth = l.type === 'net' ? 2.2 : 1.8;
    loupeCtx.beginPath(); loupeCtx.moveTo(a[0], a[1]); loupeCtx.lineTo(b[0], b[1]); loupeCtx.stroke();
    [a, b].forEach((p, ei) => {
      // 正在拖的那个端点画成黄点（与 roiDraw 同色），好看清它落在十字线的哪里
      const on = courtEdit && li === courtSel && (courtSelEnd === null || courtSelEnd === ei);
      loupeCtx.beginPath(); loupeCtx.arc(p[0], p[1], on ? 4.4 : 3.6, 0, Math.PI * 2);
      loupeCtx.fillStyle = on ? 'rgba(255,225,80,.98)' : 'rgba(255,255,255,.9)';
      loupeCtx.fill();
      if (on){ loupeCtx.strokeStyle = 'rgba(0,0,0,.75)'; loupeCtx.lineWidth = 1.2; loupeCtx.stroke(); }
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
  placeLoupe(loupeCv, clientX, clientY, size);
  loupeCv.style.display = 'block';
}
/* ---------- 端点吸附 ----------
   拖动端点（黄点）时，在放大镜这块画面里找「白色块」（球场白线）和「黄色块」（网柱等），
   取离十字线最近的那一块：
     · 白色最近 → 吸到该块的中心（块内像素均值 ⇒ 落在线宽的中心线上）
     · 黄色最近 → 吸到该块内离十字线最近的像素
   颜色判据是在 annot.mp4 上实测的（绿胶 + 白线 + 黄柱），阈值见 SNAP_CFG。
   ★ 白线不能用「绝对亮度」判：远处细线只有 mn 86~107，而近处地板能到 96 —— 两者重叠，
     定死一个阈值必然二选一（曾经定 110 ⇒ 远处的线一条都吸不上）。所以按**局部对比度**判：
     线是「比周围地板明显亮的一道脊」，远处线高出 30~50，近处亮地板只高出 0~6。 */
const SNAP_CFG = {
  on: true,
  // [绝对亮度下限, 高出本地背景多少才算线, 通道极差上限]
  // 极差上限 55：实测球场白线 sp 0~42（暖光下偏黄也才 42），而黄柱 r−b 是 88~92，
  // 中间这段空档正好用来分开「暖白线」和「黄柱」—— 定 45 时暖光下的线会掉进黄色判据里。
  white: [62, 18, 55],
  // [R下限, G下限, R−B下限, G−B下限]：r−b 定 70 是为了排除暖白线（最大 42）
  yellow: [105, 85, 70, 30],
  minPx: [10, 4],              // [白块, 黄块] 最少像素数：地板上零星高光只有 1~9 px，不当线
  radius: 0.5,                 // 搜索半径 = 视野半径 × 该系数（视野外的块不吸）
};
const snapCv = document.createElement('canvas');
const snapCtx = snapCv.getContext('2d', {willReadFrequently: true});
/* thr = 这一帧、这一块视野里的白色亮度门限（由 snapProbe 按局部背景算好传进来） */
function snapKindAt(d, i, thr){
  const r = d[i], g = d[i + 1], b = d[i + 2];
  const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
  const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
  const W = SNAP_CFG.white, Y = SNAP_CFG.yellow;
  if (mn >= thr && mx - mn <= W[2]) return 1;
  if (r >= Y[0] && g >= Y[1] && r - b >= Y[2] && g - b >= Y[3]) return 2;
  return 0;
}
/* 在放大镜视野里找最近的白/黄块。返回 {x, y, kind, d}（视频像素）或 null。
   距离按「块内离十字线最近的像素」算，不是按块中心算 —— 一条线横穿视野时，
   它的中心离十字线可能很远，但线本身就在十字线脚下。 */
function snapProbe(g){
  const w = Math.round(g.sw), h = Math.round(g.sh);
  if (!(w > 2 && h > 2)) return null;
  if (snapCv.width !== w || snapCv.height !== h){ snapCv.width = w; snapCv.height = h; }
  try{ snapCtx.drawImage(g.src, g.sx, g.sy, w, h, 0, 0, w, h); }
  catch(_){ return null; }                 // 副轨还没解码出画面
  let img;
  try{ img = snapCtx.getImageData(0, 0, w, h); }catch(_){ return null; }
  const px = img.data, N = w * h;
  // 本地背景亮度 = 窗口内「最暗通道」的 20 分位：视野里绝大多数是地板，线只占少数，
  // 所以 20 分位基本就是地板亮度，而不会因为线上像素多就被抬高。
  // 用直方图求分位（256 桶），比排序快，拖端点时每帧都要算。
  const hist = new Uint32Array(256);
  for (let i = 0; i < N; i++){
    const p = i * 4, r = px[p], g = px[p + 1], b = px[p + 2];
    hist[r < g ? (r < b ? r : b) : (g < b ? g : b)]++;
  }
  let acc = 0, bg = 0;
  const want = N * 0.2;
  for (let v = 0; v < 256; v++){ acc += hist[v]; if (acc >= want){ bg = v; break; } }
  const thr = Math.max(SNAP_CFG.white[0], bg + SNAP_CFG.white[1]);
  const lab = new Uint8Array(N);
  for (let i = 0; i < N; i++) lab[i] = snapKindAt(px, i * 4, thr);
  const seen = new Uint8Array(N), stack = new Int32Array(N);
  const cx = g.vx - g.sx, cy = g.vy - g.sy;    // 十字线在采样窗口里的位置
  const best = [null, null, null];             // 1=白 2=黄 → {d, ax, ay, n, pts}
  for (let i = 0; i < N; i++){
    const k = lab[i];
    if (!k || seen[i]) continue;
    let sp = 0, n = 0, dmin = 1e9, ax = 0, ay = 0;
    const pts = [];                            // 块内像素（白块要拿它算线的走向）
    stack[sp++] = i; seen[i] = 1;
    while (sp){                                // 8 邻域连通块
      const j = stack[--sp];
      const x = j % w, y = (j / w) | 0;
      n++; pts.push(x, y);
      const d = Math.hypot(x + 0.5 - cx, y + 0.5 - cy);
      if (d < dmin){ dmin = d; ax = x + 0.5; ay = y + 0.5; }
      for (let dy = -1; dy <= 1; dy++){
        const ny = y + dy;
        if (ny < 0 || ny >= h) continue;
        for (let dx = -1; dx <= 1; dx++){
          const nx = x + dx;
          if (nx < 0 || nx >= w) continue;
          const jj = ny * w + nx;
          if (lab[jj] === k && !seen[jj]){ seen[jj] = 1; stack[sp++] = jj; }
        }
      }
    }
    const cur = best[k];
    if (!cur || dmin < cur.d) best[k] = {d: dmin, ax, ay, n, pts};
  }
  const lim = Math.min(w, h) * SNAP_CFG.radius;
  let pick = null;
  for (const k of [1, 2]){
    const b = best[k];
    if (!b || b.n < SNAP_CFG.minPx[k - 1] || b.d > lim) continue;
    if (!pick || b.d < pick.b.d) pick = {k, b};
  }
  if (!pick) return null;
  const b = pick.b;
  // 白 → 线宽的中心（见 whiteCenter）；黄 → 块内离十字线最近的像素
  let ax = b.ax, ay = b.ay;
  if (pick.k === 1){
    const c = whiteCenter(b, w, h, lab, cx, cy);
    // ★ 不变式：修正后的点必须还落在白块里。远处极淡的线（线本身只比地板亮 10~20）
    //   线宽中心可能被算到块外，落点会变成一块「不白」的地方 —— 那就退回块内最近像素。
    const xi = Math.floor(c[0]), yi = Math.floor(c[1]);
    if (xi >= 0 && xi < w && yi >= 0 && yi < h && lab[yi * w + xi] === 1){ ax = c[0]; ay = c[1]; }
  }
  // 吸附点飞太远就不吸（比如一条粗白线，中心离十字线半屏）：黄点会跑出放大镜，看着像失控
  if (Math.hypot(ax - cx, ay - cy) > lim) return null;
  return {x: g.sx + ax, y: g.sy + ay, kind: pick.k === 1 ? 'white' : 'yellow', d: b.d, n: b.n};
}
/* 白色块的「中心点」：以块内离十字线最近的像素为锚，用块的主方向当线的走向，
   取锚点在「垂直于线」方向上的中点 —— 落在白线线宽的正中，而不是边缘。
   （整块质心在断线/反光的碎片上会掉进空隙里，实测偏 4 px，不能用。） */
function whiteCenter(b, w, h, lab, cx, cy){
  const ax = b.ax, ay = b.ay, pts = b.pts;
  let sx = 0, sy = 0, n = 0;
  const near = [];
  for (let i = 0; i < pts.length; i += 2){    // 只取锚点附近 13×13，别被远处的弯折带偏
    const px = pts[i] + 0.5, py = pts[i + 1] + 0.5;
    if (Math.abs(px - ax) <= 6.5 && Math.abs(py - ay) <= 6.5){ near.push(px, py); sx += px; sy += py; n++; }
  }
  if (n < 3) return [ax, ay];
  const mx = sx / n, my = sy / n;
  let cxx = 0, cyy = 0, cxy = 0;
  for (let i = 0; i < near.length; i += 2){
    const dx = near[i] - mx, dy = near[i + 1] - my;
    cxx += dx * dx; cyy += dy * dy; cxy += dx * dy;
  }
  if (cxx + cyy < 1e-6) return [ax, ay];
  const ang = 0.5 * Math.atan2(2 * cxy, cxx - cyy);   // 主方向 = 线的走向
  const nx = -Math.sin(ang), ny = Math.cos(ang);      // 垂直于线
  const inBlk = (x, y) => {
    const xi = Math.floor(x), yi = Math.floor(y);
    return xi >= 0 && xi < w && yi >= 0 && yi < h && lab[yi * w + xi] === 1;
  };
  let tp = 0, tn = 0;
  for (let t = 0.5; t <= 6; t += 0.5){ if (!inBlk(ax + nx * t, ay + ny * t)) break; tp = t; }
  for (let t = 0.5; t <= 6; t += 0.5){ if (!inBlk(ax - nx * t, ay - ny * t)) break; tn = t; }
  const off = (tp - tn) / 2;
  const px0 = ax + nx * off, py0 = ay + ny * off;   // 中心线上的一点
  // 再沿线的走向把十字线「垂直投影」下来：锚点是最近的像素，可能在线断口旁边，
  // 不投影的话点会沿线的方向横移几像素，拖着走时看着像在线上打滑。
  const dx2 = ny, dy2 = -nx;                        // 线的走向（与 n 垂直）
  let t = (cx - px0) * dx2 + (cy - py0) * dy2;
  let fp = 0, fn = 0;
  for (let k = 0.5; k <= 8; k += 0.5){ if (!inBlk(px0 + dx2 * k, py0 + dy2 * k)) break; fp = k; }
  for (let k = 0.5; k <= 8; k += 0.5){ if (!inBlk(px0 - dx2 * k, py0 - dy2 * k)) break; fn = k; }
  t = Math.max(-fn, Math.min(fp, t));               // 投影点必须还落在白块上
  return [px0 + dx2 * t, py0 + dy2 * t];
}
/* 拖动端点时调用：返回 {p: 归一化坐标, kind: 'white'|'yellow'}；没吸到返回 null。 */
function snapEndpoint(g){
  if (!SNAP_CFG.on || !g) return null;
  const hit = snapProbe(g);
  if (!hit) return null;
  return {p: [hit.x / g.vw, hit.y / g.vh], kind: hit.kind, d: hit.d};
}
/* 「吸附」勾选：记住选择（和 debug 放大镜一样存 localStorage） */
(function(){
  const chk = $('courtSnapChk');
  if (!chk) return;
  try{ if (localStorage.getItem('court.snap') === '0') SNAP_CFG.on = false; }catch(_){}
  chk.checked = SNAP_CFG.on;
  chk.onchange = () => {
    SNAP_CFG.on = chk.checked;
    if (!SNAP_CFG.on) courtSnapInfo = '';
    try{ localStorage.setItem('court.snap', SNAP_CFG.on ? '1' : '0'); }catch(_){}
  };
})();
/* 放大窗位置：默认在光标「左上角」（不挡视线）。左上角超出画面区时不翻面，
   而是**贴紧画面边缘**；只有贴边后的窗口会压到鼠标指针时，才换到右下角。
   球场标定的放大镜和 debug 放大镜共用这一套。 */
function placeLoupe(el, clientX, clientY, size){
  const s = $('stage').getBoundingClientRect();
  const cx = clientX - s.left, cy = clientY - s.top;
  const PAD = 18;
  const fx = v => Math.max(0, Math.min(v, Math.max(0, s.width - size)));
  const fy = v => Math.max(0, Math.min(v, Math.max(0, s.height - size)));
  // 窗口是否压到指针（左右各留 2 px 余量，边框不贴着光标）
  const hit = (x, y) => cx > x - 2 && cx < x + size + 2 && cy > y - 2 && cy < y + size + 2;
  let lx = fx(cx - size - PAD), ly = fy(cy - size - PAD);
  if (hit(lx, ly)){                       // 贴边后仍压到指针 → 换到右下角
    lx = fx(cx + PAD); ly = fy(cy + PAD);
    if (hit(lx, ly)){ lx = fx(0); ly = fy(0); }   // 窗口比画面还大时退到左上角
  }
  el.style.left = lx + 'px';
  el.style.top = ly + 'px';
}
/* ---------- debug「放大镜」 ----------
   勾上后用鼠标在播放画面上悬停，光标旁出现一块局部放大图（和球场标定里的放大镜同一个思路）：
   从 video 上抓一小块源区域，放大画到固定尺寸的小画布上；倍率按「屏幕上看到的画面」算
   （2× 就是这个细节在屏幕上看着比原来大两倍），所以 1080p 的片子在窗口里缩放显示时，
   倍率依然是所见即所得。人形框/骨架（dbgCv）、球场线（roiCv）这些叠加层用同样的源区域
   一并拷进来，放大后仍然对得上画面。
   ★ 多机位：指针落在哪条轨道的格子里就从哪条轨道的 video 取样。以前硬写主视频，
     副轨画面上 hover 什么都不出（用户报的「只有一个画面上有放大镜」就是这个）。 */
function magHide(){
  MAG.pt = null;
  if (magCv.style.display !== 'none') magCv.style.display = 'none';
}
/* 指针下面是哪条轨道的画面。多机位时每个画面都是「原片矩形 + clipPath」：
   元素矩形互相重叠、被裁掉的那半截也还留在 rect 里，所以只能按排版格子（D.trackCell）判。 */
function trackCellAt(clientX, clientY){
  const cells = D.trackCell || [];
  const st = $('stage').getBoundingClientRect();
  const x = clientX - st.left, y = clientY - st.top;
  for (let i = 0; i < cells.length; i++){
    const c = cells[i];
    if (!c || !c.box || !c.el) continue;
    if (c.el.style.display === 'none' || !(c.el.videoWidth > 0)) continue;
    const b = c.box;
    if (x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h) return c;
  }
  // 排版格子还没算出来（刚打开视频 / 刚加轨）：单画面就退回主视频的老口径
  if (!cells.length && video.style.display !== 'none' && video.videoWidth > 0){
    const r = mediaRect(video);
    if (clientX >= r.left && clientX <= r.left + r.width &&
        clientY >= r.top && clientY <= r.top + r.height) return {el: video, box: null};
  }
  return null;
}
/* 画面上真正看得见的那块 = 画面矩形 ∩ 排版格子。裁剪过的轨道元素比格子大一圈，
   放大镜取样必须限定在这块里，否则会放大到被裁掉的画面（镜里的东西屏幕上根本没有）。 */
function magVisibleRect(cell, mr){
  if (!cell || !cell.box) return mr;
  const st = $('stage').getBoundingClientRect();
  const L = Math.max(mr.left, st.left + cell.box.x);
  const T = Math.max(mr.top, st.top + cell.box.y);
  const R = Math.min(mr.left + mr.width, st.left + cell.box.x + cell.box.w);
  const B = Math.min(mr.top + mr.height, st.top + cell.box.y + cell.box.h);
  if (R - L < 2 || B - T < 2) return mr;
  return {left: L, top: T, width: R - L, height: B - T};
}
function drawMag(clientX, clientY){
  if (!MAG.on || courtEdit){ magCv.style.display = 'none'; return; }
  const cell = trackCellAt(clientX, clientY);
  const el = cell && cell.el;
  if (!el || !el.videoWidth || !el.clientWidth){ magCv.style.display = 'none'; return; }
  const mr = mediaRect(el);                    // 元素里真正显示画面的矩形（object-fit 留黑边时排除黑边）
  const vis = magVisibleRect(cell, mr);        // 再按格子裁掉「被 clip 掉」的部分
  if (clientX < vis.left || clientY < vis.top ||
      clientX > vis.left + vis.width || clientY > vis.top + vis.height){
    magCv.style.display = 'none'; return;
  }
  const size = 240;
  const dpr = window.devicePixelRatio || 1;
  const bw = Math.round(size * dpr);
  if (magCv.width !== bw || magCv.height !== bw){
    magCv.width = bw; magCv.height = bw;
    magCv.style.width = size + 'px'; magCv.style.height = size + 'px';
  }
  magCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  magCtx.clearRect(0, 0, size, size);
  const zoom = Math.max(1, MAG.zoom || 4);
  const vw = el.videoWidth, vh = el.videoHeight;
  const k = vw / mr.width;                     // 屏幕 px → 视频 px
  const spanS = size / zoom;                   // 源区域在屏幕上占多少 px
  // 可见区在视频像素里的范围：取样不许越出它（裁剪/黑边之外的画面不在屏幕上）
  const vx0 = Math.max(0, (vis.left - mr.left) * k);
  const vy0 = Math.max(0, (vis.top - mr.top) * k);
  const vx1 = Math.min(vw, (vis.left + vis.width - mr.left) * k);
  const vy1 = Math.min(vh, (vis.top + vis.height - mr.top) * k);
  const sw = Math.min(spanS * k, vx1 - vx0, vy1 - vy0);   // 源区域（视频 px，正方形）
  if (!(sw > 0)){ magCv.style.display = 'none'; return; }
  const sh = sw;
  const x = clientX - mr.left, y = clientY - mr.top;
  const sx = Math.max(vx0, Math.min(vx1 - sw, (x - spanS / 2) * k));
  const sy = Math.max(vy0, Math.min(vy1 - sh, (y - spanS / 2) * k));
  const sc = size / sw;                        // 源区域 → 画布的缩放（实际生效倍率）
  // ≥8× 用硬像素（邻点），别糊成一团；低倍率还是平滑更自然
  magCtx.imageSmoothingEnabled = sc < 8;
  magCtx.drawImage(el, sx, sy, sw, sh, 0, 0, size, size);
  // debug 叠加层（人形框/骨架/地面活动）：画布像素 ↔ 画面矩形是等比映射，直接按比例切同一块贴上来。
  // 球场线（roiCv）故意不拷：那层有整片半透明分区底色和文字标签，放大后是一大块色块，
  // 反而看不清画面；标定球场时用它自己的放大镜（loupeCv）就够了。
  // ★ 调试层只铺在主视频上（dbgLayout 按 video 的矩形定位），副轨没有可拷的叠加层。
  const ssx = sx / k, ssy = sy / k, sspan = sw / k;     // 源区域（屏幕 px，相对画面左上）
  if (el === video && dbgCv && dbgCv.style.display !== 'none' && dbgCv.width && dbgCv.clientWidth){
    const px = ssx / mr.width * dbgCv.width, py = ssy / mr.height * dbgCv.height;
    const pw = sspan / mr.width * dbgCv.width, ph = sspan / mr.height * dbgCv.height;
    if (pw > 0.5 && ph > 0.5) magCtx.drawImage(dbgCv, px, py, pw, ph, 0, 0, size, size);
  }
  // 十字丝：标出「正在看的那个点」（源区域被画面边缘钳住时也跟着偏）
  const cx = ((x * k) - sx) * sc, cy = ((y * k) - sy) * sc;
  magCtx.strokeStyle = 'rgba(255,255,255,.9)'; magCtx.lineWidth = 1;
  magCtx.beginPath();
  magCtx.moveTo(cx - 9, cy); magCtx.lineTo(cx + 9, cy);
  magCtx.moveTo(cx, cy - 9); magCtx.lineTo(cx, cy + 9);
  magCtx.stroke();
  // 实际倍率 = 画布尺寸 / 源区域在屏幕上占的 px（源区域被画面边缘钳住时会和选择值不同）
  const realZoom = size / (sw / k);
  magCtx.font = '12px "Segoe UI",sans-serif';
  magCtx.fillStyle = 'rgba(255,255,255,.85)';
  magCtx.fillText((Math.round(realZoom * 10) / 10) + '×', 6, size - 7);
  placeLoupe(magCv, clientX, clientY, size);
  magCv.style.display = 'block';
}
/* 勾选 / 倍率：记住选择，改完立刻按上一次的悬停位置重画 */
(function(){
  const chk = $('magChk'), sel = $('magSel');
  if (!chk || !sel) return;
  try{
    const o = JSON.parse(localStorage.getItem('tl.mag') || '{}');
    MAG.on = !!o.on;
    if (+o.zoom > 0) MAG.zoom = +o.zoom;
  }catch(_){}
  chk.checked = MAG.on;
  sel.value = String(MAG.zoom);
  if (sel.value !== String(MAG.zoom)) sel.value = '4';
  const saveMag = () => {
    try{ localStorage.setItem('tl.mag', JSON.stringify({on: MAG.on, zoom: MAG.zoom})); }catch(_){}
  };
  chk.onchange = () => {
    MAG.on = chk.checked;
    saveMag();
    if (!MAG.on) magHide();
  };
  sel.onchange = () => {
    MAG.zoom = Math.max(1, +sel.value || 4);
    saveMag();
    if (MAG.on && MAG.pt) drawMag(MAG.pt[0], MAG.pt[1]);
  };
})();
/* 悬停跟随：点在画面上才显示（播放条 / 右上角圆标不触发） */
$('stage').addEventListener('pointermove', e => {
  if (!MAG.on) return;
  if (e.target.closest('#videobar') || e.target.closest('#lives') ||
      e.target.closest('button') || e.target.closest('select')){
    magHide(); return;
  }
  MAG.pt = [e.clientX, e.clientY];
  drawMag(e.clientX, e.clientY);
});
$('stage').addEventListener('pointerleave', () => { if (MAG.on) magHide(); });
/* 播放中画面一直在变 → 每帧按上一次位置重画（暂停时也保持显示，不闪） */
(function magFrameLoop(){
  if (MAG.on && MAG.pt) drawMag(MAG.pt[0], MAG.pt[1]);
  requestAnimationFrame(magFrameLoop);
})();
/* 场地标定的放大镜同样要跟播放刷新：以前它只在 pointermove/pointerdown 里重画，
   鼠标一停（对端点时基本都是停着的）镜里就冻在停下那一帧，视频继续播也不变。
   这里按上一次指针位置重画；源画面没换帧（暂停 / 同一帧内 rAF 跑了两次）就跳过。 */
(function loupeFrameLoop(){
  // 只在「已经显示着」时重画：鼠标移出画面 / 切出编辑后 loupe 已隐藏，别再空转
  if (courtEdit && LOUPE.pt && loupeCv.style.display !== 'none'){
    const src = courtTargetEl();
    if (src !== LOUPE.src || src.currentTime !== LOUPE.t) drawLoupe(LOUPE.pt[0], LOUPE.pt[1]);
  }
  requestAnimationFrame(loupeFrameLoop);
})();
function courtInfoText(){
  const el = $('courtInfo');
  if (!el) return;                       // 标定浮条可能还没建好
  if (courtSel < 0 || !courtData.lines[courtSel]){
    // 没选中线时也不留空白：吸附被关掉要说出来（否则拖端点没反应，看不出是开关还是算法）
    el.textContent = (courtEdit && SNAP_CFG && !SNAP_CFG.on) ? '吸附：关（勾上浮条 ☑ 吸附）' : '';
    return;
  }
  const l = courtData.lines[courtSel];
  let s = '「' + courtLineName(l) + '」#' + (courtSel + 1);
  if (courtSelEnd !== null){
    const p = courtSelEnd ? l.p2 : l.p1;
    s += ' 端点' + (courtSelEnd + 1) + '：x ' + (p[0] * 100).toFixed(1) +
         '%  y ' + (p[1] * 100).toFixed(1) + '%';
  } else {
    s += '（整条线）';
  }
  // 吸附关着的时候必须显眼：拖端点「一点反应都没有」时，先让人知道是开关，不是坏了
  if (SNAP_CFG && !SNAP_CFG.on) s += '  ·  吸附：关（勾上浮条 ☑ 吸附）';
  else if (courtSnapInfo) s += '  ·  吸附：' + courtSnapInfo;
  el.textContent = s;
}
function postCourtState(data){
  if (!D.path) return;
  /* `court` 是老字段：机标 / 脚点只认这一条单应，恒取主轨**最早**那条标定（courts 按 t 升序）。
     主轨其余标定只进 tracks，给裁剪 / 显示用，不参与机标。 */
  const mc = (D.tracks[0] && D.tracks[0].courts[0]) ? D.tracks[0].courts[0].court : data;
  // 一次请求同时写 court（老字段，机标/脚点只认它）和 tracks，避免两次请求互相盖回
  fetch('/api/state', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({path: D.path, court: mc, tracks: tracksPayload()})}).catch(() => {});
}
function saveCourtSoon(){
  clearTimeout(courtSaveT);
  // ★ 标定编辑期间只改草稿（courtData），不碰 D.tracks：
  //   以前这里一边拖一边写回轨道 → 裁剪框跟着变 → 时间轴缩略图在拖动时不停重抽，
  //   而且一松手就落盘了、取消不掉。现在只有点「保存」才写回（courtSave）。
  if (courtEdit) return;
  courtSaveT = setTimeout(() => {
    if (!D.path) return;
    const data = normCourt({lines: courtData.lines, net_px: courtData.netPx});
    const p = D.courtPick;
    if (p && p.i != null && D.tracks[p.i] && D.tracks[p.i].courts[p.k]){
      D.tracks[p.i].courts[p.k].court = data;
    } else if (D.tracks[0] && !(D.tracks[0].courts || []).length){
      // 老项目从右侧「球场标定」面板直接开画：给主轨补一条 t=0 的标定
      D.tracks[0].courts = [{t: 0, court: data}];
      D.courtPick = {i: 0, k: 0};
    }
    postCourtState(data);
    applyLayout();
  }, 350);
}
function setCourtEdit(on){
  courtEdit = !!on;
  if (!courtEdit) courtMax = false;
  document.body.classList.toggle('court-edit', courtEdit);
  document.body.classList.toggle('court-max', courtEdit && courtMax);
  const btn = $('courtEditBtn');           // 面板已删：浮条上的「保存标定」接管
  if (btn){
    btn.textContent = courtEdit ? '保存' : '编辑';
    btn.classList.toggle('on', courtEdit);
  }
  roiCv.style.pointerEvents = courtEdit ? 'auto' : 'none';
  roiCv.style.cursor = courtEdit ? 'move' : 'default';
  if (!courtEdit){ LOUPE.pt = null; loupeCv.style.display = 'none'; }
  courtInfoText();
  // 进出都重排：进 = 铺满窗口的原片；出 = 回到时间轴上的多机位排版（按新裁剪框）
  applyLayout();
  roiLayout();
}
/* 进标定编辑：画面切换成「这条轨道的原片铺满窗口」。
   k >= 0 = 改已存的标定；isNew = 新增（先不写进 D.tracks，保存时才 push）。
   编辑期间所有改动都只在 courtData 这个草稿里，缩略图/播放窗口不受影响。 */
function seedCourtFor(tr, localT){
  let base = null;
  for (const c of ((tr && tr.courts) || [])){
    if (!base || Math.abs(c.t - localT) < Math.abs(base.t - localT)) base = c;
  }
  if (base) return base.court;
  const m = D.tracks[0] && D.tracks[0].courts && D.tracks[0].courts[0];
  return m ? m.court : null;
}
function beginCourtEdit(i, k, localT, isNew){
  const tr = D.tracks[i];
  if (!tr) return;
  if (courtEdit) courtCancel(true);          // 已经在标另一条：先把上一条恢复原样
  const saved = (!isNew && tr.courts[k]) ? tr.courts[k] : null;
  courtDraft = {
    i,
    k: saved ? k : -1,
    t: saved ? +saved.t : Math.max(0, +(localT || 0)),
    orig: saved ? JSON.parse(JSON.stringify(saved.court)) : null
  };
  D.courtPick = {i, k: saved ? k : -1};
  D.courtTrack = i;
  courtSel = -1; courtSelEnd = null;
  setCourt(saved ? saved.court : seedCourtFor(tr, courtDraft.t));
  courtMax = true;
  setCourtEdit(true);
  // 跳到这条标定生效的那一帧：要改的就是这一帧上的线
  seekProject(courtDraft.t + (+tr.offset || 0));
  applyLayout();
  draw();
  toast((isNew ? '新增' : '编辑') + '场地标定 @ ' + fmt(courtDraft.t) +
        '：拖端点/线身改线，右键自定义线改名/删除（红线固定），空白处右键加线；右上角「保存」写回，Esc 取消', 6000);
}
/* 保存：把草稿写回轨道（老标定改 court，新标定 push），再落盘 */
function courtSave(){
  if (!courtDraft){ setCourtEdit(false); return; }
  const d = courtDraft;
  const tr = D.tracks[d.i];
  const data = normCourt({lines: courtData.lines, net_px: courtData.netPx});
  clearTimeout(courtSaveT);
  let at = d.t;
  if (tr){
    if (d.k >= 0 && tr.courts[d.k]){
      tr.courts[d.k].court = data;
      D.courtPick = {i: d.i, k: d.k};
      at = tr.courts[d.k].t;
    } else {
      const nc = {t: +d.t.toFixed(2), court: data};
      tr.courts.push(nc);
      tr.courts.sort((a, b) => a.t - b.t);
      D.courtPick = {i: d.i, k: tr.courts.indexOf(nc)};
      at = nc.t;
    }
    D.courtTrack = d.i;
  }
  courtDraft = null;
  setCourtEdit(false);
  closeCourtRename();
  invalidateGroundCache();            /* 标定变了：追踪/脚点缓存作废 */
  postCourtState(data);               // 立刻写盘（不等 saveCourtSoon 的防抖）
  applyLayout(); draw();
  /* 主轨第 2 条之后的标定不参与机标（机标只认 courts[0]，即最早那条）——保存时说清楚 */
  let msg = '场地标定已保存 @ ' + fmt(at);
  let ms = 2600;
  if (d.i === 0 && tr && tr.courts.length > 1 && D.courtPick && D.courtPick.k > 0){
    msg += '  ·  注意：这条不参与机标（机标只认第 1 条 ' + fmt(tr.courts[0].t) +
           '），只影响画面裁剪 / 显示';
    ms = 8000;
  } else if (d.i === 0 && tr && tr.courts.length > 1 && D.courtPick && D.courtPick.k === 0){
    msg += '  ·  这是最早的一条：机标用的就是它';
    ms = 6000;
  }
  toast(msg, ms);
}
/* 取消：丢掉草稿；改已有标定时把 D.tracks 里的值恢复原样（其实从没被改过） */
function courtCancel(silent){
  const d = courtDraft;
  courtDraft = null;
  clearTimeout(courtSaveT);
  if (d){
    const tr = D.tracks[d.i];
    if (tr){
      if (d.k >= 0 && tr.courts[d.k] && d.orig) tr.courts[d.k].court = normCourt(d.orig);
      D.courtPick = {i: d.i, k: d.k};
      D.courtTrack = d.i;
    }
    // 画面回到「播放头这一刻实际生效的那套标定」
    const lt = Math.max(0, phNow() - (+((tr && tr.offset) || 0)));
    const now = (tr && courtOfTrackAt(tr, lt)) || (tr && tr.courts && tr.courts[0]) || null;
    setCourt(now ? now.court : (d.orig || null));
  }
  setCourtEdit(false);
  closeCourtRename();
  applyLayout(); draw();
  if (!silent) toast('已取消：这次没保存的改动已丢弃', 2600);
}
/* 标定层铺满整个 stage，鼠标坐标要换算到「正在标的那块画面」上（和放大镜用同一份矩形） */
function courtPaneRect(){
  return mediaRect(courtTargetEl());
}
function courtPointFromEvent(e){
  const r = courtPaneRect();
  return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
          Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
}
function clampPt(p){
  return [Math.min(1, Math.max(0, p[0])), Math.min(1, Math.max(0, p[1]))];
}
function distToSegPt(px, py, a, b, w, h){
  const x1 = a[0] * w, y1 = a[1] * h, x2 = b[0] * w, y2 = b[1] * h;
  const dx = x2 - x1, dy = y2 - y1;
  const den = dx * dx + dy * dy || 1;
  const t = Math.min(1, Math.max(0, ((px - x1) * dx + (py - y1) * dy) / den));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}
function nearestEndpoint(px, py, r){
  let best = null, bd = 16;                 // 端点只有 6~9 px 大，16 px 以内算点到它
  courtData.lines.forEach((l, i) => {
    [l.p1, l.p2].forEach((p, e) => {
      const d = Math.hypot((p[0] * r.width) - px, (p[1] * r.height) - py);
      if (d < bd){ bd = d; best = {i, e, d}; }
    });
  });
  return best;
}
/* ★ 命中按「画出来的那一段」判（courtDrawSeg），不是按两个标定点判：
   左/右/近/远这几条线会被场地角点拉长或挪位，按标定点判就会出现
   「线明明看得见、点上去却选不中」（用户 2026-12-08 报的）。 */
function nearestLine(px, py, r){
  const z = courtZones(), np = netPlaneCorners();
  let best = null, bd = 16;
  courtData.lines.forEach((l, i) => {
    const [a, b] = courtDrawSeg(l, z, np);
    const d = distToSegPt(px, py, a, b, r.width, r.height);
    if (d < bd){ bd = d; best = {i, d}; }
  });
  return best;
}
roiCv.addEventListener('pointerdown', e => {
  if (!courtEdit || e.button !== 0) return;      // 右键留给菜单，别在这儿起拖动
  drawLoupe(e.clientX, e.clientY);
  const r = courtPaneRect();
  const px = e.clientX - r.left, py = e.clientY - r.top;
  const [x, y] = courtPointFromEvent(e);
  const ep = nearestEndpoint(px, py, r);
  const ln = nearestLine(px, py, r);
  if (ep){
    /* ★ 端点优先（16 px 命中半径内一律拖端点），不再和线身比远近。
       以前是「ep.d <= ln.d + 2」，而线身判据用的是**画出来的那段**（courtDrawSeg，
       内建线被场地角点拉长到两个角），端点正好压在这段线上 ⇒ ln.d≈0，
       于是只有「垂直方向偏 2 px 以内」才算点到端点；鼠标沿线方向偏 3 px 就变成
       「拖整条线」，而拖整条线根本不走吸附 —— 用户报的「完全不吸附」就是这个。
       端点是一颗 6~9 px 的小圆点，能命中它就该拖它；要整条线平移，往线中间抓。 */
    courtSel = ep.i; courtSelEnd = ep.e;
    courtDrag = {i: ep.i, e: ep.e};
  } else if (ln){
    // 点在线的任何位置 → 选中整条线（白点变红点），拖就走整条线
    courtSel = ln.i; courtSelEnd = null;
    const l = courtData.lines[ln.i];
    courtDrag = {i: ln.i, whole: true, start: [x, y],
                 orig: {p1: [...l.p1], p2: [...l.p2]}};
  } else {
    courtSel = -1; courtSelEnd = null; courtDrag = null;
    courtInfoText(); roiDraw(); return;
  }
  try { roiCv.setPointerCapture(e.pointerId); } catch(_){}
  courtInfoText(); roiDraw();
  e.preventDefault();
});
roiCv.addEventListener('pointermove', e => {
  if (!courtEdit) return;
  if (!courtDrag){ drawLoupe(e.clientX, e.clientY); return; }
  const p = courtPointFromEvent(e);
  const l = courtData.lines[courtDrag.i];
  if (!l){ drawLoupe(e.clientX, e.clientY); return; }
  courtSnapInfo = '';
  if (courtDrag.whole){
    const o = courtDrag.orig, s = courtDrag.start;
    const dx = p[0] - s[0], dy = p[1] - s[1];
    const cp = clipSegNorm([o.p1[0] + dx, o.p1[1] + dy],
                           [o.p2[0] + dx, o.p2[1] + dy]);
    if (cp){ l.p1 = cp[0]; l.p2 = cp[1]; }
  } else {
    let q = clampPt(p);
    // ★ 端点吸附：十字线在鼠标处，吸附结果可能偏开几个像素（红点落到线的中心线上）。
    //   几何和放大镜共用一份，保证「镜里看到的那块」就是「吸的那块」。
    const sn = snapEndpoint(loupeGeom(e.clientX, e.clientY));
    if (sn){
      courtSnapInfo = sn.kind === 'white' ? '白色块中心' : '黄色块';
      q = clampPt(sn.p);
    }
    if (courtDrag.e === 0) l.p1 = q; else l.p2 = q;
  }
  courtInfoText(); roiDraw(); saveCourtSoon();
  // ★ 放大镜必须「先更新端点、后画面」：反过来画，镜里的端点会永远落后一帧，
  //   手一停就定格在偏位上（用户报的「黄点不在十字线上」就是这个）。
  drawLoupe(e.clientX, e.clientY);
});
roiCv.addEventListener('pointerup', e => {
  if (!courtDrag) return;
  courtDrag = null;
  courtSnapInfo = '';                 // 松手后不再显示上一次的吸附类型
  courtInfoText();
  try { roiCv.releasePointerCapture(e.pointerId); } catch(_){}
  // 注意：这里**不**作废追踪/脚点缓存 —— 拖线现在只是草稿，标定还没落盘；
  // 真正改标定的是 courtSave()，缓存在那里统一作废。
  saveCourtSoon();
});
roiCv.addEventListener('pointerleave', () => { LOUPE.pt = null; loupeCv.style.display = 'none'; });
/* ---------- 右键菜单（只在标定中）：加线 / 改名 / 删除 ----------
   以前的菜单是「线的类别：左边线/右边线/…」，用户 2026-12-08 要求全部去掉：
   线怎么用就怎么看，分类那套不再暴露在界面上。 */
function courtMenuItem(m, text, fn, head){
  const d = document.createElement('div');
  d.textContent = text;
  if (head) d.className = 'head';
  else d.onclick = ev => { ev.stopPropagation(); m.style.display = 'none'; fn(); };
  m.appendChild(d);
}
function placeMenuAt(m, x, y){
  m.style.display = 'block';
  const rect = m.getBoundingClientRect();
  m.style.left = Math.min(x, window.innerWidth - rect.width - 8) + 'px';
  m.style.top = Math.min(y, window.innerHeight - rect.height - 8) + 'px';
}
/* 内建标线（红线的 8 条：左右边线/近远底线/球网投影/网带/左右立柱）是几何基准，
   ★ 不允许改名、不允许删除（用户 2026-12-08 明确要求「保留标线（红色线）」）。
   只有自己加的参考线（type='extra'）才可改名/删除。 */
function courtLineLocked(l){
  return !!(l && COURT_TYPES.includes(l.type));
}
function openCourtLineMenu(x, y, idx){
  const m = $('menu');
  m.innerHTML = '';
  const l = (idx != null) ? courtData.lines[idx] : null;
  if (l) courtMenuItem(m, '标线「' + courtLineName(l) + '」', null, true);
  else courtMenuItem(m, '在这一点加一条标线', null, true);
  if (l && courtLineLocked(l)){
    // 内建线：菜单里只说明情况，不给改名/删除（灰色、点不动）
    const d = document.createElement('div');
    d.className = 'head';
    d.textContent = '内建标线 · 不能改名或删除';
    m.appendChild(d);
    CourtMenuSep(m);
  } else if (l){
    courtMenuItem(m, '改名…', () => openCourtRename(idx));
    courtMenuItem(m, '删除这条标线', () => deleteCourtLine(idx));
    CourtMenuSep(m);
  }
  const pt = courtPointFromEvent({clientX: x, clientY: y});
  courtMenuItem(m, '增加标线', () => addCourtLineAt(pt));
  const missing = COURT_TYPES.filter(t => !courtData.lines.some(q => q.type === t));
  if (missing.length){
    CourtMenuSep(m);
    courtMenuItem(m, '恢复内建标线（' + missing.map(t => COURT_TYPE_NAMES[t]).join('、') + '）',
                  () => restoreBuiltinLines());
  }
  placeMenuAt(m, x, y);
}
function CourtMenuSep(m){
  const d = document.createElement('div');
  d.className = 'sep';
  m.appendChild(d);
}
/* 在某个点上加一条横着的参考线（type='extra'，不参与单应/分区），直接弹改名框 */
function addCourtLineAt(p){
  const half = 0.12;
  let x1 = p[0] - half, x2 = p[0] + half;
  if (x1 < 0.01){ x1 = 0.01; x2 = Math.min(0.99, x1 + half * 2); }
  if (x2 > 0.99){ x2 = 0.99; x1 = Math.max(0.01, x2 - half * 2); }
  const y = Math.min(0.98, Math.max(0.02, p[1]));
  courtData.lines.push({p1: [x1, y], p2: [x2, y], type: COURT_EXTRA_TYPE, name: courtAutoName()});
  courtSel = courtData.lines.length - 1; courtSelEnd = null; courtDrag = null;
  invalidateGroundCache();
  courtInfoText(); roiLayout(); saveCourtSoon();
  openCourtRename(courtSel);            // 名字已填好并选中，回车就收下
}
function deleteCourtLine(idx){
  const l = courtData.lines[idx];
  if (!l) return;
  const nm = courtLineName(l);
  if (courtLineLocked(l)){                 // 内建红线不许删（菜单里已不给入口，这里再兜一道）
    toast('「' + nm + '」是内建标线，不能删除', 2600);
    return;
  }
  courtData.lines.splice(idx, 1);
  if (courtSel === idx) courtSel = -1;
  else if (courtSel > idx) courtSel--;
  courtSelEnd = null; courtDrag = null;
  invalidateGroundCache();
  courtInfoText(); roiLayout(); saveCourtSoon();
  toast('已删除「' + nm + '」' + (courtEdit ? '（点「取消」可撤回）' : ''), 2600);
}
function restoreBuiltinLines(){
  const missing = COURT_TYPES.filter(t => !courtData.lines.some(q => q.type === t));
  let n = 0;
  for (const t of missing){
    const d = COURT_DEFAULT.lines.find(q => q.type === t);
    if (d){ courtData.lines.push({p1: [...d.p1], p2: [...d.p2], type: t}); n++; }
  }
  invalidateGroundCache();
  courtInfoText(); roiLayout(); saveCourtSoon();
  toast(n ? ('已把 ' + n + ' 条内建标线补回默认位置') : '内建标线都在，没缺', 2600);
}
/* ---------- 改名（小弹窗） ---------- */
let courtNameIdx = -1;
function openCourtRename(idx){
  const l = courtData.lines[idx];
  if (!l) return;
  if (courtLineLocked(l)){                 // 内建红线不许改名（菜单里已不给入口，这里再兜一道）
    toast('「' + courtLineName(l) + '」是内建标线，不能改名', 2600);
    return;
  }
  const box = $('courtNameBox'), inp = $('courtNameIn'), err = $('courtNameErr');
  if (!box || !inp) return;
  courtNameIdx = idx;
  $('courtNameTitle').textContent = '给「' + courtLineName(l) + '」改名（不能与内建标线或其它标线重名）';
  inp.value = courtLineName(l);
  err.textContent = '';
  box.style.display = 'block';
  inp.focus(); inp.select();
}
function closeCourtRename(){
  const box = $('courtNameBox');
  if (box) box.style.display = 'none';
  courtNameIdx = -1;
}
function commitCourtRename(){
  const idx = courtNameIdx, l = courtData.lines[idx];
  if (!l) return closeCourtRename();
  if (courtLineLocked(l)){ closeCourtRename(); return; }   // 内建线：直接关掉，不改
  const inp = $('courtNameIn'), err = $('courtNameErr');
  const raw = String(inp.value || '').trim();
  if (!raw){ err.textContent = '名字不能为空'; return; }
  const why = courtNameTaken(raw, idx);
  if (why === 'builtin'){ err.textContent = '「' + raw + '」是内建标线的名字，不能占用'; return; }
  if (why === 'used'){ err.textContent = '已经有同名标线了：' + raw; return; }
  l.name = (raw === COURT_TYPE_NAMES[l.type]) ? '' : raw;   // 内建线改回原名 = 不存 name
  closeCourtRename();
  courtInfoText(); roiLayout(); saveCourtSoon();
  toast('这条标线改名为「' + courtLineName(l) + '」' +
        (courtEdit ? '（点「保存」才写盘）' : ''), 2400);
}
(function courtRenameUi(){
  const box = $('courtNameBox');
  if (!box) return;
  $('courtNameOk').onclick = commitCourtRename;
  $('courtNameCancel').onclick = () => { closeCourtRename(); roiLayout(); };
  /* 键盘要就地拦下：document 上那条快捷键监听会把空格当播放、Esc 当取消标定 */
  box.addEventListener('keydown', ev => {
    ev.stopPropagation();
    if (ev.key === 'Enter'){ ev.preventDefault(); commitCourtRename(); }
    else if (ev.key === 'Escape'){ ev.preventDefault(); closeCourtRename(); roiLayout(); }
  });
})();
roiCv.addEventListener('contextmenu', e => {
  if (!courtEdit) return;
  e.preventDefault(); e.stopPropagation();
  const r = courtPaneRect();
  const ln = nearestLine(e.clientX - r.left, e.clientY - r.top, r);
  if (ln){
    courtSel = ln.i; courtSelEnd = null; courtInfoText(); roiDraw();
    openCourtLineMenu(e.clientX, e.clientY, ln.i);
  } else {
    courtSel = -1; courtSelEnd = null; courtInfoText(); roiDraw();
    openCourtLineMenu(e.clientX, e.clientY, null);
  }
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
    invalidateGroundCache();
    courtSel = -1; courtSelEnd = null;
    courtInfoText(); roiLayout(); saveCourtSoon();
    toast('检测到 ' + courtData.lines.length + ' 条线；右键自定义线可改名/删除，空白处右键可加线');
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
// debug 叠加层各自独立：地面活动（帧差）/ 两个第二步姿态实验变体
const POSE_META = [
  // lane：时间轴左侧的轨道名（左侧留出勾选框，起始 x 见 LABX）。短名，写全称会被裁掉。
  {key: 'ylp640_320', label: '人形640+320', lane: '640+320', short: '320', color: '#22d3ee'},
  {key: 'ylp640_256', label: '人形640+256', lane: '640+256', short: '256', color: '#60a5fa'},
];
// 实际启用的姿态实验变体下标（geom 画几条轨道、哪几个叠加层、算哪几份腕速都看它）
const POSE_ON = POSE_META.map((m, i) => i).filter(i => !POSE_META[i].off);
const DBG = { diff: false, vhit: false, fix: [false, false, false, false], pose: [false, false] };
function dbgAny(){ return DBG.diff || DBG.pose.some(Boolean) || DBG.fix.some(Boolean); }
function saveDbg(){
  try{ localStorage.setItem('tl.dbg', JSON.stringify(DBG)); }catch(_){}
}
function applyPeopleAlgo(){
  if (!dbgAny()){ dbgCv.style.display = 'none'; return; }
  dbgLayout();
  if (DBG.diff) loadGround();
  if (DBG.pose.some(Boolean) || DBG.fix.some(Boolean)) ensurePoseExp();
  drawDbgOverlay();
}
/* debug 叠加层开关：勾选框画在时间轴轨道名左侧（见 laneChk），不再放 debug 面板里。
   kind='diff'：地面活动（帧差）；kind='pose'：第二步姿态实验变体；
   kind='fix'：脚点修正对比（4 条轨道：无修正/时域平滑/卡尔曼/分支A） */
function toggleDbg(kind, idx){
  if (kind === 'diff') DBG.diff = !DBG.diff;
  else if (kind === 'fix'){
    DBG.fix[idx] = !DBG.fix[idx];        // 每条修正轨道一个独立开关
    if (DBG.fix[idx]) ensurePoseExp();
  }
  else {
    DBG.pose[idx] = !DBG.pose[idx];
    if (DBG.pose[idx]) ensurePoseExp();
  }
  saveDbg();
  applyPeopleAlgo();
  fitCanvas();
  draw();
}
/* 勾选状态只从 localStorage 恢复（面板里已经没有 checkbox 了） */
(function restoreDbg(){
  try{
    const o = JSON.parse(localStorage.getItem('tl.dbg') || '{}');
    DBG.diff = !!o.diff;
    /* fix 兼容两种旧格式：布尔（4 条共用）→ 展开成 4 个 true；数组 → 逐条取 */
    if (Array.isArray(o.fix)) DBG.fix = FIX_MODES.map((_, k) => !!o.fix[k]);
    else DBG.fix = FIX_MODES.map(() => !!o.fix);
    for (let i = 0; i < POSE_META.length; i++){
      if (POSE_META[i].off) { DBG.pose[i] = false; continue; }
      DBG.pose[i] = !!(o.pose && o.pose[i]);
    }
  }catch(_){}
})();
if (dbgAny()) applyPeopleAlgo();
// 叠加层跟随视频逐帧刷新：data 是服务端 10 Hz，但重绘按屏幕帧率走，
// 每一帧都显示热区；暂停时也保持最后一帧的热区，避免闪烁。
(function dbgFrameLoop(){
  if (dbgAny() && !video.seeking) drawDbgOverlay();
  requestAnimationFrame(dbgFrameLoop);
})();
// 场地线改为纯手工标定（自动检测已移除）。右侧「球场标定」面板已删：
// 开标定的入口在视频轨道右键菜单（新增 / 编辑 / 删除场地标线），
// 标定期间画面上浮一条 #courtBar（吸附 / 保存），加线改到「画面空白处右键」。
$('courtDoneBtn').onclick = () => {
  courtSave();                       // 点「保存」＝ 把这次草稿写回轨道并落盘
};
$('courtMaxSave').onclick = () => courtSave();
$('courtMaxCancel').onclick = () => courtCancel();
video.addEventListener('loadedmetadata', () => {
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
  D.ph = Math.max(0, Math.min(D.duration || 0, t)) + OFF0();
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

   左右键 = 当前进度前后跳 5s×当前播放速度（不是固定 5 秒：0.1× 一步 0.5 秒、
   0.25× 一步 1.25 秒、2× 一步 10 秒）；跳出当前视频时，剩余步长带到
   当前列表的上/下一个视频；列表到头/到尾则提示并循环整个列表。
   Shift+左右 = 直接切换到当前列表的上/下一个视频。 */
const NAV_STEP = 5;   // 基础步长（秒），实际乘以当前播放速度
/* 方向键步长用的「有效速度」：
   0.1× → 一步 5×0.1 = 0.5 s；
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
  D.curI = listIndexOfTime(list, phNow(), D.curI);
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
    ? Math.min(mainHi(), g.end) : null;
  seekProject(Math.min(tlRange()[1], t));
  const _tt = t;
  if (_tt < D.view0 || _tt > D.view0 + D.span){
    const _r = tlRange();
    D.view0 = Math.max(_r[0], Math.min(_r[1] - D.span, _tt - D.span * 0.3));
  }
  D.viewAuto = true;
  markPlayingRow(); draw(); saveCurState();
}

function stepInList(dir){
  const step = NAV_STEP * navRate();
  const ph = phNow(), lo = mainLo(), hi = mainHi();
  // 播放头不在第一视频的区间里（副机位更长 / 主轨被挪开）：没有「回合列表」可谈，
  // 直接按项目时间前后跳 —— 否则方向键会把播放头拽回主视频。
  if (ph < lo - 1e-3 || ph > hi - 1e-3){
    seekProject(ph + dir * step);
    D.viewAuto = true; markPlayingRow(); draw();
    return;
  }
  const list = D.curList;
  if (!list || !list.length){
    // 还没通过四种方式建立当前列表：按整片简单前后跳
    seekProject(ph + dir * step);
    D.viewAuto = true; markPlayingRow(); draw();
    return;
  }
  const t = phNow();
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
  const i = listIndexOfTime(list, phNow(), D.curI);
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
  // 满窗标定时「±5s」就是字面意思：不要把播放头弹到上/下一个回合
  if (courtEdit){ seekProject(phNow() + dir * NAV_STEP); draw(); return; }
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
    e.preventDefault(); if (e.shiftKey && !courtEdit) switchVideo(-1); else navStep(-1); return;
  }
  if (e.key === 'ArrowRight'){
    e.preventDefault(); if (e.shiftKey && !courtEdit) switchVideo(1); else navStep(1); return;
  }
  if (e.key === 'ArrowUp'){ e.preventDefault(); stepVolume(1); return; }
  if (e.key === 'ArrowDown'){ e.preventDefault(); stepVolume(-1); return; }
  if (e.key === '+' || e.key === '=' || e.code === 'NumpadAdd'){ e.preventDefault(); stepRate(1); return; }
  if (e.key === '-' || e.key === '_' || e.code === 'NumpadSubtract'){ e.preventDefault(); stepRate(-1); return; }
  const evType = MAN_KEY_MAP[e.key];
  if (evType && D.showMan && !courtEdit){ e.preventDefault(); markManAt(phNow(), evType); return; }
  if (e.key === 'Escape'){
    const mOpen = menu.style.display === 'block';
    menu.style.display = 'none'; closeVbPops();
    if (cancelCourtMove()) return;
    // 满窗标定中按 Esc ＝ 取消这次标定（不保存）
    if (!mOpen && courtEdit) courtCancel();
  }
});
// 某些浏览器在 keyup 才触发 checkbox/button 的 click，这里再挡一道
document.addEventListener('keyup', e => { if (D.path && e.code === 'Space') e.preventDefault(); });

/* 播放到回合结束自动暂停（timeupdate + rAF 双重检查，误差更小）；
   批量播放时接着放下一个，播完最后一段才提示 */
function checkPlayTo(){
  if (D.playTo == null) return;
  if (phNow() >= D.playTo - 0.02){               // D.playTo 是项目时间
    D.playTo = null;
    D.playingKey = null;
    projectPause();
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
  if (pOpen != null) practice.push([pOpen, mainHi()]);   // 只有开始没结束：算到主视频片尾（时间轴时间）
  D.mhits = mh; D.audhits = aud; D.nhits = neg;
  D.practice = practice;
  D.manual = rounds.sort((a, b) => a[0] - b[0]);
}

/* 在指定时间标注事件：同位置再按同一个键=撤销，按不同类型的键=改类型 */
function markManAt(t0, type){
  if (!D.path) return toast('先打开视频');
  const _r = tlRange();
  const t = +Math.max(_r[0], Math.min(_r[1], t0)).toFixed(2);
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
    D.hits = (j.hits || []).map(p => [TL(p[0]), p[1]]);
    D.motion = (j.motion || []).map(p => [TL(p[0]), p[1]]);
  }catch(e){}
}
/* 「机标击球（画面）」轨道：scene_hit.py 离线分析视频得到的「挥拍速度」曲线。
   有缓存就自动打开显示；没有也不报错，勾选时再提示怎么生成。 */
async function loadVhit(){
  if (!D.path) return;
  try{
    const j = await (await fetch(apiUrl('/api/vhit'))).json();
    if (!j) return;
    // 信号缓存按「视频本地时间」存 → 进 D 前统一升到时间轴时间
    D.vscore = (j.score || []).map(p => [TL(p[0]), p[1]]);
    D.vevents = (j.events || []).map(e => Array.isArray(e) ? [TL(e[0]), e[1]] : TL(e));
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
/* 「打开视频」按钮已经去掉：打开视频只走「文件 → 新建项目」（选主视频）或「打开项目」。 */
function afterOpenCommon(j){
  applyOpen(j);
  setProject(j.project || null);
}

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
  setTracks(j.state.tracks, j);
  // 换视频：清掉「第二步姿态实验」的缓存。那份数据由 pose_exp.py 离线算好、
  // 只对某一条视频有效（文件里写着 video 字段）；不清就会把上一部片的人形 / 脚点
  // 轨道继续画在新片上，看起来像是新视频的检测结果。
  D.pexp = null; D.pexpWrist = null; D.vtracks = {}; D.vfix = {};
  D.pexpFailed = false; D.pexpWhy = '';
  // 换视频：停掉上一部片的 0.25× 慢放音轨，慢放缓存按视频区分
  slowAudUrl = ''; D.slowAudioReady = false; D.slowAudioBuilding = false;
  stopSlowAudio();
  try { slowAud.removeAttribute('src'); slowAud.load(); } catch(e){}
  smoothDisable();
  D.resumeTime = j.state.time || 0;
  // 位置还没落到视频上之前，不许把 time=0 写回服务端/项目文件 ——
  // 否则刷新一次页面就把项目里记的播放头擦成 0:00
  D.posReady = !(D.resumeTime > 0.05);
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
  // 恢复「当前列表 / 当前视频」的记忆；从未播放过时缺省情况 1（整个视频）
  restoreCurState(j.state.time || 0);
  // 项目里记的界面现场（开关 / 速度 / 音量 / 当前列表 / 当前条目）盖在上面 —— 项目优先
  if (j.state && j.state.ui) applyUI(j.state.ui, j.state.time || 0);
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
    video.src = src;
    D.spanFull = !(j.state.viewSpan > 0);
    D.span = (j.state.viewSpan > 0 ? j.state.viewSpan : (tlRange()[1] - tlRange()[0]));
    D.view0 = j.state.viewStart || 0;
    clampView();
    video.addEventListener('loadedmetadata', () => {
      video.playbackRate = D.rate;
      // state.time 是时间轴时间；驱动主视频要换回本地时间
      const t0 = Math.max(0, Math.min(j.video.duration - 0.1, (j.state.time || 0) - OFF0()));
      D.autoSeekTo = t0;                    // 恢复上次的播放位置：不是用户改位置
      setVideoTime(t0);
      D.posReady = true;                    // 播放头已经落到视频上，可以写回去了
      fitCanvas();
      applyLayout();
      tickTracks(true);
    }, {once: true});
    video.addEventListener('loadeddata', () => {
      if (D.rate === 0.5) smoothEnable();
      draw();                    // 主画面已就绪，这时才让缩略图开始排队抽帧
      syncTracks(true);
      applyLayout();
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
        const t0 = Math.max(0, Math.min(D.duration - 0.1, (D.resumeTime || 0) - OFF0()));
        D.autoSeekTo = t0;                    // 恢复上次播放位置：不是用户改位置
        setVideoTime(t0);
        D.posReady = true;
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
          if (s.hits.length) D.hits.push(...s.hits.map(p => [TL(p[0]), p[1]]));
          if (s.motion.length) D.motion.push(...s.motion.map(p => [TL(p[0]), p[1]]));
          // 「击球画」：曲线增量追加，峰点由服务端给全量（可能被后续数据补确认）
          if (s.vhit_score && s.vhit_score.length) D.vscore.push(...s.vhit_score.map(p => [TL(p[0]), p[1]]));
          if (Array.isArray(s.vhit_events)) D.vevents = s.vhit_events.map(e => Array.isArray(e) ? [TL(e[0]), e[1]] : TL(e));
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
    D.gdiff = []; D.gonsets = []; D.gdeads = [];
    _g10 = null;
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
    Math.round(cov * 100) + '% · 已处理 ' + fmt(TL(D.det.processed)) +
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
    else if (!D.path && PROJ.open) msg = '这个项目还没有视频。<br>点「文件 → 添加视频…」放一条进来。';
    else if (!D.path) msg = '还没有打开项目。<br>从「文件 → 新建项目」开始。';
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
  const p = phNow();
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
  const a = Math.max(mainLo(), from != null ? from : g.start);
  const aIn = Math.max(g.start, Math.min(g.end, a));
  const b = Math.min(mainHi(), g.end);
  D.playTo = b;                                  // 时间轴时间
  D.playingKey = rallyKey(g);
  seeking = false; seekTarget = null; clearTimeout(seekTimer);
  seekProject(aIn);
  projectPlay();
  const _tt = g.start;
  if (D.view0 + D.span < _tt || D.view0 > g.end){
    const _r = tlRange();
    D.view0 = Math.max(_r[0], Math.min(_r[1] - D.span, _tt - D.span * 0.3));
  }
  D.listActiveKey = null;          // 主动播放：无论高亮条目是否变化都滚回视口
  markPlayingRow(); draw(); saveCurState();
}
function playBatch(list){
  if (!D.path) return toast('先打开视频');
  if (!list.length) return toast('没有可播放的条目');
  // 方式 3：列表下方「播放」→ 当前列表 = 传入的整份列表（全部或勾选）
  // 尽量维持原当前视频与进度：从维持后的条目/进度继续播，而不是从第一条开头
  const p = phNow();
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
    D.curList = [{start: mainLo(), end: mainHi(), duration: D.duration || 0, _whole: true}];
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
  const t = phNow();                                    // 标注时间基 = 时间轴时间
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
  const ct = +Math.max(tlRange()[0], Math.min(tlRange()[1], t)).toFixed(2);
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
/* 视频轨道菜单：新增 / 编辑 / 删除场地标线（每轨可多段，含主轨） */
/* 旗子命中：旗面 16 px 宽、从 c.t 对应的 x 往右长，所以判定按「旗面中心」算。
   大图标看着大，可点区域必须跟着放大，否则右半边点不到。 */
const FLAG_HIT = 11;
function courtFlagNear(tr, x){
  let best = -1, bd = FLAG_HIT;
  (tr.courts || []).forEach((c, k) => {
    const d = Math.abs(xT((+tr.offset || 0) + c.t) + 8 - x);
    if (d < bd){ bd = d; best = k; }
  });
  return best;
}
/* 「移动球场标定」：改的是这条标定的**生效时间**（旗子在时间轴上左右挪），
   不是把线在画面上平移。相邻两条标定的先后顺序不能换（换了等于换了生效区间），
   所以落点夹在前后邻居之间。 */
function clampCourtMoveT(tr, k, t){
  const cs = tr.courts || [];
  const lo = k > 0 ? cs[k - 1].t + 0.05 : 0;
  const hi = (k + 1 < cs.length) ? cs[k + 1].t - 0.05 : (tr.dur || 0);
  return Math.max(lo, Math.min(hi, Math.max(0, +t || 0)));
}
function startCourtMove(i, k){
  const tr = D.tracks[i];
  if (!tr || !tr.courts[k]) return;
  D.courtMove = {i, k, x: null};
  cv.style.cursor = 'grabbing';
  draw();
  toast('左右移动后点击落点：把 ' + fmt(tr.courts[k].t) + ' 这条标定挪到新的生效时间；Esc / 右键取消', 6000);
}
function cancelCourtMove(){
  if (!D.courtMove) return false;
  D.courtMove = null;
  cv.style.cursor = '';
  draw();
  return true;
}
function openTrackMenu(i, x, localT, clientX, clientY){
  const tr = D.tracks[i];
  if (!tr) return;
  // 传进来的是「时间轴时间」；场地标定的 t 存的是「该轨本地时间」，先换算
  localT = localT - (+tr.offset || 0);
  const near = courtFlagNear(tr, x);
  menu.innerHTML = '';
  const head = document.createElement('div');
  head.className = 'head';
  head.textContent = '轨道 ' + (i + 1) + ' · ' + fmt(localT);
  menu.appendChild(head);
  if (near >= 0){
    const c = tr.courts[near];
    // 主轨有多条标定时说明哪条才是机标用的：机标恒认 courts[0]（最早那条）
    if (i === 0 && tr.courts.length > 1){
      const tip = document.createElement('div');
      tip.className = 'head';
      tip.textContent = near === 0
        ? '★ 这条就是机标用的那条'
        : '机标不认这条（用第 1 条 ' + fmt(tr.courts[0].t) + '）· 只影响裁剪 / 显示';
      menu.appendChild(tip);
    }
    const ed = document.createElement('div');
    ed.textContent = '编辑场地标线 · ' + fmt(c.t);
    ed.onclick = ev => {
      ev.stopPropagation(); menu.style.display = 'none';
      beginCourtEdit(i, near, c.t, false);
    };
    menu.appendChild(ed);
    const mv = document.createElement('div');
    mv.textContent = '↔ 移动球场标定（改生效时间）';
    mv.title = '把这条标定挪到更早/更晚生效：左右移动后点击落点，Esc 取消';
    mv.onclick = ev => {
      ev.stopPropagation(); menu.style.display = 'none';
      startCourtMove(i, near);
    };
    menu.appendChild(mv);
    const del = document.createElement('div');
    del.textContent = '✕ 删除场地标线 · ' + fmt(c.t);
    del.onclick = ev => {
      ev.stopPropagation(); menu.style.display = 'none';
      deleteCourtAt(i, near);
    };
    menu.appendChild(del);
    // 点在已有图标上：只给「编辑 / 删除」，不再提供「新增」
    menu.style.display = 'block';
    const r0 = menu.getBoundingClientRect();
    menu.style.left = Math.min(clientX, window.innerWidth - r0.width - 8) + 'px';
    menu.style.top = Math.min(clientY, window.innerHeight - r0.height - 8) + 'px';
    return;
  }
  const add = document.createElement('div');
  add.textContent = '新增场地标线 · ' + fmt(localT);
  if (i === 0 && (tr.courts || []).length)
    add.textContent += '（只影响裁剪 / 显示，机标仍用第 1 条）';
  add.onclick = ev => {
    ev.stopPropagation(); menu.style.display = 'none';
    addCourtAt(i, localT);
  };
  menu.appendChild(add);
  const sep2 = document.createElement('div'); sep2.className = 'sep';
  menu.appendChild(sep2);
  const del2 = document.createElement('div');
  del2.textContent = (i === 0 && D.tracks.length > 1)
    ? '✕ 删除这条轨道 · 让第二轨接替成为第一视频'
    : '✕ 移除这条轨道（不删文件）';
  del2.onclick = ev => { ev.stopPropagation(); menu.style.display = 'none'; trackRemove(i); };
  menu.appendChild(del2);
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

/* 分享回合：多机位时把参与的画面/声音一起导出。布局按「回合开始时」那一刻定，
   之后不再变化（用户 2026-12-08 定）。返回 null 表示按原来的单轨导出。 */
function clipTracksPayload(t0, t1){
  if (!D.tracks || D.tracks.length < 2) return null;
  const a = t0, b = t1;                 // 回合时间已是时间轴时间
  const parts = D.tracks.map((tr, i) => ({i, tr}))
    .filter(p => p.tr.on && p.tr.dur > 0 &&
      Math.min(b, (+p.tr.offset || 0) + p.tr.dur) > Math.max(a, +p.tr.offset || 0));
  if (parts.length < 2) return null;
  const aspects = parts.map(p => trackAspect(p.tr, a));
  /* ★ 分享出去的片子是给**手机竖屏全屏**看的，画布和浏览器窗口不是一回事：
     浏览器是横屏宽窗口，手机是全屏竖屏。所以导出固定用 1080×1920（9:16）当画布，
     在这个画布上重算排版；算法还是同一个 pickLayout（同排统一缩放、按画面面积最大选排法），
     只是把窗口尺寸换成手机的。
     以前是照抄浏览器那块区域的尺寸再等比缩到 1280×720：手机上放出来是横着的一小条
     （上下两条大黑边、画面只占中间），跟屏幕上看到的排法也对不上（用户 2026-12-08 报）。 */
  const OUT_W = 1080, OUT_H = 1920;        // 手机竖屏全屏；要换目标尺寸改这两个数
  const evenSz = v => Math.max(16, Math.round(v / 2) * 2);   // 宽/高：偶数且不小于 16
  const evenXY = v => Math.max(0, Math.round(v / 2) * 2);    // 坐标：偶数（0 就是 0，别抬到 16）
  const lay = pickLayout(parts.length, OUT_W, OUT_H, aspects, 12);
  const outW = OUT_W, outH = OUT_H;
  return {
    tracks: parts.map(p => {
      const tr = p.tr;
      const box = cropBoxOfFor(tr, a);
      return {
        path: tr.path, offset: +(+tr.offset || 0), muted: !!tr.muted,
        dur: +tr.dur || 0, w: +tr.w || 0, h: +tr.h || 0,
        hasAudio: tr.aud !== false,
        crop: box ? [box.x, box.y, box.w, box.h] : null
      };
    }),
    layout: {outW: outW, outH: outH,
             cells: lay.cells.map(c => [evenXY(c[0]), evenXY(c[1]),
                                        evenSz(c[2]), evenSz(c[3])])}
  };
}

async function shareRally(g){
  if (!D.path) return;
  if (D.sharing) return toast('正在导出，请稍候…');
  D.sharing = true;
  try{
    toast('正在导出 ' + fmt(g.start) + '–' + fmt(g.end) + ' …', 60000);
    const body = {start: g.start, end: g.end, path: D.path};
    const mt = clipTracksPayload(g.start, g.end);
    if (mt){ body.tracks = mt.tracks; body.layout = mt.layout; }
    const r = await fetch('/api/clip/start', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify(body)});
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
        const body = {start: g.start, end: g.end, path: D.path};
        const mt = clipTracksPayload(g.start, g.end);
        if (mt){ body.tracks = mt.tracks; body.layout = mt.layout; }
        const r = await fetch('/api/clip/start', {method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify(body)});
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

/* ================= 多视频轨道（同机多机位） =================
   时间轴时间是「项目时间」，与任何一条视频都不绑定；每条轨道有自己的 offset。
   内部所有标注时间仍然存「第一视频本地时间」，显示/换算时统一 + OFF0。
   tracks[0] 恒为主视频（可删：删掉由第二轨顺位继承，2026-12-08 晚）。
   场地标定每轨都可以有多条；但**机标只认主轨第一条（courts[0]）**，
   其余只对画面裁剪 / 标定层显示生效（按时间取 courtOfTrackAt）。 */
const OFF0 = () => (D.tracks && D.tracks[0] ? (+D.tracks[0].offset || 0) : 0);
/* ★ 2026-12-08：标注时间基统一为「时间轴时间」。
   下面两个函数只在「视频本地时间 ↔ 时间轴时间」的边界上用：
   · 从信号缓存 / 机标作业拿到的行（按视频存）→ TL() 升到时间轴；
   · 要驱动某条视频（currentTime / seek）→ 减掉该轨 offset（或主轨 OFF0）。 */
const TL = t => (+t || 0) + OFF0();
/* 主轨 offset 变了：所有「视频本地时间 → 时间轴」升上来的数据都要按新 offset 重取。
   state / 项目文件里的事件（人标 / 机标 / 回合）存的是时间轴时间，不跟着动。 */
function refreshTLData(){
  if (!D.path) return;
  D.gdiff = []; _g10 = null; D.gonsets = []; D.gdeads = [];
  D.vscore = []; D.vevents = [];
  D.hits = []; D.motion = [];
  D.specImg = null;
  /* 重载期间别让 gateAutoRounds 用新的发球画/死球画重算回合：
     回合是「标注」，拖主轨时应该待在时间轴上不动（D.auto 保持服务端给的值）。 */
  D.tlHold = true;
  Promise.all([loadGround(), loadVhit(), loadSignalTrack(), loadSpec()])
    .catch(() => {}).then(() => { D.tlHold = false; });
}

/* ★ 项目时间播放头（D.ph）：
   副机位常常比第一视频长得多（比如第一视频 10 分钟、副机位 2 小时），
   播放头必须能走到第一视频之外，否则时间轴上后段根本进不去。
   主视频在播时由 timeupdate 驱动；主视频没有内容的区间，播放头独立存在
   （主画面停在最近的边界，各副轨按 D.ph 各自定位）。 */
function phNow(){
  return (D.ph == null) ? ((video.currentTime || 0) + OFF0()) : D.ph;
}
/* 设「第一视频本地时间」：照旧钳在主视频范围内，同时把播放头带上 */
function setVideoTime(t){
  t = Math.max(0, Math.min(D.duration || 0, +t || 0));
  D.ph = t + OFF0();
  if (D.clk.on){ D.clk.t = D.ph; D.clk.wall = performance.now(); }   // 时钟还在跑：跟着跳
  try { video.currentTime = t; } catch(_){}
}
/* 设「时间轴时间」：允许超出第一视频（副轨有内容的区间也能进去） */
function seekProject(tt){
  const r = tlRange();
  tt = Math.max(r[0], Math.min(r[1], +tt || 0));
  D.ph = tt;
  if (D.clk.on){ D.clk.t = tt; D.clk.wall = performance.now(); }   // 时钟跟着新位置继续走
  const lt = tt - OFF0(), dur = D.duration || 0;
  const edge = lt < 0 ? 0 : (lt > dur ? dur : lt);
  if (Math.abs((video.currentTime || 0) - edge) > 0.002){
    try { video.currentTime = edge; } catch(_){}
  }
  D.userSeekHold = true;
  tickTracks(true);
  draw();
}
/* ★★ 项目时钟（主时钟）
   「时间轴独立于所有视频轨道」：时间轴的时间不归任何视频管。
   从这一版起，**播放 / 暂停 / 跳转 / 倍速全部由时钟驱动，包括第一视频**：
   时钟按墙钟推进项目时间 D.ph，主视频与各副轨都按 D.ph 各自定位。
   唯一不动的是「视频内容轨」（缩略图 / 频谱 / 姿态 / 场地标定）：它们按各轨
   自己的本地时间 + offset 定位，跟着视频走。
   ★ 2026-12-08 起「标注时间基」也改成时间轴时间：机标 / 人标 / 回合直接记时间轴，
   拖动第一轨只移动视频画面，标注不动。
   主视频能连贯播放时，它的 currentTime 与时钟只差几十毫秒，声音仍然由它出；
   播放头离开主视频区间时主画面停在最近的边界帧，副轨继续走。 */
function mainLo(){ return OFF0(); }
function mainHi(){ return OFF0() + (D.duration || 0); }
function projectPlaying(){ return !!(D.clk && D.clk.on); }
function clockStop(){
  if (!D.clk.on) return;
  D.clk.on = false;
  if (D.clk.raf){ cancelAnimationFrame(D.clk.raf); D.clk.raf = 0; }
  syncPlayBtn();
}
/* 让主视频跟上时钟：只在主视频有内容的区间里驱动它 */
/* ★ 纠偏策略（2026-12-08 重写，别再改回 0.20 s 硬门限）：
   一次 seek 的代价是「从最近关键帧解到目标帧」——1080p / 8.5 s GOP 实测 200~600 ms，
   比 0.20 s 大得多。于是「时钟跑偏 → seek 主视频 → seek 期间时钟又跑远 →
   刚 seek 完又判跑偏」变成每 0.2 s 一次的 seek 风暴：测到 6 s 里连发 30+ 次 seeking、
   readyState 一直卡 1，画面就是「卡好几秒不出画」。所以分两类：
     · 小偏差（≤ MAIN_DRIFT_SOFT）：让时钟跟着画面走（改 D.clk.t），绝不碰 video；
       主视频在播时它本来就是最准的时钟，副轨跟它，不会累积误差。
     · 大偏差（画面真掉队）：才 seek 主视频，且 600 ms 内不重复纠正。
   正在 seek / 还没解出画面（readyState < 3）时一律不动 —— 打断在飞的 seek 只会更慢。
   另：seek 在飞时时钟照跑，落地瞬间往往已经「落后 0.7 s」→ 会被误判成掉队再 seek 一次
   （连按 3 次右方向键就能看到）。所以刚 seek 完 MAIN_SEEK_GRACE 内一律让时钟服从画面。 */
const MAIN_DRIFT_SOFT = 0.60;
const MAIN_SEEK_GRACE = 1200;
let _mainSeekAt = 0;
function driveMain(force){
  if (!D.duration) return;
  const lo = mainLo(), hi = mainHi();
  if (D.clk.t < lo - 1e-3 || D.clk.t > hi - 1e-3){
    if (!video.paused){
      D.selfPause = true;                       // 程序自己停的（播放头越界），不是用户接管
      try { video.pause(); } catch(_){}
      D.selfPause = false;
    }
    return;
  }
  const want = Math.max(0, Math.min(D.duration, D.clk.t - lo));
  const rate = D.rate || 1;
  if (Math.abs((video.playbackRate || 1) - rate) > 1e-3) video.playbackRate = rate;
  // 交给 video 播；被浏览器拒绝时每 300 ms 再试一次，不要每帧都调
  if (video.paused && (force || performance.now() - (D.clk.playTry || 0) > 300)){
    D.clk.playTry = performance.now();
    video.play().catch(() => {});
  }
  if (video.seeking) return;                    // 有 seek 在飞：等它落定
  if (video.readyState < 3) return;             // 还没解出画面：等它
  const now = performance.now();
  const cur = video.currentTime || 0;
  const diff = cur - want;
  if (!video.paused && (Math.abs(diff) <= MAIN_DRIFT_SOFT || now - _mainSeekAt < MAIN_SEEK_GRACE)){
    // 小偏差 / 刚 seek 完：把时钟挪到画面上（便宜），而不是把画面拽到时钟上（一次几百毫秒）
    if (Math.abs(diff) > 0.05){ D.clk.t = cur + lo; D.clk.wall = now; }
    return;
  }
  if (now - _mainSeekAt > 600){
    _mainSeekAt = now;
    try { video.currentTime = want; } catch(_){}
  }
}
let _clkDrawAt = 0;
function clockTick(){
  D.clk.raf = 0;
  if (!D.clk.on) return;
  const now = performance.now();
  const dt = Math.max(0, (now - D.clk.wall) / 1000);
  D.clk.wall = now;
  const r = tlRange();
  D.clk.t = Math.min(r[1], D.clk.t + dt * (D.rate || 1));
  D.ph = D.clk.t;
  driveMain(false);                             // 主视频也归时钟管
  tickTracks(false);                            // 副轨跟上播放头（顺带按场地换裁剪框）
  syncTimeBar();                                // 进度条显示项目时间
  if (now - _clkDrawAt > 33){ _clkDrawAt = now; ensurePlayheadVisible(); draw(); }
  if (now - D.clk.rep > 1000){                  // 机标调度只要知道「在看哪」，1 s 一次够
    D.clk.rep = now;
    reportPlayhead(Math.max(0, Math.min(D.duration || 0, D.clk.t - mainLo())), true);
  }
  if (D.clk.t >= r[1] - 1e-3){                  // 时间轴到头
    projectPause(); tickTracks(true); draw(); return;
  }
  D.clk.raf = requestAnimationFrame(clockTick);
}
function clockStart(tt){
  if (D.clk.on || D.fpsMode || !D.path) return;
  const r = tlRange();
  D.clk.t = Math.max(r[0], Math.min(r[1] - 1e-3, (tt == null) ? phNow() : tt));
  D.ph = D.clk.t;
  D.clk.on = true; D.clk.wall = performance.now(); D.clk.rep = 0;
  applyLayout();                    // 按起点播放头重排（不再「锁定一套」）
  syncTracks(true);
  driveMain(true);
  syncPlayBtn();
  D.clk.raf = requestAnimationFrame(clockTick);
}
/* 播放 / 暂停的唯一入口：一切都交给时钟 */
function projectPlay(){
  if (D.fpsMode || !D.path) return;
  if (D.clk.on) return;
  clockStart(phNow());
}
function projectPause(){
  clockStop();
  if (!video.paused) video.pause();             // 用户暂停：交还画面控制权（pause 事件里处理）
  const host = $('mtracks');
  if (host) for (const el of host.children){ if (!el.paused) el.pause(); }
  D.ph = phNow();
  syncPlayBtn(); syncTimeBar(); draw();
}

function tlRange(){
  let a = 0, b = (D.duration || 0) + OFF0();
  for (const tr of (D.tracks || [])){
    if (!tr.on || !(tr.dur > 0)) continue;
    a = Math.min(a, +tr.offset || 0);
    b = Math.max(b, (+tr.offset || 0) + tr.dur);
  }
  if (b - a < 1) b = a + 1;
  return [a, b];
}
function clampView(){
  if (D.spanFull === undefined) D.spanFull = true;
  const r = tlRange(), maxSpan = Math.max(1, r[1] - r[0]);
  if (D.spanFull){                    // 没手动缩放过：始终显示全部轨道范围（加轨/拖轨后自动扩）
    D.span = maxSpan; D.view0 = r[0];
    return;
  }
  D.span = Math.max(1, Math.min(maxSpan, D.span || maxSpan));
  D.view0 = Math.max(r[0], Math.min(Math.max(r[0], r[1] - D.span), D.view0 || 0));
}
function trackVisibleAt(tr, tt){
  return !!tr && tr.on && tr.dur > 0 && tt >= (+tr.offset || 0) - 1e-6 &&
         tt < (+tr.offset || 0) + tr.dur - 1e-6;
}
function courtOfTrackAt(tr, localT){
  const cs = (tr && tr.courts) || [];
  if (!cs.length) return null;
  let best = cs[0];
  for (const c of cs){
    if (c.t <= localT + 1e-6) best = c; else break;
  }
  return best.court;
}
/* 临时借用全局 courtData 做几何计算（courtZones / homographyFromCourt 都只认它） */
function withCourt(court, fn){
  const old = courtData;
  courtData = normCourt(court);
  try { return fn(); } finally { courtData = old; }
}
/* 裁剪框的高度上限（米）。用户规格是「场地上方 6 m 长方体 + 10% 外扩」。
   ★ 实测：annot 这个机位按 6 m 算出来的框是 95% 宽 × 100% 高（场地近端底线已经在画面外、
   6 m 的顶点也在画面上方），等价于「不裁」。若要「裁掉天花板、画面放大」，把这个改成 1.55
   （网高）即可，框会变成 95% 宽 × 43% 高。改之前先问用户（这是他用定的规格）。 */
const CROP_TOP_Z = 6.0;
/* 场地上方 CROP_TOP_Z 的长方体（平面 + 高度各外扩 10%）投影后的轴对齐包围盒 */
function cropBoxOf(court, vw, vh){
  if (!court || !(vw > 0) || !(vh > 0)) return null;
  return withCourt(court, () => {
    const z = courtZones();
    if (!z) return null;
    const Hg = homographyFromCourt(z);
    if (!Hg) return null;
    const Hn = homographyFromNetPlane();
    const P = Hn ? cameraFromPlanes(Hg, Hn) : null;
    const ex = 0.05;                       // 每边 5% → 总尺寸 ×1.10
    const xs = [-COURT_W * ex, COURT_W * (1 + ex)];
    const ys = [-COURT_L * ex, COURT_L * (1 + ex)];
    const zs = [0, CROP_TOP_Z * 1.10];
    const netPx = courtData.netPx || vh * 0.18;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const x of xs) for (const y of ys) for (const zz of zs){
      let px, py;
      if (P){
        const p = projectP(P, x, y, zz);
        if (!p || !isFinite(p[0]) || !isFinite(p[1])) continue;
        px = p[0] * vw; py = p[1] * vh;
      } else {
        const g = applyH(Hg, x, y);
        if (!g || !isFinite(g[0]) || !isFinite(g[1])) continue;
        px = g[0] * vw;
        py = g[1] * vh - zz * (netPx / 1.55);
      }
      if (!isFinite(px) || !isFinite(py)) continue;
      x0 = Math.min(x0, px); x1 = Math.max(x1, px);
      y0 = Math.min(y0, py); y1 = Math.max(y1, py);
    }
    if (!isFinite(x0)) return null;
    x0 = Math.max(0, Math.min(vw, x0)); x1 = Math.max(0, Math.min(vw, x1));
    y0 = Math.max(0, Math.min(vh, y0)); y1 = Math.max(0, Math.min(vh, y1));
    const w = x1 - x0, h = y1 - y0;
    if (w < 8 || h < 8) return null;
    return {x: x0 / vw, y: y0 / vh, w: w / vw, h: h / vh};
  });
}
/* 轨道的「显示尺寸」：以视频元素实际解码出来的宽高为准。
   手机竖拍是「1920×1080 编码 + rotation=-90」，播放器显示的是 1080×1920；
   state 里存的 w/h 可能是转正前的尺寸，按它排版会算出过宽的格子
   （画面被 object-fit 缩到中间、两侧留黑，中间就空出一大块），
   放大镜按元素矩形换算坐标也会跟着整体错位。 */
function trackEl(i){
  if (i === 0) return video;
  const host = $('mtracks');
  return (host && i > 0) ? host.children[i - 1] : null;
}
function trackDims(tr, el){
  if (!tr) return [1920, 1080];
  if (tr === D.tracks[0]) return [video.videoWidth || tr.w || 1920,
                                   video.videoHeight || tr.h || 1080];
  if (el === undefined) el = trackEl(D.tracks.indexOf(tr));
  if (el && el.videoWidth > 0) return [el.videoWidth, el.videoHeight];
  return [tr.w || 1280, tr.h || 720];
}
function cropBoxOfFor(tr, tt){
  const local = tt - (+tr.offset || 0);
  const court = courtOfTrackAt(tr, local);
  if (!court) return null;
  const [vw, vh] = trackDims(tr);
  return cropBoxOf(court, vw, vh);
}
function trackAspect(tr, tt){
  const box = cropBoxOfFor(tr, tt);
  const [vw, vh] = trackDims(tr);
  if (box) return (box.w * vw) / (box.h * vh);
  return vw / vh;
}

/* ---------- 轨道的增删 / 规范化 / 落盘 ---------- */
function normTrackIn(t, i, main){
  t = t || {};
  const tr = {
    path: i === 0 ? main.path : String(t.path || ''),
    name: String(t.name || (i === 0 ? main.name : '')),
    offset: +t.offset || 0,
    on: t.on !== false,
    muted: (typeof t.muted === 'boolean') ? t.muted : i > 0,
    dur: +t.dur || 0, w: +t.w || 0, h: +t.h || 0,
    token: t.token || '',
    aud: t.aud !== false,
    courts: []
  };
  const cs = Array.isArray(t.courts) ? t.courts.slice(0, 20) : [];
  tr.courts = cs.map(c => ({t: Math.max(0, +c.t || 0), court: normCourt(c.court)}))
                 .sort((a, b) => a.t - b.t);
  /* ★ 主轨也允许多条标定（2026-12-08 晚用户改口：从副轨继承来的不许丢）。
     机标的单应在服务端 st['court']，恒等于 courts[0]（最早那条）——前端别在这里截断，
     否则 applyOpen 之后一 saveTracksSoon 就把继承来的标定从状态里抹掉了。 */
  return tr;
}
function setTracks(list, j){
  const main = {
    path: D.path, name: D.name,
    dur: (j && j.video ? +j.video.duration : 0) || D.duration || 0,
    w: (j && j.video ? +j.video.width : 0) || 0,
    h: (j && j.video ? +j.video.height : 0) || 0
  };
  const out = [];
  if (Array.isArray(list)){
    for (let i = 0; i < Math.min(6, list.length); i++) out.push(normTrackIn(list[i], i, main));
  }
  if (!out.length) out.push(normTrackIn({}, 0, main));
  const t0 = out[0];
  t0.path = main.path; t0.name = main.name;
  /* ★ on / muted 尊重上次的选择：以前这里强行 t0.on = true、t0.muted = false，
     刷新页面后第一轨又自己打开、静音图标也被抹回「有声」（用户 2026-12-08 报的 bug）。
     主轨的静音对外的真实状态是 D.userMuted / video.muted，这里取它做镜像。 */
  t0.muted = slowAudActive ? !!D.userMuted : !!(video.muted || video.volume === 0);
  if (!(t0.dur > 0)) t0.dur = main.dur;
  if (!(t0.w > 0)) t0.w = main.w;
  if (!(t0.h > 0)) t0.h = main.h;
  D.tracks = out.filter((tr, i) => i === 0 || (tr.path && tr.name));
  D.tdrag = null;
  clockStop();                       // 换项目：旧的播放接管要松开
  D.ph = null;                       // 换项目：播放头由第一视频重新初始化
  D.courtTrack = 0;                  // 标定层默认贴主视频
  D.courtPick = {i: 0, k: D.tracks[0].courts.length ? 0 : -1};
  if (D.tracks[0].courts.length) setCourt(D.tracks[0].courts[0].court);
  syncTrackEls();
  fitCanvas();
  applyLayout();
}
function tracksPayload(){
  return D.tracks.map(tr => ({
    path: tr.path, name: tr.name, offset: +(tr.offset || 0).toFixed(3),
    on: !!tr.on, muted: !!tr.muted, aud: tr.aud !== false,
    dur: +tr.dur || 0, w: +tr.w || 0, h: +tr.h || 0,
    courts: (tr.courts || []).map(c => ({t: +c.t, court: c.court}))
  }));
}
let trSaveT = 0;
function saveTracksSoon(delay){
  clearTimeout(trSaveT);
  trSaveT = setTimeout(() => {
    if (!D.path) return;
    fetch('/api/state', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({path: D.path, tracks: tracksPayload()})}).catch(() => {});
  }, delay == null ? 400 : delay);
}
function syncTrackEls(){
  const host = $('mtracks');
  if (!host) return;
  const want = Math.max(0, D.tracks.length - 1);
  while (host.children.length > want) host.removeChild(host.lastChild);
  while (host.children.length < want){
    const v = document.createElement('video');
    // 其它机位只预取元数据：首屏带宽优先给主视频，等真的开始播再加载
    v.preload = 'metadata'; v.playsInline = true; v.muted = true;
    host.appendChild(v);
  }
  for (let i = 1; i < D.tracks.length; i++){
    const el = host.children[i - 1], tr = D.tracks[i];
    if (!el) continue;
    const url = '/video?token=' + encodeURIComponent(tr.token || '');
    if (el.dataset.path !== tr.path){
      el.dataset.path = tr.path;
      try { el.pause(); } catch(_){}
      el.src = url;
      el.load();
    }
    el.muted = !!tr.muted;
    el.playbackRate = D.rate || 1;
    el.style.display = 'block';
    if (!el._mtMeta){
      el._mtMeta = true;
      // 元数据到了才知道真实显示尺寸（竖拍/rotation 的片子与 state 里的 w/h 不同）：
      // 修正后立刻重排，否则这一轨会按错误的宽高比占一个过宽的格子
      el.addEventListener('loadedmetadata', () => {
        const k = Array.prototype.indexOf.call(host.children, el) + 1;
        const t2 = D.tracks[k];
        if (!t2 || !el.videoWidth) return;
        if (el.videoWidth !== t2.w || el.videoHeight !== t2.h){
          t2.w = el.videoWidth; t2.h = el.videoHeight;
          saveTracksSoon(1200);
          applyLayout(); draw();
        }
      });
    }
  }
}

/* ---------- 画面排版（并列 / 裁剪） ---------- */
/* 排版：同一个排法里所有画面用**同一个缩放**（高度一致、宽度按各自比例），
   再把各格按比例拼起来。
   旧算法是「先把区域等分成 cols×rows 格子，再在格子里 contain」——
   格子宽度是平均分的，16:9 的横屏一定被格宽卡住，剩下的下半截格子全空着，
   旁边比例窄的画面（竖屏手机、长焦机位）也借不到那个空间。
   现在按「宽度之和装满」来分：一组里最宽的那行决定缩放，高度方向才是真正的上限。*/
function pickLayout(n, aw, ah, aspects, gap){
  gap = (gap === undefined) ? 6 : gap;
  const asp = k => (aspects[k] > 0 ? aspects[k] : 16 / 9);
  let best = null;
  for (let cols = 1; cols <= n; cols++){
    const rows = Math.ceil(n / cols);
    let maxRowA = 0, sumA = 0;
    for (let r = 0; r < rows; r++){
      const k0 = r * cols, k1 = Math.min(n, k0 + cols);
      let rowA = 0;
      for (let k = k0; k < k1; k++) rowA += asp(k);
      maxRowA = Math.max(maxRowA, rowA);
      sumA += rowA;
    }
    // 宽：最挤的那一行要装得下；高：rows 行加行间距要装得下
    const s = Math.min((aw - gap * (cols - 1)) / maxRowA,
                       (ah - gap * (rows - 1)) / rows);
    if (!(s > 24) || !isFinite(s)) continue;
    const area = s * s * sumA;                 // 各画面面积之和
    if (!best || area > best.area) best = {cols, rows, s, area};
  }
  if (!best) best = {cols: 1, rows: 1, s: Math.max(24, Math.min(aw, ah)), area: 0};

  // 每行按各自宽度居中，整体按总高居中
  const s = best.s;
  const cells = [];
  const totalH = best.rows * s + gap * (best.rows - 1);
  const y0 = (ah - totalH) / 2;
  for (let r = 0; r < best.rows; r++){
    const k0 = r * best.cols, k1 = Math.min(n, k0 + best.cols);
    let rowW = 0;
    for (let k = k0; k < k1; k++) rowW += s * asp(k);
    rowW += gap * (k1 - k0 - 1);
    let x = (aw - rowW) / 2;
    for (let k = k0; k < k1; k++){
      const w = s * asp(k);
      cells.push([Math.round(x), Math.round(y0 + r * (s + gap)),
                  Math.round(w), Math.round(s)]);
      x += w + gap;
    }
  }
  return {cols: best.cols, rows: best.rows, s, cells};
}
function placeVideo(el, box, crop, vw, vh){
  if (!el) return null;
  const cw = (crop ? crop.w : 1) * vw, ch = (crop ? crop.h : 1) * vh;
  const ox = (crop ? crop.x : 0) * vw, oy = (crop ? crop.y : 0) * vh;
  const s = Math.min(box.w / cw, box.h / ch);
  const sw = vw * s, sh = vh * s;
  const left = box.x + (box.w - cw * s) / 2 - ox * s;
  const top  = box.y + (box.h - ch * s) / 2 - oy * s;
  el.style.position = 'absolute';
  el.style.display = 'block';   // ★ 上一次排版曾把它设为 none（切成单画面），这里必须显式恢复
  el.style.margin = '0'; el.style.maxWidth = 'none'; el.style.maxHeight = 'none';
  el.style.left = left + 'px'; el.style.top = top + 'px';
  el.style.width = sw + 'px'; el.style.height = sh + 'px';
  const it = Math.max(0, box.y - top), il = Math.max(0, box.x - left);
  const ib = Math.max(0, (top + sh) - (box.y + box.h));
  const ir = Math.max(0, (left + sw) - (box.x + box.w));
  const ins = [it, ir, ib, il];
  el.style.clipPath = (it + ir + ib + il > 0.5)
    ? 'inset(' + it + 'px ' + ir + 'px ' + ib + 'px ' + il + 'px)' : '';
  return ins;
}
function applyOverlayClip(){
  const c = D.trackCell[0];
  const s = (c && c.inset && (c.inset[0] + c.inset[1] + c.inset[2] + c.inset[3] > 0.5))
    ? 'inset(' + c.inset.map(v => v + 'px').join(' ') + ')' : '';
  for (const el of [dbgCv, smoothCv]) if (el) el.style.clipPath = s;
  // 标定层（roiCv）现在铺满整个 stage、每个窗口自己按格子裁（见 roiDraw），
  // 不能再给它挂主视频的 clip —— 一挂就只剩一个窗口有线（用户 2026-12-08 报的 bug）。
  if (roiCv) roiCv.style.clipPath = '';
}
function applyLayout(){
  if (!D.path || !D.tracks.length) return;
  const stage = $('stage');
  const vw0 = stage.clientWidth, vh0 = stage.clientHeight;
  if (!vw0 || !vh0) return;
  /* 满窗标定：只显示「正在标定的那条轨道」的原片（不裁剪、不拼格子），
     铺满整个窗口（contain，按原片比例留黑边），标定线就画在它上面。 */
  if (courtMax && courtEdit && courtDraft){
    const i = courtDraft.i;
    const el = trackEl(i);
    if (el){
      const [dw, dh] = trackDims(D.tracks[i], el);
      placeVideo(el, {x: 0, y: 0, w: vw0, h: vh0}, null, dw || 1920, dh || 1080);
      if (i !== 0) video.style.display = 'none';
      const host = $('mtracks');
      for (let k = 1; k < D.tracks.length; k++){
        const e2 = host.children[k - 1];
        if (!e2 || e2 === el) continue;
        e2.style.display = 'none';
        if (!e2.paused) e2.pause();
      }
      D.trackCell = [];                 // 没有格子裁剪：标定层/调试层都不要裁
      dbgCv.style.display = 'none';
      smoothCv.style.display = 'none';
      /* ★ 标定层自己身上不能留 clip-path：它画的坐标系是「整个画面」，一旦残留
         上一套格子的 inset，标线就会被整齐切掉一条（用户报的「画面是原片、
         标线却被裁了」）。满窗时只有一个画面、不需要任何裁剪。 */
      roiCv.style.clipPath = '';
      roiLayout();                      // 标定层贴到画面的真实显示矩形上
      return;
    }
  }
  /* ★ 播放条是 overlay（贴在画面底部），排版区域 = 整个 stage：
     以前这里减掉了播放条高度，画面就止步于播放条上方，看着像「控件排在所有画面下面」。 */
  const aw = Math.max(80, vw0 - 8), ah = Math.max(60, vh0 - 8);
  const tt = phNow();
  /* ★★ 排版只按「播放头此刻真能看到的轨道」算（2026-12-08 用户定规格）。
     以前这里先查 D.layoutLock（播放起点锁死的那一套，播完不再变），两个后果：
       ① 连续播放跨过轨道首/尾时画面不换：第一视频 10:00 结束后仍按两格排，
          它的最后一帧一直占着格子；
       ② 暂停后点进度条 / 点时间轴，画面要等下次播放才换（用户报的
          「点暂停再播放就能正常排版」就是 clockStart 里重新 lock 了一次）。
     现在锁机制整个去掉：播放、暂停、seek、拖轨、勾选全走同一个判据，
     轨道出现/消失的瞬间（每 200 ms 一次重排）立刻跟着换。 */
  let parts = D.tracks.map((tr, i) => ({i, tr})).filter(p => trackVisibleAt(p.tr, tt));
  if (!parts.length){
    /* 播放头正好停在「最后一条轨道的最后一帧」时，严格的半开区间 [offset, offset+dur)
       会把它判成不可见，接着掉进下面的「主视频撑住」分支 —— 收尾那一刻忽然闪出
       第一视频的旧画面。时间轴右端就是这条轨道的结尾，这里补一次闭区间判定。 */
    parts = D.tracks.map((tr, i) => ({i, tr})).filter(p => {
      const o = +p.tr.offset || 0;
      return p.tr.on && p.tr.dur > 0 && tt >= o - 1e-6 && tt <= o + p.tr.dur + 1e-6;
    });
  }
  if (!parts.length){
    /* 一条都不可见，有两种情况，别混为一谈：
       ① 播放头落在所有轨道的时间范围外（拖轨/换项目时的常态）→ 用主视频撑住画面；
       ② 用户把机位全勾掉了 → 就该全空，别把第一轨硬拉回来（否则看起来像
          「第一视频的勾选框关不掉」，用户 2026-12-08 报的 bug）。 */
    if (D.tracks[0] && D.tracks[0].on){
      parts = [{i: 0, tr: D.tracks[0]}];
      D._allOffWarn = false;
    } else if (!D._allOffWarn){
      D._allOffWarn = true;
      toast('所有机位都关掉了：点时间轴左栏的 ✓ 重新打开', 3000);
    }
  } else {
    D._allOffWarn = false;
  }
  const aspects = parts.map(p => trackAspect(p.tr, tt));
  // ★ 正在标定场地时格子必须钉住：拖线会不断改裁剪框 → 宽高比变 → 格子重排，
  //   画面窗口会在拖动过程中忽大忽小（用户报的「拖标线时画面会动」就是这个）。
  const pkey = parts.map(p => p.i).join(',');
  const frozen = courtEdit && D.layoutCells && D.layoutParts && D.layoutArea &&
                 D.layoutArea.aw === aw && D.layoutArea.ah === ah &&
                 D.layoutParts.map(p => p.i).join(',') === pkey;
  if (frozen){
    // 编辑标定期间：窗口位置、大小、裁剪框全部钉住，只有标定线跟着鼠标动。
    // 这里一旦重算，拖线会不停改裁剪框 → 画面跟着缩放/移位（用户报的「窗口会动」）。
    // 新裁剪框等点「完成」（courtEdit 关掉）后再生效。
    D.layoutParts = parts;
    applyOverlayClip();
    return;
  }
  const lay = pickLayout(parts.length, aw, ah, aspects);
  D.trackCell = [];
  D.layoutParts = parts;
  const vwOrig = video.videoWidth || D.tracks[0].w || 1920;
  const vhOrig = video.videoHeight || D.tracks[0].h || 1080;
  parts.forEach((p, k) => {
    const c = lay.cells[k];
    // 格子已经是精确比例、彼此留了 gap，这里不再内缩（内缩会让画面再缩小一圈）
    const box = {x: c[0], y: c[1], w: c[2], h: c[3]};
    const el = p.i === 0 ? video : $('mtracks').children[p.i - 1];
    const crop = cropBoxOfFor(p.tr, tt);
    const dd = trackDims(p.tr, el);
    const dw = p.i === 0 ? vwOrig : dd[0];
    const dh = p.i === 0 ? vhOrig : dd[1];
    const ins = placeVideo(el, box, crop, dw, dh);
    D.trackCell[p.i] = {box, crop, el, inset: ins || [0, 0, 0, 0]};
  });
  /* ★ 主视频也必须跟着可见性走：以前这个循环从 i=1 开始，第一轨反选后
     主视频仍保留上一次 placeVideo 写的位置/尺寸（position:absolute + display:block），
     它就在原处继续播，副轨的窗口盖不住、从格子缝里露出来（用户 2026-12-08 报的 bug）。
     注意只藏画面、**不能 pause**：主视频是播放时钟（phNow）的来源，暂停会把
     整个项目的播放状态搞乱（声音的处理见下面几行）。 */
  const mainOn = parts.some(p => p.i === 0);
  if (!mainOn) video.style.display = 'none';
  /* 主轨被用户勾掉时声音也跟着关（副轨是直接 pause）。它不能 pause——播放时钟
     就靠它，所以临时静音；重新打开时按 D.userMuted 恢复，不污染用户的音量偏好。 */
  if (!mainOn && D.tracks[0] && D.tracks[0].on === false){
    if (!D.mainMuteHold){ D.mainMuteHold = true; video.muted = true; }
  } else if (D.mainMuteHold){
    D.mainMuteHold = false;
    video.muted = slowAudActive ? true : !!D.userMuted;
  }
  for (let i = 1; i < D.tracks.length; i++){
    const el = $('mtracks').children[i - 1];
    if (!el) continue;
    const on = parts.some(p => p.i === i);
    if (!on){
      el.style.display = 'none';
      if (!el.paused) el.pause();
    }
  }
  applyOverlayClip();
  D.layoutCols = lay.cols;
  D.layoutCells = lay.cells;
  D.layoutArea = {aw, ah};
  // 画面排版变了：标定层要跟着重贴（每个窗口的画面矩形都变了）
  if (courtEdit || roiVisible()) roiLayout();
}

/* ---------- 多轨同步播放 ---------- */
function syncTracks(force){
  if (!D.tracks || D.tracks.length < 2) return;
  const host = $('mtracks');
  if (!host) return;
  const tt = phNow();
  for (let i = 1; i < D.tracks.length; i++){
    const el = host.children[i - 1], tr = D.tracks[i];
    if (!el) continue;
    const local = tt - (+tr.offset || 0);
    const inRange = trackVisibleAt(tr, tt);
    if (!inRange || !tr.dur){
      if (!el.paused) el.pause();
      continue;
    }
    // 副轨同理：正在 seek 时别再改 currentTime（打断在飞的 seek 会一直解不出画面）
    if (force || (!el.seeking && Math.abs((el.currentTime || 0) - local) > 0.25)){
      try { el.currentTime = local; } catch(_){}
    }
    if (el.playbackRate !== (D.rate || 1)) el.playbackRate = D.rate || 1;
    const playing = projectPlaying();          // 项目时钟在跑也算「在播」
    if (playing && el.paused) el.play().catch(() => {});
    if (!playing && !el.paused) el.pause();
  }
}
let _lastLayoutAt = 0;
function tickTracks(force){
  syncTracks(force);
  const now = performance.now();
  if (force || now - _lastLayoutAt > 200){
    _lastLayoutAt = now;
    applyLayout();
  }
}

/* ---------- 时间轴缩略图 ----------
   抽帧是 ffmpeg 随机 seek，磁盘（尤其网络盘）上很慢；如果一口气发十几个请求，
   会把浏览器的连接全占满，主画面反而迟迟不出来。所以这里：主画面没就绪不请求、
   最多 2 个在飞、其余排队。 */
const THUMBS = new Map();
const TH_QUEUE = [];
let TH_FLY = 0;
let thumbDrawT = null;
function thumbLoaded(){
  if (thumbDrawT) return;
  thumbDrawT = setTimeout(() => { thumbDrawT = null; draw(); }, 140);
}
function pumpThumbQueue(){
  while (TH_FLY < 2 && TH_QUEUE.length){
    const q = TH_QUEUE.shift();
    TH_FLY++;
    const img = new Image();
    THUMBS.set(q.key, img);
    img.onload = () => { TH_FLY--; thumbLoaded(); pumpThumbQueue(); };
    img.onerror = () => { TH_FLY--; THUMBS.delete(q.key); pumpThumbQueue(); };
    img.src = '/api/thumb?path=' + encodeURIComponent(q.path) +
              '&t=' + q.t.toFixed(2) + '&w=' + q.w +
              (q.crop ? '&crop=' + q.crop : '');
  }
}
function thumbCropKey(crop){
  return crop ? [crop.x, crop.y, crop.w, crop.h].map(v => v.toFixed(3)).join(',') : '';
}
function getThumb(path, t, w, crop){
  const ck = thumbCropKey(crop);
  const key = path + '|' + t.toFixed(2) + '|' + w + '|' + ck;
  if (THUMBS.has(key)) return THUMBS.get(key);
  if (!(video.readyState >= 2)) return null;    // 先把主画面让出来
  THUMBS.set(key, null);                        // 占位：不要重复入队
  TH_QUEUE.push({key, path, t: +t, w, crop: ck});
  pumpThumbQueue();
  return null;
}
/* 缩略图取样步长（秒）。台阶比旧版细：带宽不再按「格子 ≥150 px」定，而是按画面比例定，
   台阶太粗会出现半格空白。只取这些值是为了缩放时能复用已经抽好的帧（缓存键含时刻）。 */
const THUMB_STEPS = [0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30,
                     40, 50, 60, 90, 120, 180, 240, 300];
function drawThumbs(tr, ln, xa, xb){
  const pxPerSec = (W - PADL - PADR) / D.span;
  const off = +tr.offset || 0;
  const th = ln.h - 6;
  /* ★ 缩略图要「整帧」——2026-12-08 用户报：以前是一条横带。
     旧做法：格子固定 ≥150 px 宽、图 cover 进格子；格子宽高比 4~5:1，只能露出中间一条。
     现在：先按当前视图中间时刻的画面比例（场地裁剪后的）估一张缩略图的宽度，挑第一个
     「放得下整幅 + 4 px 缝」的取样步长；绘制时按每张图自己的比例铺满高度
     （各轨裁剪框不同，一轨多段标定也会变），只有格子实在放不下时才裁左右，永不裁上下。 */
  const midLocal = Math.max(0, Math.min(tr.dur, D.view0 + D.span / 2 - off));
  const aspMid = Math.max(0.12, Math.min(8, trackAspect(tr, midLocal + off)));
  const twRef = Math.max(10, th * aspMid);
  const step = THUMB_STEPS.find(s => s * pxPerSec >= twRef + 4) ||
               THUMB_STEPS[THUMB_STEPS.length - 1];
  const cellW = step * pxPerSec;
  const t0 = Math.floor((D.view0 - off) / step) * step;
  const tEnd = Math.min(tr.dur, D.view0 + D.span - off);
  for (let lt = t0; lt < tEnd; lt += step){
    if (lt + step <= 0) continue;
    if (lt < 0) continue;
    const x = xT(lt + off);
    if (x + Math.min(cellW, twRef) < xa || x > xb) continue;
    // 取格子中点那一帧；最后一格可能超出片尾，往里收一点，别去请求不存在的时刻
    const st2 = Math.min(lt + step * 0.5, Math.max(0, tr.dur - 0.05));
    // 有场地标定的轨道：缩略图也用裁剪后的画面，与播放窗口里看到的一致
    const crop = cropBoxOfFor(tr, st2 + off);
    const img = getThumb(tr.path, st2, 128, crop);
    if (!img || !img.complete || !img.naturalWidth) continue;
    const iw = img.naturalWidth, ih = img.naturalHeight;
    // 整帧按高度铺满：宽 = 高 × 画面比例；格子略窄时只裁左右
    const wNat = th * iw / ih;
    const wDraw = Math.min(wNat, Math.max(8, cellW - 2));
    const ix = x + Math.max(0, (cellW - wDraw) / 2);   // 居中：图中心对格子中点（取帧时刻）
    const cx = Math.max(xa, ix), cw2 = Math.min(ix + wDraw, xb) - cx;
    if (cw2 <= 0) continue;
    const sw = Math.max(1, Math.min(iw, iw * (wDraw / wNat)));   // 这一格用到的源宽
    const k = sw / wDraw;                                        // 每绘制 1 px 吃多少源像素
    const sx = Math.max(0, Math.min(iw - sw, (iw - sw) / 2 + (cx - ix) * k));
    const srcW = Math.min(cw2 * k, iw - sx);
    ctx.drawImage(img, sx, 0, srcW, ih, cx, ln.y + 2, cw2, th);
  }
}

/* ---------- 时间轴上的视频节：绘制 ---------- */
/* 「视频」标题行右侧的小按钮（加轨 / 偏移调整开关）：画在画布上（原来是标题栏里的 HTML
   按钮，2026-12-08 挪进视频节）。命中矩形每次重绘写进 D.vbtn，见 vbtnAt。
   §2026-12-08 晚：「对齐」从这里挪到每条轨道自己的左栏（按哪条就对齐哪条）。
   §2026-12-08 夜：「+」右边加「偏移调整」勾选框——不勾时轨道拖不动（防误拖）。 */
function tlMiniBtn(hits, x, y, label, tip, dis, kind){
  ctx.font = '10.5px "Segoe UI",sans-serif';
  const w = Math.round(ctx.measureText(label).width + 12), h = 15;
  const hot = !dis && D.vhover === label;      // 鼠标停在这颗按钮上：亮一点（pointermove 里置）
  ctx.fillStyle = dis ? '#1c222a' : (hot ? '#2f3844' : '#252c35');
  ctx.strokeStyle = hot ? '#4d5b6b' : '#3a4552'; ctx.lineWidth = 1;
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x + .5, y + .5, w, h, 4.5);
  else ctx.rect(x + .5, y + .5, w, h);
  ctx.fill(); ctx.stroke();
  ctx.fillStyle = dis ? '#5b6878' : '#e6edf3';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, x + 6, y + h / 2 + .5);
  hits.push({x, y, w, h, label, tip, dis, kind: kind || 'add'});
  return w;
}
/* 标题行上的勾选框（方框 + 文字）：勾上 = 允许拖轨道，不勾 = 只当单击定位。
   y 与「+」按钮同高（h=15），方框在竖直中线偏下 0.5 px，视觉上跟文字对齐。 */
function tlCheckBtn(hits, x, y, label, on, tip){
  ctx.font = '10.5px "Segoe UI",sans-serif';
  const bw = 11, bh = 11, by = y + 2;
  const hot = D.vhover === label;
  ctx.fillStyle = on ? '#1d3a2c' : (hot ? '#2f3844' : '#1c222a');
  ctx.strokeStyle = on ? '#3ee08f' : (hot ? '#4d5b6b' : '#3a4552'); ctx.lineWidth = 1;
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x + .5, by + .5, bw, bh, 2.5);
  else ctx.rect(x + .5, by + .5, bw, bh);
  ctx.fill(); ctx.stroke();
  if (on){                                     // 对勾
    ctx.strokeStyle = '#8ef2c0'; ctx.lineWidth = 1.6; ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(x + 3.0, by + 5.6);
    ctx.lineTo(x + 5.0, by + 8.0);
    ctx.lineTo(x + 9.2, by + 3.2);
    ctx.stroke();
  }
  ctx.fillStyle = on ? '#dff7ea' : (hot ? '#cfd8e3' : '#8b97a6');
  ctx.textBaseline = 'middle';
  const tx = x + bw + 5;
  ctx.fillText(label, tx, y + 7.5);
  const w = bw + 5 + ctx.measureText(label).width;
  hits.push({x: x - 1, y: y - 1, w: w + 2, h: 17, label, tip, dis: false, kind: 'offadj'});
  return w;
}
function vbtnAt(x, y){
  for (const b of (D.vbtn || [])){
    if (x >= b.x - 2 && x <= b.x + b.w + 2 && y >= b.y - 2 && y <= b.y + b.h + 2) return b;
  }
  return null;
}
/* 视频轨道名被「…」截断时，hover 用原生 tooltip 显示全名（见 cv.pointermove 的 cv.title）。
   命中矩形由 drawVideoLanes 每次重绘写进 D.vname。 */
function vnameAt(x, y){
  for (const n of (D.vname || [])){
    if (x >= n.x && x <= n.x + n.w && y >= n.y && y <= n.y + n.h) return n;
  }
  return null;
}
/* ---------- 视频轨道左栏的图标（眼睛 / 喇叭 / 垃圾桶 / 对齐） ---------- */
/* 以前左栏是「勾选框 + - + 喇叭」，勾选框容易被读成「选中这条轨道」，
   而它真正的含义是「这个机位的画面要不要显示」→ 改成睁眼 / 闭眼。
   「对齐」以前是标题行上一颗按钮（一按把全部轨道都对齐），现在挪到每条轨道左侧，
   按哪条就只对齐哪条。 */
const EYE_W = 15, EYE_H = 11, ALN_W = 14, ALN_H = 12, DEL_W = 13, MUTE_W = 18;
function trkHot(i, kind){
  return !!(D.trkHot && D.trkHot.i === i && D.trkHot.kind === kind);
}
/* 左栏控件的位置：画图和命中都用这一份，免得两边各算一套越走越偏。
   2026-12-08 晚：顺序按用户要求改成「眼睛 → 喇叭 → 垃圾桶 → 对齐」。
   2026-12-08 夜：垃圾桶**所有轨道都有**（用户要求第一轨也能删，第二轨顺位继承成新的第一视频）；
   只有「对齐」仍然只给副轨（对齐的参照系就是第一轨）。位置照旧留空，几行竖着看还对得齐。 */
function trkCtrlRects(i){
  let x = TRKX;
  const r = {chk: [x, EYE_W]};
  x += EYE_W + 4;
  r.mute = [x, MUTE_W];
  x += MUTE_W + 4;
  r.del = [x, DEL_W];
  x += DEL_W + 3;
  if (i > 0) r.align = [x, ALN_W];
  x += ALN_W;                      // 无额外间隔：图标框内右侧本来就有 ~2 px 余白
  r.nameX = x + 2;                 // 轨道名从这开始（所有行都对得齐，且和旧版同一 x）
  return r;
}
/* 喇叭（静音开关）：出声 = 蓝色喇叭 + 一道弧，静音 = 灰喇叭 + 斜杠 */
function drawMuteIcon(x, cy, muted, hot){
  const col = muted ? (hot ? '#7b8798' : '#5b6878') : (hot ? '#c3e3ff' : '#9fd0ff');
  const mx = x + 7;
  ctx.save();
  ctx.fillStyle = col;
  ctx.beginPath();
  ctx.moveTo(mx - 5, cy - 2.5); ctx.lineTo(mx - 2, cy - 2.5);
  ctx.lineTo(mx + 1.5, cy - 6); ctx.lineTo(mx + 1.5, cy + 6);
  ctx.lineTo(mx - 2, cy + 2.5); ctx.lineTo(mx - 5, cy + 2.5);
  ctx.closePath(); ctx.fill();
  ctx.lineWidth = 1.2; ctx.lineCap = 'round';
  if (muted){
    ctx.strokeStyle = '#c26a6a';
    ctx.beginPath(); ctx.moveTo(mx + 3, cy - 4); ctx.lineTo(mx + 7, cy + 4); ctx.stroke();
  } else {
    ctx.strokeStyle = col;
    ctx.beginPath(); ctx.arc(mx + 1, cy, 4.5, -0.8, 0.8); ctx.stroke();
  }
  ctx.restore();
}
function drawEyeIcon(x, yTop, on, hot){
  const cy = yTop + EYE_H / 2, cx = x + EYE_W / 2;
  const col = on ? (hot ? '#c3e3ff' : '#8fd0ff') : (hot ? '#98a2b0' : '#5b6878');
  ctx.save();
  ctx.strokeStyle = col; ctx.lineWidth = 1.3; ctx.lineJoin = 'round';
  ctx.beginPath();                       // 杏仁形眼廓（上下两条二次曲线）
  ctx.moveTo(x + .8, cy);
  ctx.quadraticCurveTo(cx, cy - 8.5, x + EYE_W - .8, cy);
  ctx.quadraticCurveTo(cx, cy + 8.5, x + .8, cy);
  ctx.stroke();
  if (on){
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(cx, cy, 2.5, 0, Math.PI * 2); ctx.fill();
  } else {                               // 闭眼：一道斜杠，红一点表示「这条不显示」
    ctx.strokeStyle = '#c26a6a'; ctx.lineWidth = 1.6; ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(x + 1.4, yTop + EYE_H - .8);
    ctx.lineTo(x + EYE_W - 1.4, yTop + .8);
    ctx.stroke();
  }
  ctx.restore();
}
/* 「对齐」：2026-12-08 晚按用户给的参考图重画 —— 上下两条淡横线 + 左侧实心左向三角 + 右侧两条亮横线
   （Word 排版类图标的样子）。之前那版「两侧朝内的箭头夹竖线」会被读成左右移动，已弃用；
   中间还试过「三根竖条的声音波形」（读成频谱）和「磁铁 / 中央对齐轴」（12 px 下糊成拱门和「干」字）。 */
function drawAlignIcon(x, yTop, hot, busy){
  const cy = yTop + ALN_H / 2;
  const hi = busy ? '#4b6a5b' : (hot ? '#b0f2d2' : '#7fd3a8');
  const lo = busy ? 'rgba(75,106,91,.55)' : (hot ? 'rgba(176,242,210,.45)' : 'rgba(127,211,168,.45)');
  const th = 1.5;
  const bar = (x0, yy, x1, col) => { ctx.fillStyle = col; ctx.fillRect(x0, yy - th / 2, x1 - x0, th); };
  ctx.save();
  bar(x + .8, yTop + 1.35, x + 13, lo);              // 上
  bar(x + .8, yTop + ALN_H - 1.35, x + 13, lo);      // 下
  bar(x + 5.9, cy - 2.15, x + 13, hi);               // 中上
  bar(x + 5.9, cy + 2.15, x + 13, hi);               // 中下
  ctx.fillStyle = hi;                                // 左侧实心左向三角
  ctx.beginPath();
  ctx.moveTo(x + 1.1, cy);
  ctx.lineTo(x + 4.7, cy - 2.6);
  ctx.lineTo(x + 4.7, cy + 2.6);
  ctx.closePath(); ctx.fill();
  ctx.restore();
}
/* 「删轨」：原来是「−」，容易被读成缩小/折叠 → 换成垃圾桶。
   （只删轨道不删视频文件，tooltip 里写明；场地标定会跟着一起删） */
function drawDelIcon(x, cy, hot){
  const col = hot ? '#ec9c9c' : '#c26a6a';
  const w = DEL_W;
  ctx.save();
  ctx.strokeStyle = col; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  // 提手
  ctx.lineWidth = 1.15;
  ctx.beginPath();
  ctx.moveTo(x + 4.6, cy - 4.9);
  ctx.lineTo(x + 4.6, cy - 6.1);
  ctx.lineTo(x + w - 4.6, cy - 6.1);
  ctx.lineTo(x + w - 4.6, cy - 4.9);
  ctx.stroke();
  // 盖子
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.moveTo(x + 1.2, cy - 4.2); ctx.lineTo(x + w - 1.2, cy - 4.2);
  ctx.stroke();
  // 桶身（上宽下窄）
  ctx.beginPath();
  ctx.moveTo(x + 2.4, cy - 2.6);
  ctx.lineTo(x + 3.4, cy + 5.6);
  ctx.lineTo(x + w - 3.4, cy + 5.6);
  ctx.lineTo(x + w - 2.4, cy - 2.6);
  ctx.stroke();
  // 桶内两道竖纹
  ctx.lineWidth = 1.0;
  ctx.beginPath();
  ctx.moveTo(x + 5.2, cy - 1.1); ctx.lineTo(x + 5.4, cy + 4.2);
  ctx.moveTo(x + w - 5.2, cy - 1.1); ctx.lineTo(x + w - 5.4, cy + 4.2);
  ctx.stroke();
  ctx.restore();
}
function drawVideoLanes(G){
  D.vbtn = [];
  D.vname = [];
  if (!G.tracks || !G.tracks.length) return;
  ctx.font = '11px "Segoe UI",sans-serif';
  ctx.textBaseline = 'middle';
  const vy = G.vtitle.y + 8;
  ctx.fillStyle = '#8b97a6';
  ctx.fillText('视频', LABX, vy);
  // 「视频」右边紧跟「+」（加轨）和「偏移调整」勾选框；「对齐」在每条轨道自己的左栏里
  let vx = LABX + ctx.measureText('视频').width + 9;
  const vy0 = vy - 7;
  const wPlus = tlMiniBtn(D.vbtn, vx, vy0, '+',
        '加入一条视频轨道：在运行服务的这台电脑上选文件', false, 'add');
  tlCheckBtn(D.vbtn, vx + wPlus + 9, vy0, '偏移调整', !!D.offAdj,
        '勾上后才允许左右拖动视频轨道改偏移（不勾时拖不动，避免误动）');

  for (const ln of G.tracks){
    const tr = D.tracks[ln.i];
    if (!tr) continue;
    const y = ln.y, h = ln.h;
    // 轨道底
    ctx.fillStyle = ln.i === 0 ? '#151b22' : '#131920';
    ctx.fillRect(LABX + 4, y, W - PADL, h);
    // 左侧栏
    ctx.fillStyle = '#0c1015';
    ctx.fillRect(0, y, PADL, h);
    // 左栏图标（比「视频」小标题缩进一格，看着是这一节的内容）
    const cy = y + h / 2;
    const R = trkCtrlRects(ln.i);
    // 顺序：眼睛 → 喇叭 → 垃圾桶 → 对齐（2026-12-08 按用户要求定）
    // 眼睛：睁眼=参与播放，闭眼=隐藏（原来是勾选框）
    drawEyeIcon(R.chk[0], cy - EYE_H / 2, tr.on, trkHot(ln.i, 'chk'));
    drawMuteIcon(R.mute[0], cy, tr.muted, trkHot(ln.i, 'mute'));
    // 垃圾桶：所有轨道都有（删第一轨 = 第二轨接替）；「对齐」只给副轨
    drawDelIcon(R.del[0], cy, trkHot(ln.i, 'del'));
    if (R.align)
      drawAlignIcon(R.align[0], cy - ALN_H / 2, trkHot(ln.i, 'align'), D.alignBusy === ln.i);
    let cx = R.nameX;
    // 名字：栏宽放不下时用「…」截断，命中矩形记进 D.vname，hover 显示全名
    ctx.fillStyle = ln.i === 0 ? '#e6edf3' : '#cfd8e3';
    ctx.font = '11.5px "Segoe UI",sans-serif';
    const nameAvail = PADL - cx - 6;
    if (nameAvail > 16){
      const nameCut = ctx.measureText(tr.name).width > nameAvail;
      ctx.fillText(clipText(tr.name, nameAvail), cx, y + h / 2);
      // 命中范围放宽到整列（名字后面那段空白也算），不要只压在字上
      D.vname.push({x: cx - 2, y, w: Math.max(8, PADL - cx + 2), h, name: tr.name, cut: nameCut});
    }

    // 轨道区（缩略图 + 场地标定图标）
    const xa = PADL, xb = W - PADR;
    if (tr.dur > 0){
      const x0 = xT(+tr.offset || 0), x1 = xT((+tr.offset || 0) + tr.dur);
      const visA = Math.max(xa, x0), visB = Math.min(xb, x1);
      if (visB > visA){
        if (!tr.on){
          ctx.fillStyle = 'rgba(255,255,255,.03)';
          ctx.fillRect(visA, y + 1, visB - visA, h - 2);
        } else {
          ctx.save();
          ctx.beginPath(); ctx.rect(visA, y + 1, visB - visA, h - 2); ctx.clip();
          drawThumbs(tr, ln, visA, visB);
          ctx.restore();
        }
        ctx.strokeStyle = tr.on ? '#2f3a47' : '#242c36';
        ctx.lineWidth = 1;
        ctx.strokeRect(x0 + .5, y + 1.5, Math.max(1, x1 - x0 - 1), h - 3);
      }
    }
    // 场地标定：底部一条绿带表示「这一段用的是这套标定」，旗子标出切换点
    const cs = (tr.courts || []).slice().sort((a, b) => a.t - b.t);
    for (let k = 0; k < cs.length; k++){
      const a0 = xT((+tr.offset || 0) + cs[k].t);
      const b0 = xT((+tr.offset || 0) + (k + 1 < cs.length ? cs[k + 1].t : (tr.dur || 0)));
      const xa2 = Math.max(PADL, a0), xb2 = Math.min(W - PADR, b0);
      if (xb2 > xa2 + 1){
        ctx.fillStyle = 'rgba(62,224,143,.62)';
        ctx.fillRect(xa2, y + h - 4, xb2 - xa2, 4);
      }
    }
    for (const c of cs){
      const x = xT((+tr.offset || 0) + c.t);
      if (x < PADL - 3 || x > W - PADR + 4) continue;
      drawCourtFlag(x, y + h - 3);
    }
    // 「移动球场标定」进行中：旗子跟着鼠标走，虚线标出将要落到的时间
    if (D.courtMove && D.courtMove.i === ln.i && tr.courts[D.courtMove.k]){
      const mv = D.courtMove, cm = tr.courts[mv.k];
      const xm = (mv.x != null) ? Math.max(PADL, Math.min(W - PADR, mv.x))
                                : xT((+tr.offset || 0) + cm.t);
      const lt = clampCourtMoveT(tr, mv.k, tT(xm) - (+tr.offset || 0));
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = 'rgba(62,224,143,.95)'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(xm + .5, y + 1); ctx.lineTo(xm + .5, y + h - 1); ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
      drawCourtFlag(xm, y + h - 3);
      ctx.font = '10.5px "Segoe UI",sans-serif';
      ctx.textBaseline = 'middle';
      const lbl = fmt(lt);
      const tw2 = ctx.measureText(lbl).width;
      const right = xm + FLAG_W + 8 + tw2 < W - PADR;
      const tx = right ? xm + FLAG_W + 8 : xm - 8 - tw2;
      ctx.fillStyle = 'rgba(6,20,14,.85)';
      ctx.fillRect(tx - 3, y + h / 2 - 8, tw2 + 6, 16);
      ctx.fillStyle = '#8ef2c0';
      ctx.fillText(lbl, tx, y + h / 2);
    }
    // 轨道下沿的分隔线（左键拖动改偏移要先勾标题行的「偏移调整」）
    ctx.strokeStyle = 'rgba(255,255,255,.04)';
    ctx.beginPath(); ctx.moveTo(xa, y + h + 1.5); ctx.lineTo(xb, y + h + 1.5); ctx.stroke();
  }
}
function clipText(s, maxW){
  s = String(s || '');
  if (ctx.measureText(s).width <= maxW) return s;
  let a = s, b = 0;
  while (a.length > 1 && ctx.measureText(a + '…').width > maxW){ a = a.slice(0, -1); b++; }
  return a + '…';
}
/* 场地标定图标：16×20 的大旗子（画在缩略图之上，压缩略图上也一眼能看到）。
   yBase 是旗杆底端；旗子向上生长，返回它的命中矩形（右键菜单用）。 */
const FLAG_W = 16, FLAG_H = 20;
function drawCourtFlag(x, yBase){
  const top = yBase - FLAG_H;
  ctx.save();
  // 深色圆角底：缩略图颜色很杂，没有底色旗子会糊进画面
  ctx.fillStyle = 'rgba(5,20,14,.80)';
  ctx.strokeStyle = 'rgba(0,0,0,.75)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x - 2.5, top - 2.5, FLAG_W + 5, FLAG_H + 5, 4);
  else ctx.rect(x - 2.5, top - 2.5, FLAG_W + 5, FLAG_H + 5);
  ctx.fill(); ctx.stroke();
  // 旗杆
  ctx.strokeStyle = '#eafff4'; ctx.lineWidth = 1.8; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(x + 2, top + 2); ctx.lineTo(x + 2, yBase - 2); ctx.stroke();
  // 旗面
  ctx.beginPath();
  ctx.moveTo(x + 3.5, top + 2.5);
  ctx.lineTo(x + FLAG_W, top + 6.5);
  ctx.lineTo(x + 3.5, top + 11.5);
  ctx.closePath();
  ctx.fillStyle = '#3ee08f'; ctx.fill();
  ctx.strokeStyle = '#04241a'; ctx.lineWidth = 1.2; ctx.stroke();
  // 旗面里的球场小记号（横线 = 网），让图标含义不靠颜色猜
  ctx.strokeStyle = 'rgba(4,36,26,.85)'; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(x + 8.5, top + 4.5); ctx.lineTo(x + 8.5, top + 9.5); ctx.stroke();
  ctx.restore();
}

/* ---------- 轨道行命中 ---------- */
function trackHit(x, y){
  const G = geom();
  for (const ln of (G.tracks || [])){
    if (y >= ln.y && y <= ln.y + ln.h) return {ln, i: ln.i};
  }
  return null;
}
function trackCtrlHit(x, y){
  const hit = trackHit(x, y);
  if (!hit) return null;
  const cy = hit.ln.y + hit.ln.h / 2;
  const R = trkCtrlRects(hit.i);
  // 竖向放宽到整行（图标只有 12 px 高，按图标本身点不中）
  for (const kind of ['chk', 'mute', 'del', 'align']){
    const r = R[kind];
    if (!r) continue;
    if (x >= r[0] - 2 && x <= r[0] + r[1] + 2 && y >= cy - 9 && y <= cy + 9)
      return {kind, i: hit.i};
  }
  return null;
}
/* 时间轴左栏的小喇叭。
   主轨（i=0）与播放条的音量按钮共用同一条状态（D.userMuted / video.muted）：
   以前这里不看 i 一律只翻 tr.muted，可 syncTrackEls() 只对 1 号起的副轨应用
   这个字段，主视频根本不读它 → 点第一轨的喇叭什么都不会发生。
   所以主轨走真正的静音开关，副轨才翻各自的 tr.muted。 */
function toggleTrackMute(i){
  const tr = D.tracks && D.tracks[i];
  if (!tr) return;
  if (i === 0){
    const m = !(slowAudActive ? !!D.userMuted : video.muted);
    D.userMuted = m;
    if (!m && video.volume === 0) video.volume = 0.5;   // 从 0 取消静音时给一个可用音量
    // 0.25× 慢放音轨接管声音期间，视频必须一直静音（否则双声，且慢放音轨只由 slowAud 出）
    video.muted = slowAudActive ? true : m;
    if (slowAudActive) slowAud.muted = m;
    tr.muted = m;
    syncVolIcon();
    saveVolState();
  } else {
    tr.muted = !tr.muted;
    syncTrackEls();
  }
}

/* ---------- 视频轨道：加 / 删 / 对齐 ---------- */
async function trackPick(){
  if (!D.path) return toast('先打开视频');
  if (D.tracks.length >= 6) return toast('最多 6 条视频轨道', 3000);
  toast('请在电脑上选择第二个机位视频…', 4000);
  let j;
  try{ j = await (await fetch(apiUrl('/api/track/pick'))).json(); }
  catch(e){ return toast('选择失败：' + e.message, 4000); }
  if (j.cancelled) return;
  if (j.error) return toast(j.error, 5000);
  const tr = {
    path: j.path, name: j.name, offset: 0, on: true, muted: true,
    dur: +j.video.duration || 0, w: +j.video.width || 0, h: +j.video.height || 0,
    token: j.token || '', aud: j.video.has_audio !== false, courts: []
  };
  D.tracks.push(tr);
  syncTrackEls();
  fitCanvas();
  clampView();                    // 时间轴范围要跟着扩（副机位可能比第一视频长很多）
  applyLayout();
  tickTracks(true);
  saveTracksSoon(60);
  toast('已加入 ' + tr.name + '（' + fmt(tr.dur) + '）。拖动它，或点它左边那颗对齐图标放到正确位置', 5000);
}
let _trkDelAt = 0;
async function trackRemove(i){
  /* 左栏图标有 pointerdown 和 pointerup 两条处理路径，同一次点击会进来两次
     （旧版删副轨时就可能一口气删掉两条）→ 400 ms 内的重复调用直接忽略。 */
  if (Date.now() - _trkDelAt < 400) return;
  _trkDelAt = Date.now();
  const tr = D.tracks && D.tracks[i];
  if (!tr) return;
  // 删轨会连带删掉这条轨道上的标定，先问一句（不删文件，但标定重建要花时间）
  const cs = (tr.courts || []).length;
  if (i > 0){
    if (!confirm('删除轨道「' + tr.name + '」？\n\n视频文件不会删，只从项目里移除这条轨道。' +
                 (cs ? '\n这条轨道上的 ' + cs + ' 个场地标定会一起删掉。' : ''))) return;
    D.tracks.splice(i, 1);
    if ((D.courtTrack || 0) >= D.tracks.length) D.courtTrack = 0;
    if (D.courtPick && D.courtPick.i >= D.tracks.length) D.courtPick = {i: 0, k: -1};
    syncTrackEls();
    fitCanvas();
    applyLayout();
    saveTracksSoon(60);
    toast('已移除 ' + tr.name + '（文件没有删）', 3000);
    return;
  }
  /* ★ 2026-12-08 夜（用户要求）：第一轨也能删，第二轨**顺位继承**成为新的第一视频。
     主视频是「项目身份」—— 服务端项目文件里的 main、app_state 的 key、sig/ 下的信号缓存、
     机标作业全按它的路径走，所以整套搬迁必须由服务端做；这里只负责问清楚，
     然后拿回和「打开视频」完全一样的整份 payload，走 afterOpenCommon() 重新装一遍
     （和换项目同一条路，不会出现「一半是新片一半是旧片」的中间状态）。 */
  if (D.tracks.length < 2) return toast('只有一条视频轨道，删掉就没有画面了', 3200);
  const nxt = D.tracks[1];
  const offGap = (+nxt.offset || 0) - (+tr.offset || 0);
  const nCs = (nxt.courts || []).length;
  const cs0 = (nxt.courts || []).slice().sort((a, b) => a.t - b.t)[0] || null;
  if (!confirm('删除第一视频轨道「' + tr.name + '」？\n\n' +
      '第二轨「' + nxt.name + '」会接替成为新的第一视频，两个视频文件都不会删。\n\n' +
      '· 人标（回合 / 击球 / 球落 / 脚步 / 人标事件）存的是「时间轴时间」，原样保留；\n' +
      '· 机标（自动击球 / 自动回合 / 扫描进度）属于这条视频自己，不跟过去 —— 新第一视频要重新机标；\n' +
      '· 两条轨道起点相差 ' + (offGap >= 0 ? '+ ' : '− ') + fmt(Math.abs(offGap)) +
        '，没对齐过的话人标就会整体偏这么多（可先用副轨左边的「对齐」图标对齐）。' +
      (nCs ? '\n· 场地标定：' + nCs + ' 个全部搬过来，一个都不丢' +
        (nCs > 1 ? '。不过机标只认第一个（' + fmt(cs0.t) + '），其余 ' + (nCs - 1) +
          ' 个对机标无效，只影响画面裁剪 / 显示' : '') + '。' : ''))) return;
  toast('正在把「' + nxt.name + '」换成第一视频…', 8000);
  const ph0 = phNow();                   // 播放头是时间轴时间，换主视频不该让它动
  let j, res;
  try{
    res = await fetch('/api/track/remove', {method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({path: D.path, i: 0})});
    j = await res.json();
  }catch(e){ return toast('切换失败：' + e.message, 5000); }
  if (res && res.status === 404)
    return toast('服务端还是旧版本（没有 /api/track/remove）→ 重启标注器之后才能删第一轨', 7000);
  if (!j || !j.path) return toast('切换失败：' + ((j && j.error) || '未知原因'), 5000);
  projectPause();
  D.ph = null; D.playTo = null; D.det = null; D.follow = false; D.userSeekHold = false;
  // 播放头是「时间轴时间」，换主视频不该让它动：把要恢复的位置写进 payload，
  // applyOpen 的 loadedmetadata 会按它 seek（否则会被项目里记的「当前列表」拽回列表开头）
  j.state.time = ph0;
  afterOpenCommon(j);                    // applyOpen（卸旧片 / 重装状态）+ 项目信息
  if (isFinite(ph0)) seekProject(ph0);
  toast('已删除「' + (j.removed || tr.name) + '」，现在的主视频是「' + j.name + '」', 6000);
}
/* 按声音对齐「某一条」轨道：拿它开头 10 s 的声音，在第一视频 ±30 s 范围内找最像的位置。
   2026-12-08 晚：从「一次对齐全部轨道」改成「按哪条对齐哪条」（图标在每条轨道左栏），
   搜索范围也从 ±5 s 放宽到 ±30 s（同一场比赛里两个机位开录时间可能差得比较远）。 */
const ALIGN_WIN = 30;                      // 前后各找多少秒
async function alignOne(i){
  const tr = D.tracks && D.tracks[i];
  if (!tr || i <= 0) return;
  if (D.alignBusy != null) return toast('正在对齐，请稍候…', 3000);
  if (!tr.dur) return toast('这条轨道没有画面内容，无法对齐', 3000);
  if (tr.aud === false) return toast('这条视频没有音轨，无法按声音对齐', 4000);
  const main = D.tracks[0];
  D.alignBusy = i;
  draw();                                  // 图标要置灰，重画一次才看得到
  toast('正在对齐 ' + tr.name + '（前后各 ' + ALIGN_WIN + ' 秒）…', 4000);
  try{
    const t = (+tr.offset || 0) - OFF0();      // 第一视频本地时间
    const j = await (await fetch(apiUrl('/api/align'), {method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({a: main.path, b: tr.path, t: t,
                            win: ALIGN_WIN, dur: Math.min(10, tr.dur)})})).json();
    if (!j.ok) return toast('对齐失败：' + (j.error || '未知原因'), 4500);
    tr.offset = +((tr.offset || 0) + j.lag).toFixed(3);
    saveTracksSoon(60);
    toast('已对齐 ' + tr.name + '：' + (j.lag >= 0 ? '后移 ' : '前移 ') +
          fmt(Math.abs(j.lag)) + '（可信度 ' + j.confidence + '）', 5000);
  }catch(e){
    toast('对齐失败：' + e.message, 4500);
  }finally{
    D.alignBusy = null;
    clampView(); applyLayout(); draw();
  }
}

/* ---------- 场地标定（每轨可多段） ---------- */
function courtPickActive(){
  const p = D.courtPick;
  if (!p || p.i == null || p.k == null || p.k < 0) return null;
  const tr = D.tracks[p.i];
  if (!tr || !tr.courts || !tr.courts[p.k]) return null;
  return {tr, c: tr.courts[p.k], i: p.i, k: p.k};
}
function useCourtPick(i, k){
  const tr = D.tracks[i];
  if (!tr || !tr.courts || !tr.courts[k]) return;
  D.courtPick = {i, k};
  D.courtTrack = i;              // ★ 标定要画在「这条轨道」的画面上，而不是恒为主视频
  setCourt(tr.courts[k].court);
  courtInfoText();
  roiLayout();
  draw();
}
function addCourtAt(i, localT){
  const tr = D.tracks[i];
  if (!tr) return;
  /* 主轨也允许多段标定（2026-12-08 晚用户改口：继承来的不许丢，所以也不能只给副轨开这个口子）。
     但**机标只认 courts[0]（最早那条）**，新加的只对画面裁剪 / 显示生效 —— 先说清楚，
     免得以为加完机标就跟着改了。 */
  if (i === 0 && (tr.courts || []).length >= 1){
    const c0 = tr.courts[0];
    toast('机标只认第一轨「最早」那条标定（现在是 ' + fmt(c0.t) + '），其余标定只影响画面裁剪 / ' +
          '显示。新加的这条如果比 ' + fmt(c0.t) + ' 更晚，机标不会改认；比它更早才会顶上去', 9000);
  }
  // 新增也走满窗编辑器：选好种子标定（默认取同轨时间最近的一条），保存时才写入
  beginCourtEdit(i, -1, Math.max(0, +localT.toFixed(2)), true);
}
function deleteCourtAt(i, k){
  const tr = D.tracks[i];
  if (!tr || !tr.courts[k]) return;
  const t = tr.courts[k].t;
  tr.courts.splice(k, 1);
  D.courtTrack = i;
  D.courtPick = {i, k: tr.courts.length ? 0 : -1};
  if (tr.courts.length) setCourt(tr.courts[0].court);
  setCourtEdit(false);
  saveTracksSoon(30);
  fitCanvas(); draw();
  toast('已删除 ' + fmt(t) + ' 的场地标定', 3000);
}

/* ---------- 时间轴 ---------- */
let W = 0, H = 0, hoverX = null, dragging = false, dragX = 0, dragV0 = 0, dragBtn = 0;   // dragBtn：这次平移是哪个键按下来的（0 左键 / 1 中键）
/* 左侧留出勾选框（11px）+ 轨道名。PADL 要能放下最长的轨道名「地面活动（帧差）」（11px 字体 ≈ 88px）
   → 20（name 起点）+ 88 + 留白 = 112。
   §2026-12-08：视频轨道的勾选框缩进到 TRKX（看着像「视频」小标题下面的内容），
   名字列跟着右移 12 px，PADL 一起补 12 px，别把轨道名挤窄。
   §2026-12-08 晚：视频轨道左栏又加了「对齐」图标（眼睛 15 + 喇叭 18 + 垃圾桶 13 + 对齐 14，
   再加间隔共 73 px），PADL 从 168 补到 192，视频轨道名的可用宽度保持原样。
   §2026-12-08 夜：图标顺序改成「眼睛 → 喇叭 → 垃圾桶 → 对齐」，总宽不变，nameX 由
   trkCtrlRects() 统一给，别再各处另算。 */
const PADL = 192, PADR = 10, LABX = 20, TRKX = LABX + 12, CHK = 11;
/* ★ 2026-12-08 起：**标注时间基 = 时间轴时间**。
   所有事件（人标回合/击球/球落、机标回合/击球/球落、发球画/死球画、击球画）
   在 D 里存的就是时间轴时间，与第一视频无关；主轨拖动只移动视频，不移动标注。
   xOf/tOf 是老名字（以前吃第一视频本地时间），现在与 xT/tT 完全等价，保留只为少改调用点。 */
const xT = tt => PADL + (tt - D.view0) / D.span * (W - PADL - PADR);
const tT = x => D.view0 + (x - PADL) / Math.max(1, W - PADL - PADR) * D.span;
const xOf = t => xT(t);
const tOf = x => tT(x);

/* 轨道几何：人标轨道在最上端、高度加倍（勾选「人标」时显示）；
   「机标」轨道紧跟其后，同样高度加倍：上半部发球画/死球画，下半部击球声。
   §2026-12-06：YLP 实验轨道高度加倍（16→32），声音频谱高度减半（120→60）；
   频谱是最后一条轨道，画布高度按几何收紧（见 fitCanvas），频谱直接贴住窗口底部。
   §2026-12-06：YLP640 原始关键点下线 → px 轨道只剩 POSE_ON 里启用的变体（640+320 / 640+256），
   轨道对象带上 idx 指回 POSE_META 下标，绘图仍按老代码走。 */
function geom(){
  const gap = 4;
  let y = 10;
  const g = {};
  /* 视频节：一行小标题 + 每条轨道一行（40px：缩略图 34 + 间距） */
  const trs = D.tracks || [];
  if (trs.length){
    g.vtitle = {y, h: 16};
    y += 16 + 2;
    g.tracks = [];
    for (let i = 0; i < trs.length; i++){
      g.tracks.push({y, h: 40, i});
      y += 40 + gap;
    }
    y += 4;
  }
  if (D.showMan){ g.man = {y, h: 32}; y += 32 + gap; }
  g.mix = {y, h: 32}; y += 32 + gap;
  g.px = [];
  for (const i of POSE_ON){ g.px.push({y, h: 32, idx: i}); y += 32 + gap; }
  /* 脚点修正对比：4 条轨道（无修正/时域平滑/卡尔曼/分支A）。
     ★ 常驻显示 —— 以前是「勾选才出现」，但勾选框画在轨道上，等于永远点不到（死循环）。 */
  g.fix = [];
  for (let k = 0; k < FIX_MODES.length; k++){ g.fix.push({y, h: 26, k}); y += 26 + gap; }
  g.gdiff = {y, h: 16}; y += 16 + gap;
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
  ctx.fillText(label, LABX, lane.y + lane.h / 2);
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
  ctx.fillText('人标球落', LABX, lane.y + lane.h / 2);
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
  ctx.fillText('机标球落（声音）', LABX, lane.y + lane.h / 2);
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
  ctx.fillText(label, LABX, lane.y + lane.h / 2);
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

/* 轨道名左侧的勾选框（画在画布上；点击轨道名这一栏 = 切换该叠加层，见 cv.pointerdown）。
   chk 传 undefined 表示这条轨道没有开关，只画轨道名。 */
function laneChk(lane, on){
  const x = 5, y = lane.y + lane.h / 2 - CHK / 2;
  ctx.save();
  ctx.lineWidth = 1.2;
  ctx.fillStyle = on ? '#2b6cb0' : 'rgba(255,255,255,.04)';
  ctx.strokeStyle = on ? '#7fb2ea' : '#4a5563';
  ctx.beginPath(); ctx.rect(x + .5, y + .5, CHK, CHK); ctx.fill(); ctx.stroke();
  if (on){                                     // 勾
    ctx.strokeStyle = '#eaf2ff'; ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(x + 2.2, y + 5.6); ctx.lineTo(x + 4.5, y + 8.2); ctx.lineTo(x + 9.0, y + 3.0);
    ctx.stroke();
  }
  ctx.restore();
}

/* 合并轨道：上半部机标竖线，下半部人标三角 */
function laneBg(lane, label, chk){
  if (chk !== undefined) laneChk(lane, chk);
  ctx.fillStyle = '#8b97a6'; ctx.font = '11px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
  ctx.fillText(label, LABX, lane.y + lane.h / 2);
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
    const covered = D.auto.some(g => Math.min(g.end, live.end + OFF0()) - Math.max(g.start, live.start + OFF0()) > 0.15);
    if (!covered && live.end > live.start){
      const xa = Math.max(xOf(live.start + OFF0()), PADL), xb = Math.min(xOf(live.end + OFF0()), W - PADR);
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
    ctx.fillText('未生成', PADL + 6, lane.y + lane.h / 2);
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
    ctx.fillText('无发球', PADL + 6, lane.y + lane.h / 2);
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
    ctx.fillText('无死球', PADL + 6, lane.y + lane.h / 2);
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
    ctx.fillText('阈值 ' + HIT_CAL.thr.toFixed(2), PADL + 6, lane.y + lane.h / 2);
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


function drawPoseExpLane(lane, i){
  const m = POSE_META[i];
  laneBg(lane, m.lane || m.label, DBG.pose[i]);
  if (!D.pexp){
    if (!_pexpLoading && !D.pexpFailed) ensurePoseExp();
    if (D.pexpWhy){
      ctx.fillStyle = '#8a6a2f'; ctx.font = '10.5px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
      ctx.fillText(D.pexpWhy, PADL + 6, lane.y + lane.h / 2);
    }
    return;
  }
  const list = (D.pexp && D.pexp.people) ? (D.pexp.people[m.key] || []) : [];
  if (!list.length){
    ctx.fillStyle = '#5b6573'; ctx.font = '10.5px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
    ctx.fillText('勾选左侧方框加载第二步数据', PADL + 6, lane.y + lane.h / 2);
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
    for (const [t0v, v] of sig){
      const t = t0v + OFF0();              // 腕速信号是视频本地时间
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
    const tEnd = ((D.pexp && D.pexp.t1) ? D.pexp.t1 : 10) + OFF0();
    for (const [t0v, , viol] of ((tr && tr.foot) || [])){
      const t = t0v + OFF0();              // 脚点数据是视频本地时间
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
                 PADL + 6, lane.y + lane.h / 2);
    return;
  }
  const cols = new Map();
  const maxN = 4;
  for (const row of list){
    const t = row[0] + OFF0();             // 人形检测数据是视频本地时间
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
  ctx.fillText('第二步实验', PADL + 6, lane.y + lane.h / 2);
}

/* 脚点修正对比轨道：画每条追踪号的「脚点纵深读数 Y（米）」随时间变化。
   4 条轨道用同一批追踪号、同一纵轴范围，只换口径，方便直接比平滑度。
   每条轨道左侧各有自己的勾选框（DBG.fix[k]），只管「画面上画不画这一套脚点」。 */
function drawFixLane(lane, k){
  const m = FIX_MODES[k];
  laneBg(lane, m.label, DBG.fix[k]);
  if (!D.pexp){
    if (!_pexpLoading && !D.pexpFailed) ensurePoseExp();
    if (D.pexpWhy){
      ctx.fillStyle = '#8a6a2f'; ctx.font = '10.5px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
      ctx.fillText(D.pexpWhy, PADL + 6, lane.y + lane.h / 2);
    }
    return;
  }
  /* 变体：优先第一个勾选的；都没勾就用 640+320 */
  let vi = POSE_ON.find(i => DBG.pose[i]);
  if (vi === undefined) vi = POSE_ON[0];
  const key = POSE_META[vi].key;
  const fx = footFixTracks(key);
  if (!fx){
    ctx.fillStyle = '#5b6573'; ctx.font = '10.5px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
    ctx.fillText('还没有追踪数据（等姿态数据加载完，或先勾选上面的 640+320）', PADL + 6, lane.y + lane.h / 2);
    return;
  }
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  const top = lane.y + 2, bot = lane.y + lane.h - 1;
  const Y0 = -2, Y1 = 16;                      /* 纵深范围（米）：球场 0~13.4，留余量 */
  const yOf = v => bot - (Math.max(Y0, Math.min(Y1, v)) - Y0) / (Y1 - Y0) * (bot - top);
  /* 球网位置参考线（6.7 m） */
  ctx.strokeStyle = 'rgba(255,255,255,.10)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(PADL, yOf(6.7)); ctx.lineTo(W - PADR, yOf(6.7)); ctx.stroke();
  let nLine = 0, nNo = 0;
  for (const id in fx){
    const o = fx[id];
    const arr = o[m.k];
    if (!arr){ nNo++; continue; }
    ctx.strokeStyle = TRACK_COLORS[(Number(id) - 1) % TRACK_COLORS.length];
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    let started = false;
    for (let j = 0; j < o.t.length; j++){
      const t = o.t[j] + OFF0();          // 脚点数据是视频本地时间 → 时间轴
      if (t < t0 || t > t1) continue;
      const a = arr[j];
      if (!a){ started = false; continue; }
      const x = xOf(t), y = yOf(a[1]);
      if (!started){ ctx.moveTo(x, y); started = true; }
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    nLine++;
  }
  ctx.fillStyle = '#8b97a6'; ctx.font = '10px "Segoe UI",sans-serif';
  ctx.textBaseline = 'middle';
  ctx.fillText(m.label + ' · ' + POSE_META[vi].short + ' · 纵深 Y（米）' +
               (m.k === 'brA' && nNo ? ' · ' + nNo + ' 条轨迹无踝点' : ''),
               PADL + 6, lane.y + lane.h / 2);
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
  laneBg(lane, label, DBG.diff);
  list = list || [];
  const t0 = D.view0 - 0.3, t1 = D.view0 + D.span + 0.3;
  if (!list.length){
    ctx.fillStyle = '#5b6573'; ctx.font = '10.5px "Segoe UI",sans-serif'; ctx.textBaseline = 'middle';
    ctx.fillText('开始机标扫描后显示', PADL + 6, lane.y + lane.h / 2);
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
  ctx.fillText('声音频谱', LABX, lane.y + lane.h / 2);
  ctx.fillStyle = 'rgba(255,255,255,.04)';
  ctx.fillRect(PADL, lane.y, Math.max(0, W - PADL - PADR), lane.h);
  if (!D.specImg || !(D.specDur > 0)) return;
  const dur = D.specDur, IW = D.specImg.width, IH = D.specImg.height;
  // 频谱图按主视频本地时间生成；视图是时间轴时间 → 先换回本地再取像素
  const off = OFF0();
  const t0 = Math.max(0, D.view0 - off), t1 = Math.min(dur, D.view0 + D.span - off);
  if (t1 <= t0) return;
  const sx = t0 / dur * IW, sw = Math.max(1, (t1 - t0) / dur * IW);
  const dx = xT(t0 + off), dw = Math.max(1, xT(t1 + off) - xT(t0 + off));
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

  // 刻度：这里迭代的是「时间轴时间」，与任何一条视频无关（主轨可以有自己的偏移）
  const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300];
  const step = steps.find(s => s / D.span * (W - PADL - PADR) >= 55) || 600;
  ctx.font = '10.5px "Segoe UI",sans-serif'; ctx.textBaseline = 'top';
  for (let tt = Math.ceil(D.view0 / step) * step; tt <= D.view0 + D.span; tt += step){
    const x = PADL + (tt - D.view0) / D.span * (W - PADL - PADR);
    if (x < PADL) continue;
    ctx.strokeStyle = '#232b35';
    ctx.beginPath(); ctx.moveTo(Math.round(x) + .5, 8); ctx.lineTo(Math.round(x) + .5, G.axis); ctx.stroke();
    ctx.fillStyle = '#7d8896';
    const neg = tt < -0.001;
    const s = Math.round(Math.abs(tt));
    const label = (neg ? '-' : '') + pad(Math.floor(s / 60) % 60) + ':' + pad(s % 60);
    const tw = ctx.measureText(label).width;
    let lx = x + 3;
    if (lx + tw > W - 2) lx = W - tw - 2;
    ctx.fillText(label, lx, G.axis + 3);
  }

  // 视频轨道（缩略图 + 场地标定图标）
  drawVideoLanes(G);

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
      // 作业的扫描段是「视频本地时间」→ 升到时间轴再画
      const a = Math.max(TL(a0), D.view0), b = Math.min(TL(b0), D.view0 + D.span);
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

  for (const lane of G.px){
    const i = lane.idx;
    laneCached('px' + i, lane,
      [i, D.view0, D.span, D.duration, OFF0(), D.pexp, D.pexpWrist, D.vtracks, DBG.pose[i]],
      () => drawPoseExpLane(lane, i));
  }
  for (const lane of (G.fix || [])){
    const k = lane.k;
    laneCached('fix' + k, lane,
      [k, D.view0, D.span, D.duration, OFF0(), D.pexp, D.vtracks, D.vfix, DBG.fix[k], DBG.fix.join(), DBG.pose],
      () => drawFixLane(lane, k));
  }
  laneCached('gdiff', G.gdiff,
    [D.view0, D.span, D.duration, D.gdiff, (D.gdiff || []).length, DBG.diff],
    () => drawGroundLane(G.gdiff, '地面活动（帧差）', D.gdiff, '#3b82f6'));
  laneCached('spec', G.spec,
    [D.view0, D.span, D.duration, OFF0(), D.specImg, D.specDur], () => drawSpecLane(G.spec));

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
    const tt = TL(pt);                       // 作业进度是视频本地时间
    if (!(tt >= D.view0 - 0.5 && tt <= D.view0 + D.span + 0.5)) continue;
    const xe = xOf(tt);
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

  // 播放头（实线，跟播放画面联动）：位置来自项目时间，可超出第一视频
  const tp = phNow();
  if (tp >= D.view0 && tp <= D.view0 + D.span){
    const x = xT(tp);
    ctx.strokeStyle = 'rgba(0,0,0,.55)'; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.moveTo(x, 4); ctx.lineTo(x, G.axis); ctx.stroke();
    ctx.strokeStyle = '#eaf2ff'; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(x, 4); ctx.lineTo(x, G.axis); ctx.stroke();
    ctx.fillStyle = '#eaf2ff';
    ctx.beginPath(); ctx.moveTo(x - 4, 2); ctx.lineTo(x + 4, 2); ctx.lineTo(x, 8); ctx.fill();
  }
}

/* 轨道名这一栏（x < PADL）里的勾选框：点它就是切换该叠加层。
   返回命中的 {kind, idx}；没命中返回 null。 */
function laneToggleAt(y){
  const G = geom();
  const inLane = ln => ln && y >= ln.y - 3 && y <= ln.y + ln.h + 3;
  for (const lane of G.px) if (inLane(lane)) return {kind: 'pose', idx: lane.idx};
  /* 4 条修正轨道各有自己的勾选框：点哪条就切哪条 */
  for (const lane of (G.fix || [])) if (inLane(lane)) return {kind: 'fix', idx: lane.k};
  if (inLane(G.gdiff)) return {kind: 'diff', idx: -1};
  return null;
}

cv.addEventListener('pointerdown', e => {
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  if (e.button === 2) return;              // 右键在 contextmenu 里单独处理
  /* 中键＝平移时间轴。这条必须走最前面：中键不参与任何「点击」语义
     （勾选轨道、切叠加层、定位播放头、弹菜单、落球场标定），
     否则按在轨道上会走下面「建 tdrag → 松手算单击 → 定位播放头」那条路。 */
  if (e.button === 1){
    e.preventDefault();
    if (x >= PADL){
      dragging = true; dragBtn = 1; dragX = e.clientX; dragV0 = D.view0;
      cv.style.cursor = 'grabbing';
      cv.setPointerCapture(e.pointerId);
    }
    return;
  }
  // 「移动球场标定」：点哪落哪
  if (D.courtMove){
    e.preventDefault();
    const mv = D.courtMove, tr = D.tracks[mv.i];
    if (tr && tr.courts[mv.k]){
      const lt = clampCourtMoveT(tr, mv.k, tT(x) - (+tr.offset || 0));
      tr.courts[mv.k].t = +lt.toFixed(2);
      D.courtMove = null;
      cv.style.cursor = '';
      saveTracksSoon(60);
      draw();
      toast('球场标定的生效时间改为 ' + fmt(tr.courts[mv.k].t) + '（这条轨道的本地时间）', 3200);
    } else {
      D.courtMove = null;
      draw();
    }
    return;
  }
  // 「视频」标题行上的小按钮（加轨 / 偏移调整；画在画布上，命中见 vbtnAt）
  const vb = vbtnAt(x, y);
  if (vb && e.button === 0){
    e.preventDefault();
    if (vb.kind === 'offadj'){          // 勾选框：只翻状态，不碰轨道
      D.offAdj = !D.offAdj;
      cv.style.cursor = 'pointer';
      draw();
      return;
    }
    if (!vb.dis) trackPick();
    return;
  }
  const th = trackHit(x, y);
  if (th){
    if (x < PADL){                         // 左栏控件：勾选 / 静音 / 删轨（按下即生效，不等 pointerup）
      const c = trackCtrlHit(x, y);
      if (c && e.button === 0){
        const tr = D.tracks[c.i];
        if (tr){
          if (c.kind === 'chk'){ tr.on = !tr.on; }
          else if (c.kind === 'mute'){ toggleTrackMute(c.i); }
          else if (c.kind === 'align'){ alignOne(c.i); e.preventDefault(); return; }
          else if (c.kind === 'del'){ trackRemove(c.i); e.preventDefault(); return; }
          saveTracksSoon(60);
          applyLayout(); fitCanvas(); draw();
        }
        e.preventDefault();
      }
      return;
    }
    // 按在场地旗子上：左键给「编辑 / 删除」菜单，不要当成拖动轨道
    if (courtFlagNear(D.tracks[th.i], x) >= 0 && e.button === 0){
      openTrackMenu(th.i, x, tOf(x), e.clientX, e.clientY);
      e.preventDefault();
      return;
    }
    /* 左键拖轨道改偏移。★ 只有勾了「偏移调整」才真的能拖（防止想点定位时误拖）；
       不勾时照样建 D.tdrag，但打上 lock —— pointerup 里「单击定位」那条路照旧走。 */
    D.tdrag = {i: th.i, x0: e.clientX, off0: +D.tracks[th.i].offset || 0, moved: 0,
               lock: !D.offAdj};
    cv.setPointerCapture(e.pointerId);
    return;
  }
  if (x < PADL){                            // 轨道名这一栏：只在勾选框轨道上生效
    if (e.button === 0){
      const tg = laneToggleAt(y);
      if (tg){ toggleDbg(tg.kind, tg.idx); e.preventDefault(); }
    }
    return;
  }
  dragging = true; dragX = e.clientX; dragV0 = D.view0;
  cv.setPointerCapture(e.pointerId);
});
cv.addEventListener('pointermove', e => {
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  hoverX = x;
  if (D.courtMove){
    D.courtMove.x = x;
    cv.style.cursor = 'grabbing';
    cv.title = '点击落点：把这条标定挪到这里（Esc 取消）';
    draw();
    return;
  }
  if (D.tdrag){
    if (D.tdrag.lock) return;         // 没勾「偏移调整」：轨道不许动
    const tr = D.tracks[D.tdrag.i];
    if (tr){
      const pxPerSec = (W - PADL - PADR) / D.span;
      let off = D.tdrag.off0 + (e.clientX - D.tdrag.x0) / pxPerSec;
      off = Math.round(off * 10) / 10;
      const snap = 2.5 / pxPerSec;                    // 2.5px 内吸附
      for (const cand of [0].concat(D.tracks.filter((_, k) => k !== D.tdrag.i)
                                    .map(t => +t.offset || 0))){
        if (Math.abs(off - cand) < snap) off = Math.round(cand * 10) / 10;
      }
      tr.offset = off;
      D.tdrag.moved = Math.max(D.tdrag.moved, Math.abs(e.clientX - D.tdrag.x0));
      applyLayout();
      draw();
    }
    return;
  }
  const vb2 = vbtnAt(x, y);
  D.vhover = (vb2 && !vb2.dis) ? vb2.label : null;
  const tc = trackCtrlHit(x, y);
  D.trkHot = tc ? {kind: tc.kind, i: tc.i} : null;
  cv.style.cursor = (vb2 && !vb2.dis) ? 'pointer' : tc ? 'pointer'
    : (D.offAdj && trackHit(x, y) && x >= PADL) ? 'ew-resize'
    : (x < PADL && laneToggleAt(y)) ? 'pointer' : '';
  // tooltip 优先级：左栏图标说明 > 小按钮说明 > 被截断的视频轨道名（完整文件名）
  const TIPS = {
    chk: '显示 / 隐藏这条机位的画面（隐藏后不参与播放与导出）',
    align: '按声音把这条轨道对齐到第一轨：用它开头 10 秒，在前后的 ' + ALIGN_WIN + ' 秒内找最像的位置',
    del: '删除这条轨道（视频文件不删）。删第一轨时，第二轨会接替成为新的第一视频',
    mute: '这条轨道的静音开关'
  };
  const nm = vnameAt(x, y);
  const thHover = (x >= PADL) ? trackHit(x, y) : null;
  cv.title = tc ? (TIPS[tc.kind] || '')
           : vb2 ? vb2.tip
           : (nm && nm.cut) ? nm.name
           : thHover ? (D.offAdj ? '左右拖动改这条视频在时间轴上的偏移（松手保存）'
                                 : '勾选「偏移调整」后才能左右拖动轨道；现在左键只是定位播放头')
           : '';
  if (dragging){
    D.viewAuto = false;                       // 用户手动平移：不再自动跟随红线
    cv.style.cursor = 'grabbing';
    cv.title = dragBtn === 1 ? '中键拖动＝平移时间轴（滚轮缩放）' : '';
    D.view0 = dragV0 - (e.clientX - dragX) / (W - PADL - PADR) * D.span;
    clampView();
  }
  draw();
});
cv.addEventListener('pointerup', e => {
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  const moved = Math.abs(e.clientX - dragX);
  if (e.button === 2) return;
  /* 中键松手：平移到此结束，绝不定位播放头（哪怕一像素都没动） */
  if (dragBtn === 1 || e.button === 1){
    dragBtn = 0; dragging = false;
    cv.style.cursor = '';
    cv.title = '';
    try { cv.releasePointerCapture(e.pointerId); } catch(_) {}
    draw();
    return;
  }
  if (D.tdrag){
    const d = D.tdrag;
    D.tdrag = null;
    dragging = false;
    try { cv.releasePointerCapture(e.pointerId); } catch(_) {}
    if (d.moved >= 3){
      // 轨道被挪动：从信号缓存升到时间轴的那批数据要按新 offset 重取；
      // 主轨挪动后时间轴↔本地时间的映射变了，主视频要按播放头重新定位。
      if (d.i === 0){
        refreshTLData();
        if (D.ph != null) seekProject(D.ph);
      }
      tickTracks(true);
      clampView(); applyLayout(); saveTracksSoon(80); draw();
      return;
    }
    // 单击：先看是不是点到了左栏按钮
    const c = trackCtrlHit(x, y);
    if (c){
      const tr = D.tracks[c.i];
      if (c.kind === 'chk'){ tr.on = !tr.on; }
      else if (c.kind === 'mute'){ toggleTrackMute(c.i); }
      else if (c.kind === 'align'){ alignOne(c.i); return; }
      else if (c.kind === 'del'){ trackRemove(c.i); return; }
      saveTracksSoon(60);
      applyLayout(); fitCanvas(); draw();
      return;
    }
    // 点在轨道空白：定位到该时刻
    if (D.path){
      D.playTo = null;
      seekProject(tT(x));
      D.userSeekHold = true;
      tickTracks(true);
      draw();
    }
    return;
  }
  dragging = false;
  try { cv.releasePointerCapture(e.pointerId); } catch(_) {}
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
    seekProject(tT(x));
    D.userSeekHold = true;     // 点时间轴定位：同样先尊重用户落点，进入回合后再恢复跳过
  }
});
/* 时间轴右键：只在「人标」轨道上弹菜单（增/改/删），其它位置什么都不做 */
cv.addEventListener('contextmenu', e => {
  e.preventDefault();
  if (D.courtMove){ cancelCourtMove(); return; }   // 右键＝放弃移动
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  const G = geom();
  const th = trackHit(x, y);
  if (D.path && th && x >= PADL){
    openTrackMenu(th.i, x, tOf(x), e.clientX, e.clientY);
    return;
  }
  if (!D.path || !D.showMan || x < PADL || !G.man ||
      y < G.man.y - 3 || y > G.man.y + G.man.h + 3){
    menu.style.display = 'none';
    return;
  }
  openManMenu(tOf(x), x, e.clientX, e.clientY);
});
cv.addEventListener('pointerleave', () => { hoverX = null; cv.style.cursor = ''; cv.title = ''; D.vhover = null; D.trkHot = null; draw(); });
/* 中键的默认动作（Windows 的自动滚动、Linux 的中键粘贴）一律拦掉，
   否则一按中键就弹出「上下左右四个箭头」的自动滚动圈，挡住拖动 */
cv.addEventListener('mousedown', e => { if (e.button === 1) e.preventDefault(); });
cv.addEventListener('auxclick', e => { if (e.button === 1) e.preventDefault(); });
cv.addEventListener('wheel', e => {
  e.preventDefault();
  if (!D.path) return;
  const r = cv.getBoundingClientRect(), x = e.clientX - r.left;
  const rng = tlRange();
  const anchor = D.view0 + (x - PADL) / Math.max(1, W - PADL - PADR) * D.span;
  D.viewAuto = false;                         // 用户手动缩放：不再自动跟随红线
  D.spanFull = false;
  D.span = Math.max(1, Math.min(Math.max(1, rng[1] - rng[0]),
                                D.span * (e.deltaY > 0 ? 1.35 : 0.74)));
  D.view0 = anchor - (x - PADL) / (W - PADL - PADR) * D.span;
  clampView();
  draw();
}, {passive: false});

/* ---------- 播放时跳过回合间 / 后台检测 ---------- */
function inAnyRally(t, rs){
  return rs.some(g => t >= g.start - 0.05 && t <= g.end + 0.02);
}
function maybeSkipIdle(force){
  if (!D.path || !D.skipIdle) return;
  if (D.fpsMode) return;                         // 逐帧核对时不跳回合间
  if (!force && !projectPlaying()) return;
  if (D.playTo != null) return;                  // 点列表「播完这一回合」时不打扰
  if (Date.now() - D.lastSeekAt < 700) return;   // 刚手动拖过，先顺着用户
  const rs = effectiveRallies();
  if (!rs.length) return;
  // 回合时间与播放头都是时间轴时间，直接比
  const t = phNow();
  if (inAnyRally(t, rs)){ D.userSeekHold = false; return; }
  // 用户刚手动把播放头放到回合间（比如拖到 0 秒）：先按用户的位置走，
  // 等播放进入某个回合后再恢复「跳过回合间」，避免拖到 0 秒立刻被弹到第一个回合。
  if (D.userSeekHold) return;
  const next = rs.find(g => g.start > t + 0.02);
  if (!next) return;                             // 后面没有回合了，正常播完
  if (next.start - t < 0.2) return;
  D.lastSeekAt = Date.now();
  D.autoSeekTo = Math.max(0, next.start - 0.02 - OFF0());   // 跳过回合间是程序行为，不算用户改位置（seeked 比本地时间）
  seekProject(next.start - 0.02);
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
  applyLayout();             // 按当前播放头重排（排版只跟播放头，不再锁死）
  syncTracks(true);
  maybeSkipIdle(true); maybeStartBgDetect();
});
video.addEventListener('pause', () => {
  // 用户按了暂停：立刻交还画面控制权。
  // 机标照跑，但绝不能继续把播放头往扫描进度上拽（那是劫持播放）。
  // D.selfPause = 程序自己发的 pause（前台机标会主动暂停画面）→ 不算用户接管。
  if (D.clk && D.clk.on) return;      // 项目时钟正在接管：video 本来就该是停的
  if (!D.selfPause){
    D.follow = false;
    seekTarget = null;               // 丢掉排队中的自动定位
  }
  reportPlayhead(video.currentTime || 0, false);
  // 主轨停了，其它机位也一起停（不要留着声音）
  if (D.tracks && D.tracks.length > 1){
    const host = $('mtracks');
    if (host) for (const el of host.children){ if (!el.paused) el.pause(); }
  }
});
video.addEventListener('ended', () => {
  // 主视频播完，但时间轴上还有内容（副机位更长）：交给项目时钟接着走
  if (D.clk && D.clk.on) return;
  const r = tlRange(), hi = mainHi();
  if (r[1] <= hi + 0.2) return;
  const probe = Math.min(r[1] - 0.01, hi + 0.05);
  const more = (D.tracks || []).some((tr, i) => i > 0 && trackVisibleAt(tr, probe));
  if (!more) return;
  clockStart(hi + 0.001);
});
video.addEventListener('timeupdate', () => {
  if (video.paused) return;
  if (D.clk && D.clk.on) return;              // 时钟接管时 video 停在边界，别覆盖播放头
  D.ph = (video.currentTime || 0) + OFF0();   // 主视频在播时它就是时钟
  reportPlayhead(video.currentTime || 0, true);
  tickTracks(false);
});
video.addEventListener('seeked', () => {
  if (!video.paused && !(D.clk && D.clk.on)) D.ph = (video.currentTime || 0) + OFF0();
  if (D.tracks && D.tracks.length > 1) tickTracks(true);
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
  const body = {viewStart: D.view0, viewSpan: D.span, path: D.path, ui: collectUI()};
  const t = phNow();                       // 时间轴时间（标注时间基）
  // 播放头还没恢复到位（D.posReady=false）时不要发 time，不然会把项目里的进度擦成 0
  if (D.posReady || t > 0.05) body.time = +t.toFixed(2);
  fetch('/api/state', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify(body)})
    .catch(() => {});
}
setInterval(() => saveSoon(), 3000);
/* 1fps 逐帧每秒 seek 一次，不必每次都把播放位置写回服务端 */
video.addEventListener('seeked', () => { if (!(D.det && D.det.running) && !D.fpsMode) saveSoon(true); });
window.addEventListener('beforeunload', () => {
  if (!D.path) return;
  saveCurState();
  try{
    const b = {viewStart: D.view0, viewSpan: D.span, path: D.path, ui: collectUI()};
    const t = phNow();                       // 时间轴时间
    if (D.posReady || t > 0.05) b.time = +t.toFixed(2);
    navigator.sendBeacon('/api/state', new Blob([JSON.stringify(b)],
      {type: 'application/json'}));
  }catch(e){}
});

function escapeHtml(s){
  return String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}

/* ---------- 时间轴折叠 ---------- */
/* 标题栏左侧的「▾ 时间轴」：折叠 = 只收起轨道画布，标题栏（图例、这个按钮）还留着，
   方便再点开。状态跟「显示球场」「debug 叠加层」一样记在 localStorage，刷新后保持。 */
function applyTlFold(on, persist){
  on = !!on;
  D.tlFold = on;
  $('tlbox').classList.toggle('folded', on);
  const b = $('tlFold');
  b.textContent = (on ? '▸ ' : '▾ ') + '时间轴';
  b.title = on ? '展开时间轴：显示所有轨道'
               : '折叠时间轴：收起所有轨道，只留这条标题栏';
  if (!on) fitCanvas();                    // 展开要重新量一次画布尺寸（折叠时它被 display:none）
  applyLayout();                           // 时间轴变高/变矮，画面区跟着重排
  if (persist){ try{ localStorage.setItem('tl.fold', on ? '1' : '0'); }catch(_){} }
}
$('tlFold').onclick = () => applyTlFold(!D.tlFold, true);
try{ if (localStorage.getItem('tl.fold') === '1') applyTlFold(true, false); }catch(_){}

/* ================= 菜单条（文件 / 人标 / 机标 / debug） ================= */
/* 右栏的人标、机标、debug 三节整块搬进菜单条后，这些控件还是原来那几个 id，
   所以这里只管「展开 / 收起」和「点命令后收起」，不碰各自的业务逻辑。 */
const MB = {cur: ''};
function mbClose(){
  if (!MB.cur) return;
  const el = $('mb' + MB.cur);
  if (el) el.classList.remove('open');
  MB.cur = '';
}
function mbToggle(name){
  const want = MB.cur !== name;
  mbClose();
  if (!want) return;
  const el = $('mb' + name);
  if (el){ el.classList.add('open'); MB.cur = name; }
}
document.querySelectorAll('#menubar .mbt').forEach(btn => {
  btn.addEventListener('click', ev => {
    ev.stopPropagation();
    mbToggle(btn.parentElement.id.replace(/^mb/, ''));
  });
});
/* 点到菜单条外面就收起（捕获阶段：比按钮自己的 click 先跑，但只关外层） */
document.addEventListener('pointerdown', ev => {
  if (!ev.target.closest('#menubar')) mbClose();
}, true);
document.addEventListener('keydown', ev => {
  if (ev.key === 'Escape' && MB.cur){ mbClose(); }
});
/* 点这些命令按钮就收起菜单（菜单挡在画面上，不收起看不见效果） */
['detectBtn', 'clearAutoBtn', 'pauseBtn', 'stopBtn', 'clearManBtn'].forEach(id => {
  const el = $(id);
  if (el) el.addEventListener('click', () => mbClose());
});

/* 菜单条右侧的状态：人标多少、机标进度、当前列表第几条 —— 不展开菜单也看得见 */
function renderBarStatus(){
  const el = $('barStatus');
  if (!el) return;
  if (!D.path){ el.textContent = ''; return; }
  const parts = [];
  parts.push('人标 <b>' + D.manual.length + '</b> 回合 · <b>' + (D.mhits || []).length + '</b> 拍');
  if (D.det && D.det.running){
    parts.push('<span class="run">机标 ' + Math.round((D.covered || 0) * 100) + '%'
      + (D.det.paused ? '（暂停）' : '') + '</span>');
  } else {
    parts.push('机标覆盖 <b>' + Math.round((D.covered || 0) * 100) + '%</b> · '
      + D.auto.length + ' 回合');
  }
  if (D.curKind === 'list' && D.curList && D.curList.length){
    parts.push('当前 ' + (D.curI + 1) + '/' + D.curList.length);
  } else {
    parts.push('当前：整片');
  }
  el.innerHTML = parts.join('　');
}
setInterval(renderBarStatus, 800);

/* ================= 项目（标题栏项目名 + 文件菜单里的五条命令） ================= */
/* 服务端是唯一的真相：项目文件里装着轨道表、界面开关、播放头、人标、机标；
   前端这边只留一份「当前项目」的摘要用来显示标题和菜单状态。
   ★ PROJ 的赋值在这里，但**声明**在文件顶部的 D 旁边：renderList 里要读 PROJ.open
     判断「空项目」，而 renderList 可能在脚本更早的位置被执行，放这儿会撞 TDZ。 */

/* 标题栏显示什么：**存过盘就用项目文件名**（去掉 .tnproj.json 后缀），
   没存过才用文件里记的 name。用户明确要求「就用项目文件名字」（2026-12-08），
   这样标题和文件菜单底下的路径提示永远是同一个名字，不会一个叫 annot 一个叫 20261207。 */
function projTitle(){
  if (!PROJ.open) return '未打开项目';
  const base = String(PROJ.path || '').split(/[\\/]/).pop() || '';
  if (base){
    const stem = base.replace(/\.tnproj\.json$/i, '').replace(/\.json$/i, '');
    if (stem) return stem;
  }
  return PROJ.name || '未命名项目';
}

function setProject(p){
  PROJ = p ? {
    open: !!p.open, name: p.name || '', path: p.path || '', main: p.main || '',
    dirty: !!p.dirty
  } : {open: false, name: '', path: '', main: '', dirty: false};
  // /api/project 与各项目接口都会捎带最近打开列表，顺手刷一次文件菜单
  if (p && p.recent) renderRecent(p.recent);
  const el = $('projName');
  const nm = projTitle();
  el.textContent = nm;
  el.classList.toggle('none', !PROJ.open);
  // 没保存过（还没有文件）在名字后面点一个黄点，保存后消失
  if (PROJ.open && !PROJ.path){
    const dot = document.createElement('span');
    dot.className = 'dot'; dot.textContent = '●';
    el.appendChild(dot);
  }
  document.title = (PROJ.open ? nm + ' · ' : '') + '羽毛球视频回合自动检测';
  let hint;
  if (!PROJ.open) hint = '还没有打开项目';
  else if (!PROJ.path) hint = '还没保存过 —— 按 Ctrl+S 存成 .tnproj.json';
  else hint = PROJ.path;
  $('projFileHint').textContent = hint;
  $('projFileHint').title = PROJ.path || '';
  for (const id of ['projSaveBtn', 'projSaveAsBtn', 'projRenameBtn', 'projCloseBtn']){
    const b = $(id); if (b) b.disabled = !PROJ.open;
  }
  if ($('projAddVideoBtn')) $('projAddVideoBtn').disabled = !PROJ.open;
  // 空项目（有项目文件、还没放视频）：画布中央给一句话 + 一个「添加视频」按钮
  const emMsg = $('emptyMsg'), emBtn = $('emptyAddVideo');
  if (emMsg) emMsg.innerHTML = !PROJ.open ? '从「文件 → 新建项目」开始'
    : (D.path ? '' : '这个项目还没有视频');
  if (emBtn) emBtn.style.display = (PROJ.open && !D.path) ? 'inline-block' : 'none';
  // 时间轴（一堆空轨道）只在真有视频时放出来；空项目看画布中央的提示就够了
  const tb = $('tlbox');
  if (tb){
    const wasHidden = tb.style.display === 'none';
    tb.style.display = D.path ? '' : 'none';
    // 刚把时间轴放出来：画布尺寸和画面区都得重新量（收起时它们按「没有时间轴」算的）
    if (wasHidden && tb.style.display !== 'none'){ fitCanvas(); applyLayout(); }
  }
  try{
    if (PROJ.open && PROJ.path) localStorage.setItem('tl.lastProject', PROJ.path);
    if (PROJ.open && PROJ.path) sessionStorage.setItem('tn_tab_proj', PROJ.path);
  }catch(e){}
  // 左栏列表的空状态提示要跟着项目变（「空项目」和「没项目」说法不一样）
  renderList();
}

async function projPost(url, body){
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {})});
  return await r.json();
}

/* ================= 文件菜单：最近打开 ================= */
/* 记录存在后端（STATE 的 __recent__ 键，随状态文件一起落盘），这里只负责画。
   显示名一律取文件名，和标题栏 projTitle() 同一规则 —— 「重命名项目」改了文件里
   的 name 也不会让菜单和标题栏打架。 */
var RECENT = [];

function recentDir(p){
  const parts = String(p || '').replace(/\\/g, '/').split('/');
  parts.pop();                                  // 去掉文件名
  return parts.length ? (parts[parts.length - 1] || '') : '';
}

function renderRecent(list){
  if (!Array.isArray(RECENT)) RECENT = [];
  if (Array.isArray(list)) RECENT = list;
  const box = $('projRecent');
  if (!box) return;
  box.innerHTML = '';
  const cb = $('projRecentClear');
  if (cb) cb.disabled = !RECENT.length;
  if (!RECENT.length){
    const d = document.createElement('div');
    d.className = 'mhint';
    d.style.padding = '2px 9px';
    d.textContent = '（还没有打开过项目）';
    box.appendChild(d);
    return;
  }
  for (const it of RECENT){
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'rec' + (it.exists === false ? ' miss' : '');
    b.title = (it.path || '') + (it.exists === false ? '\n（文件已经不在了）' : '');
    const nm = document.createElement('span');
    nm.className = 'nm';
    nm.textContent = it.name || '(未命名)';
    const dr = document.createElement('span');
    dr.className = 'dir';
    dr.textContent = recentDir(it.path);
    b.appendChild(nm); b.appendChild(dr);
    b.onclick = () => openRecent(it);
    box.appendChild(b);
  }
}

async function openRecent(it){
  mbClose();
  if (!it || !it.path) return;
  if (it.exists === false){
    if (!confirm('这个项目文件已经不在了：\n' + it.path + '\n\n从「最近打开」里删掉这条记录？')) return;
    let r;
    try{ r = await projPost('/api/project/recent', {del: it.path}); }catch(e){ return; }
    if (r && r.recent) renderRecent(r.recent);
    return;
  }
  toast('正在打开「' + (it.name || '') + '」…', 3000);
  let j;
  try{ j = await projPost('/api/project/open', {path: it.path}); }
  catch(e){ return toast('打开项目失败：' + e.message, 5000); }
  if (j.cancelled){ if (j.error) toast(j.error, 6000); return; }
  const nm2 = (j.project && j.project.name) || it.name || '';
  if (!j.video){
    return reloadWithFlash('已打开空项目「' + nm2 + '」，点「文件 → 添加视频…」放视频进来');
  }
  afterOpenCommon(j);
  toast('已打开项目「' + nm2 + '」', 4000);
}

async function clearRecent(){
  if (!RECENT.length) return;
  if (!confirm('清空「最近打开」列表？\n\n只清这条记录，不会动任何项目文件。')) return;
  let r;
  try{ r = await projPost('/api/project/recent', {clear: 1}); }catch(e){ return; }
  if (r && r.recent) renderRecent(r.recent);
}
if ($('projRecentClear')) $('projRecentClear').onclick = clearRecent;

/* 换项目有两种情况：有视频 → 走 applyOpen 把画面 / 轨道 / 列表全装一遍；
   空项目（还没放视频）→ 画面上还挂着上一个视频的东西，重载页面最干净。
   重载会丢掉 toast，所以先用 sessionStorage 存一句，启动时再弹。 */
function reloadWithFlash(msg){
  try{ sessionStorage.setItem('tn_flash', msg || ''); }catch(e){}
  location.reload();
}

async function projectNew(){
  mbClose();
  toast('请给新项目选一个保存位置…', 4000);
  let j;
  try{ j = await projPost('/api/project/new'); }
  catch(e){ return toast('新建失败：' + e.message, 5000); }
  if (j.cancelled){ if (j.error) toast(j.error, 6000); return; }
  const nm = (j.project && j.project.name) || '新项目';
  if (j.video){                              // 只有脚本传了 video 才走这条
    afterOpenCommon(j);
    toast(j.had_data
      ? '已新建项目「' + nm + '」：这条视频原来的人标 / 机标已沿用'
      : '已新建项目「' + nm + '」', 5000);
    return;
  }
  reloadWithFlash('已新建空项目「' + nm + '」，点「文件 → 添加视频…」放视频进来');
}

async function projectAddVideo(){
  mbClose();
  if (!PROJ.open) return toast('还没有打开项目');
  toast('请在电脑上选择视频…', 4000);
  let j;
  try{ j = await projPost('/api/project/video'); }
  catch(e){ return toast('添加视频失败：' + e.message, 5000); }
  if (j.cancelled){ if (j.error) toast(j.error, 6000); return; }
  afterOpenCommon(j);
  toast(j.had_data ? '已放入视频：这条视频原来的人标 / 机标已沿用' : '已放入视频', 4000);
}

async function projectOpen(){
  mbClose();
  toast('请选择项目文件…', 4000);
  let j;
  try{ j = await projPost('/api/project/open'); }
  catch(e){ return toast('打开项目失败：' + e.message, 5000); }
  if (j.cancelled){ if (j.error) toast(j.error, 6000); return; }
  const nm = (j.project && j.project.name) || '';
  if (!j.video){
    return reloadWithFlash('已打开空项目「' + nm + '」，点「文件 → 添加视频…」放视频进来');
  }
  afterOpenCommon(j);
  toast('已打开项目「' + nm + '」', 4000);
}

async function projectSave(as){
  mbClose();
  if (!PROJ.open) return toast('还没有打开项目');
  let j;
  try{ j = await projPost('/api/project/save', as ? {as: 1} : {}); }
  catch(e){ return toast('保存失败：' + e.message, 5000); }
  if (!j.ok){
    if (!j.cancelled && j.error) toast(j.error, 6000);
    return;
  }
  setProject({open: true, name: j.name, path: j.path, main: PROJ.main, recent: j.recent});
  toast('已保存项目：' + j.path, 4000);
}

async function projectRename(){
  mbClose();
  if (!PROJ.open) return;
  const v = prompt('项目名', PROJ.name || '');
  if (v == null) return;
  const name = v.trim();
  if (!name) return;
  try{ await projPost('/api/project/rename', {name}); }catch(e){}
  setProject({open: true, name, path: PROJ.path, main: PROJ.main});
  toast('项目名改为「' + name + '」', 2500);
}

async function projectClose(){
  mbClose();
  if (!PROJ.open) return;
  if (!confirm('关闭项目？\n\n所有内容都是随标随存的：有文件名的项目已经写回原文件。')) return;
  try{ await projPost('/api/project/close'); }catch(e){}
  // 关掉的项目不能再被「上次用的项目」自动打开，否则一刷新又回来了
  try{
    localStorage.removeItem('tl.lastProject');
    sessionStorage.removeItem('tn_tab_proj');
  }catch(e){}
  // 关完直接重载：画面上还挂着几百处跟这个项目绑定的状态，重载最干净
  location.reload();
}

$('projNewBtn').onclick = projectNew;
$('projOpenBtn').onclick = projectOpen;
$('projAddVideoBtn').onclick = projectAddVideo;
if ($('emptyAddVideo')) $('emptyAddVideo').onclick = projectAddVideo;
$('projSaveBtn').onclick = () => projectSave(false);
$('projSaveAsBtn').onclick = () => projectSave(true);
$('projRenameBtn').onclick = projectRename;
$('projCloseBtn').onclick = projectClose;

/* Ctrl+N / Ctrl+O / Ctrl+S / Ctrl+Shift+S */
document.addEventListener('keydown', ev => {
  if (!(ev.ctrlKey || ev.metaKey) || ev.altKey) return;
  const t = ev.target;
  if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
  const k = (ev.key || '').toLowerCase();
  if (k === 's'){ ev.preventDefault(); projectSave(!!ev.shiftKey); }
  else if (k === 'o'){ ev.preventDefault(); projectOpen(); }
  else if (k === 'n'){ ev.preventDefault(); projectNew(); }
});

/* ================= 界面现场：收集 / 还原 ================= */
/* 项目文件里的 ui 段就是这一坨：所有 checkbox / 下拉框 / 速度 / 音量
   / 当前列表 / 当前条目。以后加控件就往这里补一行，别散在别处。 */
function collectUI(){
  return {
    v: 1,
    rate: D.rate,
    fpsMode: !!D.fpsMode,
    volume: +(+video.volume || 0).toFixed(3),
    muted: !!D.userMuted,
    preservePitch: !!D.preservePitch,
    slowVariant: D.slowVariant,
    roi: !!$('roiChk').checked,
    playRally: !!D.skipIdle,
    playLong: !!D.skipShort,
    playManual: !!D.useManual,
    manMode: !!D.showMan,
    courtShow: !!($('courtShowChk') && $('courtShowChk').checked),
    magOn: !!MAG.on,
    magZoom: MAG.zoom,
    snap: !!(SNAP_CFG && SNAP_CFG.on),
    dbg: {diff: !!DBG.diff, pose: DBG.pose.map(Boolean), fix: DBG.fix.map(Boolean)},
    tlFold: !!D.tlFold,
    listAlgo: D.listAlgo,
    selected: Array.from(D.selected),
    cur: {
      kind: D.curKind || 'whole',
      i: D.curI || 0,
      key: D.playingKey || '',
      list: (D.curList || []).map(g => [+(+g.start).toFixed(2), +(+g.end).toFixed(2),
                                        g._whole ? 1 : 0])
    }
  };
}

function applyUI(ui, t){
  if (!ui || typeof ui !== 'object') return;
  applyingUI = true;        // 还原过程中别把半套状态存回去
  /* 「偏移调整」不跟项目走：每次开项目 / 刷新页面都回到不勾，
     免得上次勾着、这次一点轨道就被拖动（这开关的存在意义就是防误拖）。 */
  D.offAdj = false;
  try{
  /* --- 播放条 --- */
  if (RATES.includes(+ui.rate)) setRate(+ui.rate);
  if (ui.volume != null) video.volume = Math.max(0, Math.min(1, +ui.volume || 0));
  if (ui.muted != null){
    D.userMuted = !!ui.muted;
    video.muted = D.userMuted || video.volume === 0;
  }
  if (ui.preservePitch != null){
    D.preservePitch = !!ui.preservePitch;
    $('pitchChk').checked = D.preservePitch;
  }
  if (ui.slowVariant && ['crisp', 'mixed', 'smooth', 'long'].includes(ui.slowVariant)){
    D.slowVariant = ui.slowVariant;
    $('slowVariant').value = ui.slowVariant;
  }
  $('vol').value = video.muted ? 0 : video.volume;
  syncVolIcon();
  if (ui.roi != null){ $('roiChk').checked = !!ui.roi; roiLayout(); }
  if (ui.playRally != null){ D.skipIdle = !!ui.playRally; $('playRally').checked = D.skipIdle; }
  if (ui.playLong != null){ D.skipShort = !!ui.playLong; $('playLong').checked = D.skipShort; }
  if (ui.playManual != null){ D.useManual = !!ui.playManual; $('playManual').checked = D.useManual; }
  /* --- 人标 / debug --- */
  if (ui.manMode != null) setManMode(!!ui.manMode);
  if (ui.courtShow != null && $('courtShowChk')){
    $('courtShowChk').checked = !!ui.courtShow;
    try{ localStorage.setItem('tl.courtShow', ui.courtShow ? '1' : '0'); }catch(e){}
    roiLayout();
  }
  if (ui.magOn != null && $('magChk')){
    MAG.on = !!ui.magOn;
    $('magChk').checked = MAG.on;
    if (!MAG.on) magHide();
  }
  if (+ui.magZoom > 0 && $('magSel')){
    MAG.zoom = +ui.magZoom;
    $('magSel').value = String(MAG.zoom);
  }
  try{ localStorage.setItem('tl.mag', JSON.stringify({on: MAG.on, zoom: MAG.zoom})); }catch(e){}
  if (ui.snap != null && SNAP_CFG){
    SNAP_CFG.on = !!ui.snap;
    if ($('courtSnapChk')) $('courtSnapChk').checked = SNAP_CFG.on;
    try{ localStorage.setItem('court.snap', SNAP_CFG.on ? '1' : '0'); }catch(e){}
  }
  if (ui.dbg && typeof ui.dbg === 'object'){
    DBG.diff = !!ui.dbg.diff;
    if (Array.isArray(ui.dbg.pose)) DBG.pose = POSE_META.map((_, i) => !!ui.dbg.pose[i]);
    if (Array.isArray(ui.dbg.fix)) DBG.fix = FIX_MODES.map((_, i) => !!ui.dbg.fix[i]);
    saveDbg();
    /* 无条件调用：勾选被项目里的 false 关掉时，只有它能把这 6 条轨道收起来
       （原来写了 if (dbgAny())，于是「关勾选」这条路上轨道会留在画面上） */
    applyPeopleAlgo();
  }
  if (ui.tlFold != null) applyTlFold(!!ui.tlFold, true);
  /* --- 回合列表 --- */
  if (ui.listAlgo && ['auto', 'friend-classic', 'friend-two'].includes(ui.listAlgo)){
    D.listAlgo = ui.listAlgo;
    D.friendMode = D.listAlgo === 'friend-two' ? 'two' : 'classic';
    $('listAlgoSel').value = D.listAlgo;
    if (D.listAlgo !== 'auto') loadFriendRallies(false);
  }
  if (Array.isArray(ui.selected)) D.selected = new Set(ui.selected.map(String));
  /* 当前列表 / 当前条目：项目里记了就用项目的，没记就保持 restoreCurState 的结果 */
  const cu = ui.cur;
  if (cu && Array.isArray(cu.list) && cu.list.length){
    const keys = new Set(listSorted().map(rallyKey));
    const list = cu.list.map(g => (+g[2] === 1
      ? {start: mainLo(), end: mainHi(), duration: D.duration || 0, _whole: 1}
      : {start: +g[0], end: +g[1], duration: +((+g[1]) - (+g[0])).toFixed(2), _whole: 0}
    )).filter(g => isFinite(g.start) && isFinite(g.end) && g.end > g.start &&
                    (g._whole || keys.has(rallyKey(g))));
    if (list.length){
      D.curKind = list.length === 1 && isWholeItem(list[0]) ? 'whole'
        : (cu.kind === 'time' ? 'time' : 'list');
      D.curList = list;
      D.curI = Math.max(0, Math.min(list.length - 1, Number(cu.i) || 0));
      // 当前条目：优先按 key 找（列表顺序可能变过），找不到就用下标
      if (cu.key){
        const k = list.findIndex(g => rallyKey(g) === cu.key);
        if (k >= 0) D.curI = k;
        const g = list[D.curI];
        D.playingKey = (g && !isWholeItem(g)) ? rallyKey(g) : null;
      }
    }
  }
  } finally { applyingUI = false; }
}

/* 改一个开关就立刻把 ui 存回服务端（顺带写项目文件），不用等下一次 3 s 轮询。
   ★ 这里必须用 var：setRate() 在页面初始化时就会调用它，那时脚本还没跑到这一行，
     用 let 会撞「Cannot access 'uiSaveT' before initialization」。 */
var uiSaveT = 0, applyingUI = false;
function saveUISoon(delay){
  if (applyingUI) return;          // 正在还原项目里的界面现场，别把半套状态存回去
  clearTimeout(uiSaveT);
  uiSaveT = setTimeout(() => {
    if (!D.path || applyingUI) return;
    fetch('/api/state', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({path: D.path, ui: collectUI()})}).catch(() => {});
  }, delay == null ? 400 : delay);
}
/* 常见开关：勾一下 / 换一项就存一次 */
['roiChk', 'pitchChk', 'slowVariant', 'playRally', 'playLong', 'playManual',
 'manMode', 'courtShowChk', 'magChk', 'magSel', 'listAlgoSel', 'courtSnapChk']
  .forEach(id => {
    const el = $(id);
    if (el) el.addEventListener('change', () => saveUISoon());
  });

/* ---------- 启动 ---------- */
window.addEventListener('resize', fitCanvas);
new ResizeObserver(fitCanvas).observe(cv);
fitCanvas();
(async () => {
  // 上一页把提示存进 sessionStorage（换项目要重载，toast 保不住）
  let flash = '';
  try{
    flash = sessionStorage.getItem('tn_flash') || '';
    sessionStorage.removeItem('tn_flash');
  }catch(e){}
  if (flash) setTimeout(() => toast(flash, 7000), 600);
  try{
    // 每个标签页记住自己打开的项目（sessionStorage 按标签页隔离），
    // 这样两个网页各自刷新都不会被另一个网页「最后打开的项目」顶掉。
    let tabPath = '', tabProj = '';
    try{
      tabPath = sessionStorage.getItem('tn_tab_path') || '';
      tabProj = sessionStorage.getItem('tn_tab_proj') || '';
    }catch(e){}
    const p = await (await fetch('/api/project')).json();
    // 先把「最近打开」填上：不管下面走哪条路（有项目 / 没项目 / 老后端），文件菜单都是可用的
    if (p && p.recent) renderRecent(p.recent);
    // 老后端（还没重启的进程）没有 /api/project：退回老办法，先把上次的视频打开，
    // 免得刷新一下变成「未打开项目」又点不了「打开视频」（那个按钮已经去掉了）
    if (!p || !('open' in p)){
      const s = await (await fetch('/api/state')).json();
      const want0 = tabPath || (s.open && s.path ? s.path : (s.last || ''));
      if (want0){
        const info = await (await fetch('/api/open', {method:'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({path: want0})})).json();
        if (!info.cancelled){ applyOpen(info); setProject(null); }
      } else setProject(null);
      return;
    }
    if (p && p.open && !p.main){
      // 空项目（还没放视频）：没有现场可装，只把项目名挂上，画布中央提示「添加视频」
      setProject(p);
      return;
    }
    if (p && p.open && p.main){
      // 服务端已经有项目在开着（刷新页面 / 另一个标签页开的）：把现场装回来。
      // 有项目文件就以文件为准（它才是唯一真相）；还没保存过的项目退回按主视频取状态。
      let info = {cancelled: true};
      if (p.path){
        info = await (await fetch('/api/project/open', {method:'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({path: p.path})})).json();
      }
      if (info.cancelled){
        info = await (await fetch('/api/open', {method:'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({path: p.main})})).json();
      }
      if (!info.cancelled){ afterOpenCommon(info); setProject(info.project || p); }
      else if (info.error) toast(info.error, 6000);
      return;
    }
    // 服务端没有项目：试一下本浏览器上次用的项目文件
    let want = tabProj;
    if (!want){ try{ want = localStorage.getItem('tl.lastProject') || ''; }catch(e){} }
    if (want){
      const info = await (await fetch('/api/project/open', {method:'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({path: want})})).json();
      if (!info.cancelled){ afterOpenCommon(info); return; }
      if (info.error) toast('上次的项目打不开：' + info.error, 6000);
    }
    setProject(null);
  }catch(e){ setProject(null); }
})();
