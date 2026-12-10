// 几何断言：drawNewIdBolt 的所有绘制顶点必须严格落在框矩形内（含边界）
// 用法：node _t_bolt_geom.js
const fs = require('fs'), vm = require('vm');
const s = fs.readFileSync('index.html', 'utf8');
const m = s.match(/function drawNewIdBolt\([\s\S]*?\n\}/);
if (!m) { console.error('没找到 drawNewIdBolt'); process.exit(2); }

const boxes = [
  [100, 200, 118.5, 275],      // 远人窄框（约 18.5 × 75）
  [100, 200, 140, 400],        // 中等
  [0, 0, 200, 600],            // 近景大框
  [10, 10, 19, 30],            // 极小（刚过 8 px 门槛）
  [500, 100, 505, 120],        // 宽 5：应直接不画
  [50, 50, 70, 50.5],          // 高 0.5：应直接不画
];

let bad = 0;
for (const [x1, y1, x2, y2] of boxes) {
  const polys = [];
  const ctx = {
    globalAlpha: 1, fillStyle: '',
    save() {}, restore() {}, beginPath() { this.cur = null; },
    moveTo(x, y) { this.cur = [[x, y]]; },
    lineTo(x, y) { if (!this.cur) this.cur = []; this.cur.push([x, y]); },
    closePath() { if (this.cur) polys.push(this.cur); },
    fill() {},
  };
  const sandbox = { dbgCtx: ctx, Math, Map, String };
  vm.createContext(sandbox);
  vm.runInContext(m[0] + '\nthis.__f = drawNewIdBolt;', sandbox);
  try { sandbox.__f(x1, y1, x2, y2, 1); } catch (e) { console.log('抛异常：' + e.message); bad++; continue; }

  if (!polys.length) {
    const tiny = (x2 - x1) <= 8 || (y2 - y1) <= 8;
    console.log((tiny ? '  [PASS] ' : '  [FAIL] ') + '框 ' + [x1, y1, x2, y2] + ' 不画' + (tiny ? '（尺寸不足，预期）' : '（不该）'));
    if (!tiny) bad++;
    continue;
  }
  let mnx = Infinity, mxx = -Infinity, mny = Infinity, mxy = -Infinity, off = 0;
  for (const poly of polys) for (const [x, y] of poly) {
    mnx = Math.min(mnx, x); mxx = Math.max(mxx, x);
    mny = Math.min(mny, y); mxy = Math.max(mxy, y);
    if (x < x1 - 1e-9 || x > x2 + 1e-9 || y < y1 - 1e-9 || y > y2 + 1e-9) off++;
  }
  const inside = off === 0;
  console.log((inside ? '  [PASS] ' : '  [FAIL] ') + '框 ' + [x1, y1, x2, y2].join(',') +
    '：' + polys.length + ' 个多边形，x ' + mnx.toFixed(2) + '~' + mxx.toFixed(2) +
    '，y ' + mny.toFixed(2) + '~' + mxy.toFixed(2) +
    (off ? '，越界顶点 ' + off : '，无越界'));
  if (!inside) bad++;
  // 「撑满」：最外层轮廓应吃到框线内侧（x 方向至少留 1.5 px，其余差 ≤ 2 px）
  const gapX = (mnx - x1), gapY = (mny - y1);
  const gapX2 = (x2 - mxx), gapY2 = (y2 - mxy);
  const fillOK = gapX >= 1.4 && gapX2 >= 1.4 && gapY >= 1.4 && gapY2 >= 1.4 &&
                 gapX <= 2.5 && gapX2 <= 2.5 && gapY <= 2.5 && gapY2 <= 2.5;
  console.log((fillOK ? '  [PASS] ' : '  [FAIL] ') + '   四边留白：左 ' + gapX.toFixed(2) +
    ' 右 ' + gapX2.toFixed(2) + ' 上 ' + gapY.toFixed(2) + ' 下 ' + gapY2.toFixed(2) + ' px');
  if (!fillOK) bad++;
}
console.log(bad ? '\n失败 ' + bad + ' 项' : '\n全部通过');
process.exit(bad ? 1 : 0);
