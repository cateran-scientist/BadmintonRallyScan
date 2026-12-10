"""删除 index.html 里的四条功能（链 A / YLP640 变体 / 只算人形 / 地面活动-位移）。

安全措施：
  1. 每个区间删除前断言首行、末行都含预期关键词，不匹配立即中止（文件不动）。
  2. 区间按行号降序执行，前面的删除不会影响后面的行号。
  3. 单行改写放在区间删除之后，用唯一子串定位。
跑完请用 _t_jscheck.py 做语法校验。
"""
import sys
from pathlib import Path

P = Path(__file__).resolve().parent / 'index.html'
src = P.read_text(encoding='utf-8')
lines = src.split('\n')
n0 = len(lines)


def del_range(a, b, ef, el):
    """删除 1-based 闭区间 [a,b]，断言首末行内容。"""
    first, last = lines[a - 1], lines[b - 1]
    if ef not in first:
        raise SystemExit('区间 %d 首行不符：期望含 %r，实际 %r' % (a, ef, first[:100]))
    if el not in last:
        raise SystemExit('区间 %d 末行不符：期望含 %r，实际 %r' % (b, el, last[:100]))
    del lines[a - 1:b]
    print('del %4d-%-4d  %s' % (a, b, first.strip()[:62]))


def find1(sub):
    idx = [i for i, l in enumerate(lines) if sub in l]
    if len(idx) != 1:
        raise SystemExit('子串 %r 命中 %d 处（要求唯一）' % (sub, len(idx)))
    return idx[0]


def set_line(sub, new):
    i = find1(sub)
    print('set %4d      %s' % (i + 1, new.strip()[:62]))
    lines[i] = new


def del_line(sub):
    i = find1(sub)
    print('del %4d      %s' % (i + 1, lines[i].strip()[:62]))
    del lines[i]


# ---------------- 1. 区间删除（严格降序） ----------------

# 时间轴「地面活动（位移）」轨道
del_range(6075, 6077, "laneCached('gflow'", "地面活动（位移）")
# geom 里的位移轨道
del_range(5454, 5454, "g.gflow = {y, h: 16}", "g.gflow = {y, h: 16}")
# 清空缓存里的人形字段
del_range(4882, 4885, "D.gpeople = []", "_footFixKey = ''")
# 骨架平滑下拉的事件绑定
del_range(3744, 3752, "(function(){", "})();")
# 「只算人形」前端整段
del_range(3698, 3742, "「只算人形」", "};")
# POSE_META 里的 YLP640 条目与说明注释
del_range(3646, 3649, "// off: true", "ylp640', label")
# 位移 group 的画面绘制
del_range(3016, 3071, "function drawGroundGroups(w, h){", "}")
# 图例里的位移一行
del_range(2931, 2931, "DBG.flow) rows.push", "地面活动（位移）")
# nearestPeople（只服务链 A）
del_range(2912, 2925, "当前时刻最近的人形检测帧", "}")
# nearestGroups（只服务位移绘制）
del_range(2898, 2909, "当前时刻最近的 group 帧", "}")
# loadGround 里的 groups / people / 精修
del_range(2548, 2550, "gGroups = Array.isArray", "applyPoseRefined();")
# loadGround 里的活动分
del_range(2544, 2545, "const sc = Array.isArray(j.score)", "D.gmov = sc.map")
# applyPoseRefined 整个函数
del_range(2507, 2537, "第二步精修数据", "}")
# applyGroundRows 的 people 分支
del_range(2491, 2500, "const people = r[4]", "}")
# drawTracks（无人调用）
del_range(2222, 2273, "function drawTracks(w, h){", "}")
# 脚点平滑 + 落盘 + ensurePeopleTracks
del_range(2114, 2198, "脚点平滑（按追踪器 ID 分组", "}")
# footOfOrBottom（只被上面两处调用）
del_range(1896, 1901, "数据不完整时的退化", "}")
# drawPersonBoxes（无人调用）
del_range(1802, 1852, "function drawPersonBoxes(w, h){", "}")
# 关键点时域平滑（只服务 drawPersonBoxes）
del_range(1708, 1774, "显示端骨架平滑", "}")
# drawPeople 里的位移分支
del_range(1701, 1701, "DBG.flow) drawGroundGroups", "drawGroundGroups")
# 俯视网格常量 + gGroups + gTimer
del_range(1358, 1361, "GR_W = 120", "gTimer = null")
# D 里人形相关字段
del_range(550, 554, "gpeople: []", "gfoot: []")
# D 里的活动分（只给位移轨道用）
del_range(548, 548, "gmov: []", "gmov: []")
# D 里的 galgo（无人读取）
del_range(547, 547, "galgo:", "galgo:")
# 「只算人形」按钮的 HTML
del_range(468, 472, 'style="display:none"', "</div>")
# 位移 checkbox
del_range(466, 467, "dbgFlowChk", "</div>")
# 骨架平滑下拉（只服务已删的 smoothKpts）
del_range(444, 460, '<div class="row">', "</div>")
# 已下线的 dbgPose0 注释块
del_range(420, 423, "下线 YLP640 原始关键点", "-->")
# 图例里的位移一行（HTML）
del_range(370, 370, "地面活动（位移）", "地面活动（位移）")

# ---------------- 2. 单行改写 ----------------

del_line("let peopleData = [], peopleBusy = false, peopleLastAt = 0;")
del_line("peopleData = []; D.gscore = null;")
set_line("let addedSd = false, peopleTouched = false;",
         "  let addedSd = false;")
del_line("upsertByT(D.gmov, t, +(r[1]) || 0, 5e-4);")
del_line("if (Array.isArray(groups) && groups.length) upsertByT(gGroups, t, groups, 5e-4);")
set_line("D.gmov = []; D.gdiff = []; D.gonsets = []; D.gdeads = []; D.gscore = null; gGroups = [];",
         "    D.gdiff = []; D.gonsets = []; D.gdeads = [];")
set_line("if (D.gmov.length) draw();", "    draw();")
set_line("const DBG = { diff: false, flow: false, vhit: false, pose: [false, false, false] };",
         "const DBG = { diff: false, vhit: false, pose: [false, false] };")
set_line("function dbgAny(){ return DBG.diff || DBG.flow || DBG.pose.some(Boolean); }",
         "function dbgAny(){ return DBG.diff || DBG.pose.some(Boolean); }")
set_line("if (DBG.diff || DBG.flow) loadGround();", "  if (DBG.diff) loadGround();")
set_line("for (let i = 0; i < 3; i++){", "for (let i = 0; i < POSE_META.length; i++){")
set_line('id="dbgPose1"> +YLP320', 'id="dbgPose0"> +YLP320')
set_line('id="dbgPose2"> +YLP256', 'id="dbgPose1"> +YLP256')

out = '\n'.join(lines)
P.write_text(out, encoding='utf-8')
print('\n行数 %d -> %d（删掉 %d 行）' % (n0, len(lines), n0 - len(lines)))
