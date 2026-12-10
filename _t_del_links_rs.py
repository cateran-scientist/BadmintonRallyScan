"""删除 rally_stream.py 里的人形采集与「只算人形」作业。

gflow 行仍保留 5 列（people 恒为 None），下游 merge_ground_track / 前端解析都不用改。
"""
from pathlib import Path

P = Path(__file__).resolve().parent / 'rally_stream.py'
s = P.read_text(encoding='utf-8')
n0 = len(s.split('\n'))


def cut_between(a_sub, b_sub, expect=None, label=''):
    global s
    a = s.find(a_sub)
    if a < 0:
        raise SystemExit('找不到起点：%r' % a_sub)
    if s.find(a_sub, a + 1) >= 0:
        raise SystemExit('起点不唯一：%r' % a_sub)
    b = s.find(b_sub, a)
    if b < 0:
        raise SystemExit('找不到终点：%r' % b_sub)
    seg = s[a:b]
    if expect and expect not in seg:
        raise SystemExit('段内缺少预期内容 %r' % expect)
    a = s.rfind('\n', 0, a) + 1
    b = s.rfind('\n', 0, b) + 1
    s = s[:a] + s[b:]
    print('cut  %-42s (%d 行)' % (label or a_sub[:42], seg.count('\n')))


def sub(old, new, why=''):
    global s
    c = s.count(old)
    if c != 1:
        raise SystemExit('替换命中 %d 次：%r' % (c, old[:60]))
    s = s.replace(old, new, 1)
    print('sub  %s' % (why or old.strip()[:52]))


# 1. 常量
sub("GR_PEOPLE_EVERY = 1   # 人形检测采样间隔（1 = 每帧都跑）\n"
    "PEOPLE_ENABLED = False  # 人形检测：轨道/复选框已移除，默认不再计算；代码保留，需要时可改回 True\n",
    "", '删除 PEOPLE_ENABLED / GR_PEOPLE_EVERY')

# 2. 采集块（people 槽保留 None）
cut_between("if PEOPLE_ENABLED and i % GR_PEOPLE_EVERY == 0:",
            "slot = int(round(gt * GR_SAVE_HZ))",
            expect="_detect_people_img", label='人形采集块')

sub("                    # 人形检测：每帧都跑，结果随行下发/落盘\n                    people = None\n",
    "                    # 人形检测已下线：people 槽保留 None 占位，gflow 行仍是 5 列\n"
    "                    people = None\n", '采集块注释')

# 3. 「只算人形」作业类
cut_between("class PeopleRescanJob(threading.Thread):", "def trailing_mean(v, w=5):",
            expect="merge_people_only", label='PeopleRescanJob 类')

P.write_text(s, encoding='utf-8')
print('\n行数 %d -> %d' % (n0, len(s.split('\n'))))
