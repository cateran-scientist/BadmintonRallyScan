"""删除 app_server.py 里人形链 A / 「只算人形」的后端代码。

两种手法：
  cut_between(起点子串, 终点子串)：删掉起点行到终点行之前的所有行（保留终点行）
  drop(多行文本)：按完整文本块删除，要求全文只命中 1 次
每步都断言，失败立即退出、文件不写。
"""
import re
from pathlib import Path

P = Path(__file__).resolve().parent / 'app_server.py'
s = P.read_text(encoding='utf-8')
n0 = len(s.split('\n'))


def cut_between(a_sub, b_sub, expect=None):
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
    # 回退到行首
    a = s.rfind('\n', 0, a) + 1
    s = s[:a] + s[b:]
    print('cut  %-46s … %-34s (%d 行)' % (a_sub[:46], b_sub[:34], seg.count('\n')))


def drop(text, why=''):
    global s
    c = s.count(text)
    if c != 1:
        raise SystemExit('块命中 %d 次（要求 1）：%r %s' % (c, text[:60], why))
    s = s.replace(text, '', 1)
    print('drop %s (%d 行)' % (why or text.strip().split('\n')[0][:46], text.count('\n') + 1))


def sub(old, new, why=''):
    global s
    c = s.count(old)
    if c != 1:
        raise SystemExit('替换命中 %d 次（要求 1）：%r' % (c, old[:60]))
    s = s.replace(old, new, 1)
    print('sub  %s' % (why or old.strip()[:52]))


# --- 路由 ---
drop("""        if u.path == '/api/footfix':
            return self.api_footfix(q)
        if u.path == '/api/people/rescan/status':
            return self.api_people_rescan_status(q)
        if u.path == '/api/people':
            return self.api_people(q)
""", 'GET 路由：footfix / rescan/status / people')

drop("""        if u.path == '/api/people_frame':
            return self.api_people_frame(q)
""", 'POST 路由：people_frame')

drop("""        if u.path == '/api/footfix':
            return self.api_footfix(None, b)
""", 'POST 路由：footfix')

drop("""        if u.path == '/api/people/rescan':
            return self.api_people_rescan_start(b)
        if u.path == '/api/people/rescan/stop':
            return self.api_people_rescan_stop(b)
""", 'POST 路由：people/rescan')

# --- 方法定义 ---
cut_between('    def api_people_frame(self, q):', '    def api_vhit(self, q=None):',
            expect='_detect_people_img')
cut_between('    def api_footfix(self, q=None, body=None):', '    def api_pose_exp(self, q=None):',
            expect='footfix_file')
cut_between('    def api_people_rescan_start(self, b):', '    def api_clear_auto(self, b=None):',
            expect='PEOPLE_JOBS')

# --- 模块级函数 ---
cut_between('def detect_people(path, t):', 'STATE_LOCK = threading.RLock()',
            expect='_detect_people_img')
cut_between('# ---------------- 脚点修正结果', 'def merge_signal_track(',
            expect='footfix_file')
cut_between('def merge_people_only(path, people, ranges):', 'def load_ground(path):',
            expect='people_frames')

# --- 单行/小块 ---
sub("from rally_stream import DetectJob, PeopleRescanJob",
    "from rally_stream import DetectJob", 'import 去掉 PeopleRescanJob')
sub("PEOPLE_JOBS = {}     # key_of(path) -> PeopleRescanJob（只重算人形检测）\n", '',
    'PEOPLE_JOBS 全局')
sub("_LAST_CAP = {'img': None, 't': -1.0}\n_CAP_LOCK = threading.Lock()\n", '',
    '_LAST_CAP / _CAP_LOCK')

# 监督线程：人形重算在跑就别起机标作业
drop("""    pj = PEOPLE_JOBS.get(key_of(path))
    if pj and pj.running:
        return          # 正在只重算人形：别再起机标作业，避免两边同时写 ground json
""", '监督线程的 rescan 互斥')

# api_detect_start：同上
drop("""        pj = PEOPLE_JOBS.get(key_of(path))
        if pj and pj.running:
            return self._json({'error': '正在只重算人形，请先等它结束或点停止'}, 409)
""", 'api_detect_start 的 rescan 互斥')

# 清除机标时顺带清 footfix
drop("""        # 修正脚点（前端按 ID 平滑后的值，sig/footfix_<key>.json）同样是机标产物，
        # 不清的话「清除」之后文件还在，下次打开又被读回来，跟界面不一致。
        ffbak = clear_cache_file(footfix_file(path))
""", '清除里的 footfix 备份')
sub("""                           'spec_cols_backup': spcbak, 'footfix_backup': ffbak})""",
    """                           'spec_cols_backup': spcbak})""", '清除返回值去掉 footfix')

P.write_text(s, encoding='utf-8')
print('\n行数 %d -> %d' % (n0, len(s.split('\n'))))
