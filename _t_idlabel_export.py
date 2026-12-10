# -*- coding: utf-8 -*-
"""从项目文件里把身份标注导出成一份活文件（不覆盖现有活文件）。

用法：
  python _t_idlabel_export.py <项目文件> <输出路径> [变体名，默认 ylp640_256]

例：
  python _t_idlabel_export.py "P:\\guoxi\\SynologyDrive\\Desktop\\annot_人物标记_只读项目文件.tnproj.json.bak_1209_175430" "P:\\tracknet\\labels\\identity_labels_B45.json"

输出文件的结构与 labels/identity_labels_<变体>.json 完全一致，可以直接被页面读。
注意：导出的是哪一版编号，就必须配哪一版轨迹，见项目管理任务书 §4.5。
"""
import json
import os
import sys


def seg_stats(asg):
    nseg = sum(len(v) for v in asg.values())
    frames = sum(int(s['f1']) - int(s['f0']) + 1 for v in asg.values() for s in v)
    return len(asg), nseg, frames


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    src, dst = sys.argv[1], sys.argv[2]
    variant = sys.argv[3] if len(sys.argv) > 3 else 'ylp640_256'
    if not os.path.isfile(src):
        print('源文件不存在：%s' % src)
        return 1
    with open(src, encoding='utf-8') as f:
        j = json.load(f)
    body = ((j.get('idlabel') or {}).get('variants') or {}).get(variant)
    if not isinstance(body, dict) or not isinstance((body.get('data') or {}).get('assign'), dict):
        print('这个项目文件里没有 %s 的身份标注' % variant)
        return 1
    nid, nseg, frames = seg_stats(body['data']['assign'])
    if os.path.abspath(dst) == os.path.abspath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         'labels', 'identity_labels_%s.json' % variant)):
        print('拒绝直接覆盖当前活文件；请换一个输出名，核对后再手动替换。')
        return 1
    d = os.path.dirname(os.path.abspath(dst))
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = dst + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(body, f, ensure_ascii=False)
    os.replace(tmp, dst)
    print('已导出：%s' % dst)
    print('  变体 %s  号 %d  段 %d  帧 %d  saved=%s'
          % (variant, nid, nseg, frames, body.get('saved')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
