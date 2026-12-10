# -*- coding: utf-8 -*-
"""只读自检：pose_exp._dedup_skel 改完后的行为（门槛严格 >0.5、躯干缺失走 0.60 规则）。
不跑推理、不写任何数据文件。"""
import pose_exp as P

W, H = 640, 360


def person(bbox, cx, cy, L, score, conf=0.9):
    kp = [[(cx + (j - 8) * L * 0.1) / W, (cy + (j - 8) * L * 0.2) / H, conf] for j in range(17)]
    kp[5] = [(cx - L * 0.3) / W, (cy - L / 2) / H, conf]
    kp[6] = [(cx + L * 0.3) / W, (cy - L / 2) / H, conf]
    kp[11] = [(cx - L * 0.2) / W, (cy + L / 2) / H, conf]
    kp[12] = [(cx + L * 0.2) / W, (cy + L / 2) / H, conf]
    return {'bbox': list(bbox), 'score': score, 'kpts': kp}


def no_torso(p):
    p['kpts'][11][2] = 0.05
    p['kpts'][12][2] = 0.05
    return p


print('常量：DEDUP_CONT=%s NT_CONT=%s TRANS=%s SHAPE=%s CMIN=%s'
      % (P.DEDUP_CONT, P.NT_CONT, P.DEDUP_TRANS, P.DEDUP_SHAPE, P.DEDUP_CMIN))


def show(nm, people):
    keep, killed = P._dedup_skel(people)
    why = [k[1] for k in killed]
    print('%-28s 留 %d 杀 %d %s' % (nm, len(keep), len(killed), why))


show('同一人双框（包含度≈0.87）', [person([100, 100, 160, 220], 130, 160, 60, 0.9),
                                  person([105, 105, 150, 200], 130, 160, 60, 0.5)])
show('异人（躯干中心差 50px）', [person([100, 100, 160, 220], 130, 160, 60, 0.9),
                               person([105, 105, 150, 200], 180, 160, 60, 0.5)])
show('包含度正好 0.5（应都留）', [person([100, 100, 200, 200], 150, 150, 60, 0.9),
                                person([175, 100, 225, 150], 150, 150, 60, 0.5)])
show('包含度 0.52（应杀 1）', [person([100, 100, 200, 200], 150, 150, 60, 0.9),
                              person([174, 100, 224, 150], 150, 150, 60, 0.5)])
show('无躯干 + 包含度≈0.93（应丢）', [person([100, 100, 160, 220], 130, 160, 60, 0.9),
                                   no_torso(person([104, 104, 150, 196], 130, 160, 60, 0.5))])
show('无躯干 + 包含度≈0.2（应留）', [person([100, 100, 160, 220], 130, 160, 60, 0.9),
                                  no_torso(person([150, 100, 200, 180], 175, 140, 50, 0.5))])
show('单框无躯干（应留）', [no_torso(person([100, 100, 160, 220], 130, 160, 60, 0.9))])
