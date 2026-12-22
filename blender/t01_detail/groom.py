"""Load Teacher Lin's 100,000 independent sleek chin-length bob hair curves into Blender 5.3."""
from surface import *


def build(data, dense=True):
    col = '04  齐颌波波短发 · 独立曲线'
    m = [
        hair_material('发丝 / 深咖内层', .935, .12, .42),
        hair_material('发丝 / 自然深栗棕', .895, .16, .36),
        hair_material('发丝 / 丝绸高光丝', .855, .20, .30),
    ]
    layers = [
        ('crown_under', '头顶内层'),
        ('crown_main',  '头顶主发'),
        ('crown_silk',  '头顶柔光丝'),
        ('crown_wisp',  '头顶碎发'),
        ('sweep_right', '偏分长侧流'),
        ('sweep_left',  '偏分短侧流'),
        ('side_frame',  '修饰脸颊弧层'),
        ('back_outer',  '后脑外弧层'),
        ('back_inner',  '后脑内扣层'),
        ('nape_under',  '后颈内衬发'),
    ]
    counts = []
    for key, name in layers:
        d = np.load(W / (key + '.npz'))
        P, R, mt = d['P'], d['R'], int(d['mat'])
        if not dense:
            step = max(1, len(P) // 1800)
            P, R = P[::step], R[::step]
        curves(name, P, R, m[mt], col)
        counts.append([name, len(P), P.shape[1]])
    print('T01 Hair', counts, 'TOTAL=', sum(c[1] for c in counts), flush=True)
