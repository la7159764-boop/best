"""Load Zhou's 100,000 independent collarbone-length hair curves into Blender 5.3 with realistic dark-espresso hair BSDF."""
from surface import *


def build(data, dense=True):
    col = '04  锁骨披肩发 · 独立曲线'
    m = [
        hair_material('发丝 / 乌黑内层', .988, .08, .44),
        hair_material('发丝 / 自然黑发', .975, .11, .37),
        hair_material('发丝 / 柔光折光丝', .945, .15, .31),
    ]
    layers = [
        ('under',       '内层发量'),
        ('main',        '外层主发'),
        ('silk',        '折光柔丝'),
        ('edge',        '轮廓碎发'),
        ('fly',         '游离细发'),
        ('whorl',       '后脑发旋层'),
        ('veil',        '后发轻纱'),
        ('part_sweep',  '偏分额侧发'),
        ('temple_wisp', '鬓角碎丝'),
        ('crown_fly',   '发顶微光丝'),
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
    print('Zhou Hair', counts, 'TOTAL=', sum(c[1] for c in counts), flush=True)
