"""Load Xu's 50,000 independent cohesive lock-clumped 5:5 curtain-parted short male hair curves into Blender 5.3."""
import sys
from pathlib import Path
from surface import *
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hair_locks import enhanced_hair_material


def build(data, dense=True):
    col = '04  男士中分蓬松短发 · 独立曲线'
    m = [
        enhanced_hair_material(Graph, lin, '发丝 / 乌黑内层', .994, .04, .32, coat=.22),
        enhanced_hair_material(Graph, lin, '发丝 / 自然黑发', .985, .06, .27, coat=.26),
        enhanced_hair_material(Graph, lin, '发丝 / 柔光碎发', .966, .08, .24, coat=.28),
    ]
    layers = [
        ('top_under',   '头顶内层'),
        ('top_main',    '头顶主发'),
        ('top_silk',    '头顶层次丝'),
        ('top_wisp',    '头顶碎发'),
        ('fringe_main', '中分逗号刘海'),
        ('fringe_wisp', '额前轻丝'),
        ('side_crop',   '两侧蓬松层次'),
        ('side_taper',  '鬓角渐变层'),
        ('back_upper',  '后脑层次发'),
        ('back_nape',   '后颈渐变发'),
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
    print('Xu Hair', counts, 'TOTAL=', sum(c[1] for c in counts), flush=True)
