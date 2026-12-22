"""Load Su's 100,000 independent high-ponytail hair strands + sculpted matte charcoal fabric scrunchie."""
import json
from surface import *
from numpy import sin, cos, pi

TIE = np.array([6.0, 1582.0, -64.0])


def scrunchie():
    """Sculpted 3D matte charcoal fabric hair tie wrapping the high ponytail root cleanly."""
    g = Graph('高马尾发圈 · 磨砂炭黑')
    v = g.node('TexCoord', -900, 0).outputs['Object']
    n = g.noise(v, 950., -560, -140, 4.0)
    b = g.bump(n, .00025, .48, -160, -140)
    g.bs(lin([.095, .098, .105]), .78, spec=.26, sheen=.65, bump=b)

    # Torus with soft organic fabric gathers tilted cleanly around ponytail axis
    u, w = np.meshgrid(np.linspace(0., 2. * pi, 49), np.linspace(0., 2. * pi, 25))
    gather = 1.0 + .16 * sin(u * 14.) + .08 * cos(u * 23.)
    R_maj = 15.5
    r_min = 5.4 * gather
    rx = (R_maj + r_min * cos(w)) * cos(u)
    ry = r_min * sin(w)
    rz = (R_maj + r_min * cos(w)) * sin(u)
    # Tilt scrunchie normal toward ponytail exit direction (+Y upward, -Z backward)
    ang = math.radians(-38.)
    ca, sa = cos(ang), sin(ang)
    vy = ry * ca - rz * sa
    vz = ry * sa + rz * ca
    V = np.stack([TIE[0] + rx, TIE[1] + vy, TIE[2] + vz], -1)
    mesh('高马尾发圈', V, grid(V.shape[0], V.shape[1], False), g.mat, '03  睫毛与眉毛', 1)


def build(d, dense):
    # Natural deep espresso-black East Asian hair with subtle warm sheen on sunlit outer strands
    mats = [
        hair_material('发芯 · 乌黑', .978, .115, .395),
        hair_material('主发 · 自然黑茶', .956, .155, .348),
        hair_material('表层 · 柔光黑丝', .924, .195, .325),
    ]
    records = []
    layers = [
        ('scalp_front', '前额束发'),
        ('scalp_side', '侧颅束发'),
        ('scalp_nape', '后颈束发'),
        ('scalp_fly', '头顶绒毛'),
        ('pony_core', '马尾发芯'),
        ('pony_outer', '马尾外层'),
        ('pony_wisp', '马尾飘丝'),
        ('fringe', '空气刘海'),
        ('fringe_wisp', '额前轻丝'),
        ('side_tendril', '双侧碎发'),
    ]
    for f, name in layers:
        a = np.load(W / (f + '.npz'))
        P = a['P']
        R = a['R']
        m = mats[int(a['mat'])]
        if not dense and len(P) > 10000:
            P = P[::2]
            R = R[::2] * 1.5
        curves(name, P, R, m, '04  高马尾 · 独立曲线')
        records.append([name, len(P), P.shape[1]])
    scrunchie()
    print('Su Hair', records, 'TOTAL=', sum(x[1] for x in records), flush=True)
    if dense:
        (W / 'strands.json').write_text(json.dumps(records, ensure_ascii=False), encoding='utf-8')
