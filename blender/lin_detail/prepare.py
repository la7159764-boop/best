"""Build editable GNM v4 quad data and source-aligned UVs for Lin (01 · 林同学, male, height 1755 mm)."""
from pathlib import Path
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image

HERE = Path(__file__).resolve().parent
CHEN_W = HERE.parents[1] / 'artifacts' / 'chen-detail'
W = HERE.parents[1] / 'artifacts' / 'lin-detail'


def smooth(x):
    a = np.clip(x, 0, 1)
    return a * a * (3. - 2 * a)


d = np.load(CHEN_W / 'gnm_head.npz')
q = d['quads']
solution = np.load(W / 'solution.npz')
pts = solution['world'].copy()
original = solution['verts']
ids = solution['ids']
src = solution['uv']
nms = d['vertex_group_names']
groups = dict(zip(nms, d['vertex_groups'] > .5))
clear = np.load(W / 'glr-clear.npz')
mask = groups['skin_exterior'][ids] & (original[ids, 1] > 180) & (solution['sigma'].ravel() < 8)
mask &= ~groups['ears'][ids]
a = src[ids[mask]]
b = clear['xy'][mask]
model = RBFInterpolator(a, b, smoothing=508, kernel='thin_plate_spline')
uv = model(src)
sx, sy = Image.open(HERE / 'diffuse_reference.png').size

# Align male neck cleanly into Lin's white inner crew T-shirt and slate-navy heavyweight sweatshirt (eye at 1614 mm).
X, Y, Z = pts.T
blend = smooth((1555 - Y) / 100) * smooth((96 - Z) / 22)
X -= (8 + (.15 * (1500 - Y))) * blend
Z -= blend * 4.5
neck = smooth((1535 - Y) / 64.) * smooth((105 - Z) / 38.)
X[:] = 5. + (X - 5.) * (1 - neck * .06)
Z[:] = Z + 5.0 * neck
fade = smooth((1475 - Y) / 55.)
outer_sh = smooth((np.abs(X - 5.) - 62.) / 28.)
X[:] = 5. + (X - 5.) * (1 - fade * (.18 + .22 * outer_sh))
front_chest = smooth((1472 - Y) / 58.) * smooth((Z + 8.) / 34.) * smooth((88. - np.abs(X - 5.)) / 26.)
tee_front_z = np.interp(Y, [1320., 1360., 1400., 1435., 1465., 1490.], [118., 110., 100., 88., 74., 62.])
target_z = np.minimum(Z + front_chest * 32., tee_front_z - 5.0)
Z[:] = np.where(front_chest > .01, Z * (1 - front_chest) + target_z * front_chest, Z * (1 - .14 * fade))

# Clean skin mask with automatic boundary hair-shadow & background suppression
ax = abs(original[:, 0])
cy = original[:, 1]
depth = original[:, 2]
skin_mask = smooth((depth - 45) / 46) * smooth((168 - np.abs(cy - 280)) / 32)
skin_mask *= smooth((362 - cy) / 20) * smooth((Y - 1465) / 24)
skin_mask *= smooth((61 - ax) / 14)
skin_mask *= smooth((original[:, 1] - 216) / 24)
skin_mask *= smooth((uv[:, 0] - sx * 0.16) / (sx * 0.08)) * smooth((sx * 0.84 - uv[:, 0]) / (sx * 0.08))
skin_mask *= smooth((uv[:, 1] - sy * 0.12) / (sy * 0.08)) * smooth((sy * 0.88 - uv[:, 1]) / (sy * 0.08))
skin_mask[groups['ears']] = 0
skin_mask[groups['mouth_sock']] = 0

ref_im = np.array(Image.open(HERE / 'diffuse_reference.png').convert('RGB'), dtype=float) / 255.
px = np.clip(np.round(uv[:, 0]).astype(int), 0, sx - 1)
py = np.clip(np.round(uv[:, 1]).astype(int), 0, sy - 1)
sampled = ref_im[py, px]
lum = sampled[:, 0] * .299 + sampled[:, 1] * .587 + sampled[:, 2] * .114
lip = groups['upper_lip'] | groups['lower_lip']
socket = groups['eye_sockets']
inner = groups['mouth_sock']
perimeter = (~lip) & (~socket) & (~inner) & ((Y < 1572) | (ax > 38.) | (Y > 1658))
hair_guard = smooth((lum - .36) / .18)
bg_guard = smooth(((sampled[:, 0] - sampled[:, 2]) - .08) / .10)
skin_mask = np.where(perimeter, skin_mask * hair_guard * bg_guard, skin_mask)
jaw_edge = smooth((1578 - Y) / 36.) * smooth((ax - 18.) / 24.)
skin_mask *= 1. - .92 * jaw_edge * smooth((.58 - lum) / .18)
skin_mask *= 1. - .98 * jaw_edge * smooth((.16 - (sampled[:, 0] - sampled[:, 2])) / .09)
# Also strip any bright white T-shirt / background bleed under the chin/jawline
under_jaw = smooth((1562 - Y) / 22.)
skin_mask *= 1. - .96 * under_jaw * smooth((lum - .68) / .12)

cheek_sel = (skin_mask > 0.8) & (Y > 1548) & (Y < 1598) & (ax > 18) & (ax < 46)
if np.any(cheek_sel):
    srgb_med = np.median(sampled[cheek_sel], axis=0)
    lin_med = np.where(srgb_med <= .04045, srgb_med / 12.92, ((srgb_med + .055) / 1.055) ** 2.4)
else:
    lin_med = np.array([.525, .282, .198])
print('Lin calibrated linear cheek tone:', lin_med.round(3), flush=True)

uv = np.clip(uv / [sx, sy], .0001, .9999)
uv[:, 1] = 1 - uv[:, 1]

t = np.clip((Y - 1430) / 180, 0, 1)
pigment = np.tile(lin_med, (len(pts), 1)) * (.935 + .065 * t[:, None])
pigment[groups['ears']] *= [1.01, .87, .84]
pigment[inner] = [.105, .018, .020]
pigment[socket] = [.31, .088, .076]
pigment[lip] = [.44, .145, .125]
# Smoothly feathered dark hair-root follicle shadow across the entire hair-bearing male scalp (no hard line at nape!)
rear_scalp = smooth((48. - original[:, 2]) / 30.) * smooth((Y - 1544.) / 28.)
top_scalp = smooth((Y - 1678.) / 26.) * smooth((108. - original[:, 2]) / 26.)
side_scalp = smooth((ax - 56.) / 18.) * smooth((68. - original[:, 2]) / 28.) * smooth((Y - 1568.) / 24.)
scalp_w = np.clip(np.maximum.reduce([rear_scalp, top_scalp, side_scalp]), 0., 1.)
scalp_w[groups['ears']] = 0.
scalp_w[~groups['skin_exterior']] = 0.
scalp_dark = np.array([.045, .036, .032])
pigment = pigment * (1. - 0.82 * scalp_w[:, None]) + scalp_dark * (0.82 * scalp_w[:, None])

eyeuv = np.zeros_like(uv)
for side in ['left_eye', 'right_eye']:
    sel = groups[side]
    pup = sel & groups['pupils']
    center = original[pup].mean(0)
    loc = (original[sel] - center) / 12.19 + .5
    eyeuv[sel] = loc[:, :2]
    c = pts[sel].mean(0)
    pts[sel] = (pts[sel] - c) @ Rotation.from_rotvec([.020, .055, 0.]).as_matrix().T + c
    pts[sel, 1] -= 1.85
    pts[sel, 0] -= .06 * np.sign(c[0] - 5.)

tags = np.zeros(len(q), int)
def tag(name, n):
    tags[groups[name][q].mean(1) > .5] = n

tag('mouth_sock', 2)
tag('gums', 3)
tag('tongue', 3)
tag('teeth', 4)
tags[lip[q].mean(1) > .46] = 1
tag('eye_interiors', 5)
tag('eye_exteriors', 6)
tags[groups['eye_sockets'][q].mean(1) > .7] = 7
skin = groups['skin'][q].all(1)
tags[~skin & groups['eyes'][q].all(1) & (tags == 0)] = 5

pts[groups['lower_teeth_and_gums'], 1] -= 5.2
pts[groups['lower_teeth_and_gums'], 2] -= 2.1
pts[groups['upper_teeth_and_gums'], 1] -= .72

root = pts[(Y > 1558) & groups['skin_exterior'] & ~groups['ears']]
tri = q[skin]
edge = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 3]], tri[:, [3, 0]]]), axis=1)
ed, cnt = np.unique(edge, axis=0, return_counts=True)
idx = np.unique(ed[cnt == 1])
print('Lin model.npz ready | sections', np.bincount(tags), '| depth fit', round(float(np.median(solution['error'])), 3), '| root pts', len(root), flush=True)
np.savez_compressed(W / 'model.npz', v=pts, q=q, uv=uv, eyeuv=eyeuv, tags=tags, mask=skin_mask, pigment=pigment, root=root, idx=idx, orig=original, skin=skin)
