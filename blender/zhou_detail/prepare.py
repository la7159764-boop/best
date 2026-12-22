"""Build editable GNM v4 quad data and source-aligned UVs for Zhou (02 · 周同学, height 1645 mm)."""
from pathlib import Path
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image

HERE = Path(__file__).resolve().parent
CHEN_W = HERE.parents[1] / 'artifacts' / 'chen-detail'
W = HERE.parents[1] / 'artifacts' / 'zhou-detail'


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

# Align neck & clavicle cleanly into Zhou's white crew-neck T-shirt and open-front oatmeal cardigan (eye at 1512 mm).
X, Y, Z = pts.T
blend = smooth((1458 - Y) / 98) * smooth((90 - Z) / 20)
X -= (9 + (.16 * (1406 - Y))) * blend
Z -= blend * 4.5
neck = smooth((1436 - Y) / 62.) * smooth((100 - Z) / 37.)
X[:] = 5. + (X - 5.) * (1 - neck * .14)
Z[:] = Z + 5.5 * neck
fade = smooth((1384 - Y) / 52.)
outer_sh = smooth((np.abs(X - 5.) - 54.) / 26.)
X[:] = 5. + (X - 5.) * (1 - fade * (.20 + .24 * outer_sh))
front_chest = smooth((1382 - Y) / 55.) * smooth((Z + 8.) / 32.) * smooth((78. - np.abs(X - 5.)) / 24.)
tee_front_z = np.interp(Y, [1245., 1275., 1305., 1335., 1360., 1384.], [108., 102., 94., 82., 70., 58.])
target_z = np.minimum(Z + front_chest * 32., tee_front_z - 5.0)
Z[:] = np.where(front_chest > .01, Z * (1 - front_chest) + target_z * front_chest, Z * (1 - .14 * fade))

# Clean skin mask with automatic boundary hair-shadow & neutral-background suppression
ax = abs(original[:, 0])
cy = original[:, 1]
depth = original[:, 2]
skin_mask = smooth((depth - 45) / 46) * smooth((168 - np.abs(cy - 280)) / 32)
skin_mask *= smooth((362 - cy) / 20) * smooth((Y - 1376) / 24)
skin_mask *= smooth((65 - ax) / 15)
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
perimeter = (~lip) & (~socket) & (~inner) & ((Y < 1474) | (ax > 38.) | (Y > 1554))
hair_guard = smooth((lum - .38) / .18)
bg_guard = smooth(((sampled[:, 0] - sampled[:, 2]) - .08) / .10)
skin_mask = np.where(perimeter, skin_mask * hair_guard * bg_guard, skin_mask)
jaw_edge = smooth((1478 - Y) / 34.) * smooth((ax - 34.) / 22.)
skin_mask *= 1. - .88 * jaw_edge * smooth((.58 - lum) / .16)
skin_mask *= 1. - .95 * jaw_edge * smooth((.16 - (sampled[:, 0] - sampled[:, 2])) / .08)

cheek_sel = (skin_mask > 0.8) & (Y > 1450) & (Y < 1496) & (ax > 18) & (ax < 45)
if np.any(cheek_sel):
    srgb_med = np.median(sampled[cheek_sel], axis=0)
    lin_med = np.where(srgb_med <= .04045, srgb_med / 12.92, ((srgb_med + .055) / 1.055) ** 2.4)
else:
    lin_med = np.array([.565, .305, .218])
print('Zhou calibrated linear cheek tone:', lin_med.round(3), flush=True)

uv = np.clip(uv / [sx, sy], .0001, .9999)
uv[:, 1] = 1 - uv[:, 1]

t = np.clip((Y - 1336) / 175, 0, 1)
pigment = np.tile(lin_med, (len(pts), 1)) * (.935 + .065 * t[:, None])
pigment[groups['ears']] *= [1.01, .87, .84]
pigment[inner] = [.105, .018, .020]
pigment[socket] = [.31, .088, .076]
pigment[lip] = [.46, .132, .118]
groups['scalp'] = groups['skin_exterior'] & (Y > 1458) & ((original[:, 2] < 49) | (Y > 1600))
pigment[groups['scalp']] *= [.78, .75, .72]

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

root = pts[(Y > 1464) & groups['skin_exterior'] & ~groups['ears']]
tri = q[skin]
edge = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 3]], tri[:, [3, 0]]]), axis=1)
ed, cnt = np.unique(edge, axis=0, return_counts=True)
idx = np.unique(ed[cnt == 1])
print('Zhou model.npz ready | sections', np.bincount(tags), '| depth fit', round(float(np.median(solution['error'])), 3), '| root pts', len(root), flush=True)
np.savez_compressed(W / 'model.npz', v=pts, q=q, uv=uv, eyeuv=eyeuv, tags=tags, mask=skin_mask, pigment=pigment, root=root, idx=idx, orig=original, skin=skin)
