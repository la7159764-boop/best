"""GNM v4 + GLR edge local 3D head fit for Su (stu-freshman-explore, target height 1.628 m)."""
from pathlib import Path
import os, json
os.environ['OPENBLAS_NUM_THREADS'] = '3'
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.linalg import solve
import numpy as np

HERE = Path(__file__).resolve().parent
CHEN_W = HERE.parents[1] / 'artifacts' / 'chen-detail'
WORK = HERE.parents[1] / 'artifacts' / 'su-detail'

d = np.load(CHEN_W / 'gnm_head.npz')
l = np.load(WORK / 'glr-pred.npz')
x0 = d['template_vertex_positions'].astype(float) * 1000
groups = dict(zip(d['vertex_group_names'].tolist(), d['vertex_groups']))
ids = l['ids']
obs = l['xy'].astype(float)
sigma = l['sigma'].reshape(-1)
mask = (groups['skin_exterior'][ids] > .5) | (groups['eyes'][ids] > .5) | (groups['teeth'][ids] > .5)
mask &= x0[ids, 1] > 176
idx = ids[mask]
expected = obs[mask]
w = np.clip(2 / sigma[mask], .175, 1.64)
is_eye = groups['eyes'][idx] > .5
w[is_eye] *= .14
w[groups['teeth'][idx] > .5] *= .76
w[groups['ears'][idx] > .5] *= .44
x = x0[idx]
B = np.concatenate([d['vertex_identity_basis'], d['expression_basis']]).astype(float) * 1000
basis = B[:, idx].transpose(1, 2, 0)


def project(verts, pose, full=False):
    R = Rotation.from_rotvec(pose[:3]).as_matrix()
    xyz = (verts - [0, 300, 104]) @ R.T
    factor = pose[3] / (1 - xyz[:, 2:3] / pose[6])
    uv = xyz[:, :2] * [1, -1] * factor + pose[4:6]
    if full:
        return uv, xyz
    return uv


def refine():
    prior = np.r_[np.ones(253) * 4.8, np.ones(383) * 1.33]
    prior[-1] = 1e4
    cx_init = float(np.median(expected[:, 0]))
    cy_init = float(np.median(expected[:, 1]))
    pose = np.array([0., 0., 0., 2.25, cx_init, cy_init, 1120.])
    coeffs = np.zeros(len(prior))
    for i in range(21):
        Y = x + basis @ coeffs
        def loss(v):
            delta = (project(Y, v) - expected) * w[:, None]
            return np.r_[delta.ravel(), (v[6] - 1000) * .029, (v[3] - 2.194) * 42, v[0] * 41, v[2] * 32]
        pose = least_squares(
            loss, pose, max_nfev=28, loss='soft_l1', f_scale=max(4, 15 - i * 2),
            bounds=([-1, -1, -1, 0.8, 100, 100, 515], [1, 1, 1, 5.0, 1200, 1200, 2500])
        ).x
        uv, coords = project(Y, pose, True)
        R = Rotation.from_rotvec(pose[:3]).as_matrix()
        J = R @ basis
        scale = pose[3] / (1 - coords[:, 2:3] / pose[6])
        J = (J[:, :2] + J[:, 2:3] * (coords[:, :2] / (pose[6] - coords[:, 2:3]))[:, :, None]) * (scale * [1, -1])[:, :, None]
        weights = w * np.maximum(1, np.linalg.norm(uv - expected, axis=1) / max(2.5, 8 - i)) ** (-.47)
        a = (J * weights[:, None, None]).reshape(-1, len(prior))
        b = (weights[:, None] * (expected - uv)).ravel() + a @ coeffs
        lam = prior * max(.749, 1.518 - i * .204)
        coeffs = solve(a.T @ a + np.diag(lam ** 2), a.T @ b, assume_a='pos')

    error = np.linalg.norm(project(x + basis @ coeffs, pose) - expected, axis=1)
    print('Camera', pose.round(3), 'median residual', np.percentile(error, [25, 50, 80, 95]).round(3), 'N', len(idx), flush=True)
    verts = x0 + np.einsum('i,ijk->jk', coeffs, B)
    uv, world = project(verts, pose, True)
    print('identity norm', round(float(np.linalg.norm(coeffs[:253])), 3), 'expression norm', round(float(np.linalg.norm(coeffs[253:])), 3), flush=True)

    # Scale head cleanly to Su's 1.628 m stature (interpupillary ~63.2 mm, eye height ~1496 mm).
    pupils = np.array([verts[(groups[side] > .5) & (groups['pupils'] > .5)].mean(0) for side in ['right_eye', 'left_eye']])
    target_scale = 63.2 / np.linalg.norm(pupils[1] - pupils[0])
    print('Scale', round(float(target_scale), 4), 'pupils', pupils.round(2), flush=True)
    # Straighten slight source head pitch/roll into clean upright standing pose
    unproject = Rotation.from_rotvec(pose[:3] * [.55, .60, .75]).as_matrix()
    world = (verts - pupils.mean(0)) @ unproject.T * target_scale + [5., 1496., 108.]
    print('bounds', world.min(0).round(1), world.max(0).round(1), flush=True)
    for g in ['eyes', 'irises', 'pupils', 'scleras', 'ears', 'lower_lip', 'upper_lip', 'teeth', 'skin', 'chin_region']:
        sel = groups[g] > .5
        print(g, world[sel].min(0).round(1), world[sel].max(0).round(1), flush=True)
    np.savez_compressed(WORK / 'solution.npz', world=world, uv=uv, verts=verts, coeffs=coeffs, pose=pose, observed=obs, ids=ids, sigma=sigma, error=error)
    np.savez_compressed(HERE / 'su_gnm_fit.npz', coeffs=coeffs, pose=pose)
    (WORK / 'residual.json').write_text(json.dumps({
        'observations': len(obs), 'fit_points': len(idx),
        'median_reprojection_error_px': float(np.median(error))
    }, indent=2))


if __name__ == '__main__':
    refine()
