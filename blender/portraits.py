"""Parametric campus portraits for Blender 5.3. See portraits.md for build instructions."""
from collections import namedtuple
from math import pi
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'public' / 'portraits'
SOURCE = ROOT / 'blender' / 'portraits'
# Model coordinates in mm, in the same x / height / forward frame as white-person.json.
Profile = namedtuple('Profile', 'style hair coat cloth trim skin glasses width smile yaw')
PROFILES = {
    'stu-research-eng': Profile('wave', '242133', 'hood', '2660af', 'ffcc61', 'ffcca8', 'ink', 1, 12, -12),
    'stu-postgrad-intern': Profile('pony', '472e32', 'stripe', 'fff2d9', 'cb484a', 'ffcfb0', '', .97, 16, 14),
    'stu-cross-ai': Profile('split', '382831', 'jacket', '20887c', 'ffe5b3', 'f4b38e', '', .95, 10, -17),
    'stu-freshman-explore': Profile('bob', '2a2235', 'hood', 'e79434', 'fff7dc', 'ffd0b0', '', 1.02, 17, -9),
    'stu-job-sprint': Profile('crop', '221e29', 'stripe', '293456', '8bd7f8', 'e8a379', 'wire', 1.03, 9, 11),
    'stu-paper-start': Profile('knot', '543233', 'jacket', '9675bd', 'fff2cb', 'ffbb9c', 'gold', .94, 14, 17),
    'teacher-research': Profile('part', '474353', 'suit', '363d60', 'beb2ff', 'efb48e', 'square', .97, 8, 14),
    'teacher-engineering': Profile('quiff', '201e28', 'jacket', '285656', '57cfbf', 'f3b289', 'ink', 1.01, 11, -14),
    'teacher-postgrad': Profile('lob', '553431', 'suit', 'ffe5ba', 'e47933', 'ffcca4', 'wire', .94, 15, -15),
    'teacher-career': Profile('wave', '392830', 'suit', '562d43', 'ff957a', 'edaf88', '', .97, 13, 11),
    'T01_positioning': Profile('split', '232437', 'suit', '29528b', 'a1dafa', 'fbc9aa', 'wire', .98, 10, 16),
    'T02_recommendation': Profile('knot', '332535', 'suit', '904334', 'ffce6d', 'ffc5a1', '', .96, 14, -10),
    'T03_exam': Profile('crop', '433643', 'jacket', '58497d', 'c6b7ed', 'e9a87e', 'square', 1.03, 9, -12),
    'T04_cross': Profile('bob', '252632', 'suit', '14657c', '8debdc', 'f2b799', 'gold', 1.01, 13, 10),
    'T05_research': Profile('quiff', '666172', 'suit', '383763', 'd8b77a', 'eab58b', 'gold', 1, 7, -15),
    'T06_interview': Profile('pony', '663b34', 'suit', '9e405d', 'ffd6cf', 'ffd2ad', '', .94, 17, 12),
    'T07_advisor': Profile('part', '252731', 'suit', '245759', '71e0c1', 'f6bd92', 'ink', 1.01, 11, 13),
    'T08_phd': Profile('wave', '39303c', 'jacket', '484785', 'e6e4ff', 'fbc8a0', 'wire', .93, 10, -17),
    'T09_career': Profile('crop', '292537', 'suit', '363e54', 'e75e6b', 'd9966e', '', .99, 12, 10),
    'T10_wellbeing': Profile('lob', '462938', 'stripe', 'dbf4db', '299474', 'ffd3b4', 'gold', 1, 16, -14),
    'AcademicPositioningAgent': Profile('bob', '30283b', 'suit', '385786', '90d5fa', 'ffcdab', '', .94, 11, -16),
    'PathwayStrategyAgent': Profile('quiff', '442f31', 'suit', '684336', 'ebae57', 'f0b38b', 'square', 1.02, 13, 15),
    'CompetencyCoachingAgent': Profile('split', '232336', 'jacket', '423e81', '9ba5ff', 'eeb58d', 'ink', .99, 12, -11),
    'TopicSupervisorAgent': Profile('knot', '2d2531', 'suit', '286858', '8be1ba', 'f9c2a2', 'wire', .96, 11, 12),
    'STU0-01': Profile('part', '39303b', 'stripe', '418ead', 'ffdc89', 'edb48b', '', .98, 11, 12),
    'STU0-02': Profile('lob', '3a2431', 'hood', 'fcad94', 'e44150', 'ffcfb0', 'gold', .96, 15, -11),
    'STU0-03': Profile('crop', '352733', 'jacket', '394888', 'f8b759', 'eeb088', 'ink', 1, 14, -14),
    'STU0-04': Profile('pony', '282335', 'hood', '138780', 'e7ead4', 'fec299', 'wire', 1, 12, 17),
    'STU0-05': Profile('wave', '482e2b', 'jacket', 'b34e3e', '8f321d', 'edaa7d', '', .97, 9, 9),
    'STU0-06': Profile('knot', '2b1d23', 'stripe', '305794', 'facfad', 'ffcfb7', '', .97, 14, -15),
    'STU1-01': Profile('bob', '553535', 'jacket', 'c95172', 'ffc243', 'ffbea2', 'wire', .97, 15, 14),
    'STU1-02': Profile('split', '211e2a', 'hood', '7950a6', 'f6e8da', 'f5b089', 'square', 1, 14, -12),
    'TCH0-01': Profile('split', '463234', 'suit', '345653', 'ffcb7a', 'e5aa83', '', 1, 12, -15),
    'TCH1-01': Profile('lob', '231f2f', 'suit', '6e4777', 'e4c5ff', 'fac6a3', '', .97, 13, 13),
    'TCH2-01': Profile('part', '656671', 'jacket', '643e3c', 'fbbb85', 'e1a984', 'wire', 1.04, 10, -14),
    'TCH3-01': Profile('quiff', '302638', 'stripe', '34436d', '94bddf', 'fbba9b', '', 1, 9, 16),
    'TCH3-02': Profile('pony', '38252b', 'suit', '337584', 'b1f0eb', 'f8c5a5', 'ink', .94, 12, -11),
}


def rgb(code):
    if not isinstance(code, str):
        return np.asarray(code)
    v = np.array(list(bytes.fromhex(code))) / 255.
    return np.where(v > .04045, ((v + .055) / 1.055) ** 2.4, v / 12.92)


def mix(a, b, t):
    return rgb(a) + (rgb(b) - rgb(a)) * np.asarray(t)[..., None]


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def spline(points, samples):
    """Cubic sections interpolating the control rings, including radii."""
    p = np.array(points, float)
    x = np.linspace(0, len(p) - 1, samples)
    i = np.minimum(x.astype(int), len(p) - 2)
    t = (x - i)[:, None]
    a, b, c, d = [p[np.clip(i + j, 0, len(p) - 1)] for j in (-1, 0, 1, 2)]
    return b + .5 * t * (c - a + t * (2*a - 5*b + 4*c - d + t * (3*(b-c) - a + d)))


class Sculpture:
    """One vertex-colored mesh and one material per seat, including small features."""
    def __init__(self):
        self.positions = []
        self.faces = []
        self.colors = []
        self.groups = {}
        self.bone = 'head'
        self.size = 0

    def surface(self, x, y, z, color, closed=True, reverse=False):
        vertices = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
        rows, cols, _ = vertices.shape
        ids = np.arange(self.size, self.size + rows*cols).reshape(rows, cols)
        right = np.roll(ids, -1, axis=1)
        quads = np.stack([ids[:-1], right[:-1], right[1:], ids[1:]], axis=-1)
        if not closed:
            quads = quads[:, :-1]
        if reverse:
            quads = quads[:, :, ::-1]
        self.faces.append(quads.reshape(-1, 4))
        self.positions.append(vertices.reshape(-1, 3))
        self.colors.append(np.broadcast_to(rgb(color), vertices.shape).reshape(-1, 3))
        self.groups.setdefault(self.bone, []).append(ids.ravel())
        self.size += rows * cols

    def oval(self, center, radii, color, tilt=0, yaw=0, n=32, rings=18):
        a = np.arange(n) * (2*pi/n)
        b = np.linspace(-1.5707, 1.5707, rings)[:, None]
        x = radii[0] * np.cos(b) * np.sin(a)
        y = radii[1] * np.sin(b)
        z = radii[2] * np.cos(b) * np.cos(a)
        x, y = x*np.cos(tilt)-y*np.sin(tilt), x*np.sin(tilt)+y*np.cos(tilt)
        x, z = x*np.cos(yaw)+z*np.sin(yaw), z*np.cos(yaw)-x*np.sin(yaw)
        self.surface(x+center[0], y+center[1], z+center[2], color)

    def lathe(self, rings, color, samples=32, n=64):
        # height, half width, half depth, forward offset
        y, rx, rz, z = spline(rings, samples).T[:, :, None]
        a = np.arange(n) * (2*pi/n)
        self.surface(rx*np.sin(a), y, rz*np.cos(a)+z, color)

    def tube(self, path, color, n=12, samples=24, normal=(0, 0, 1), flat=1):
        """Sweep a variable ellipse along a curve. Keep its narrow axis facing normal."""
        curve = spline(path, samples)
        center = curve[:, :3]
        tangent = unit(np.gradient(center, axis=0))
        u = unit(np.cross(normal, tangent))
        v = np.cross(tangent, u)
        a = np.arange(n) * (2*pi/n)
        offsets = (u[:, None] * np.cos(a)[:, None] + flat*v[:, None] * np.sin(a)[:, None])
        points = center[:, None] + np.maximum(.01, curve[:, 3:4, None]) * offsets
        self.surface(*points.transpose(2, 0, 1), color)

    def finish(self, name, arm):
        xyz = np.concatenate(self.positions)
        faces = np.concatenate(self.faces).astype(np.int32)
        mesh = bpy.data.meshes.new(name)
        mesh.vertices.add(len(xyz))
        coords = (xyz[:, [0, 2, 1]] * [.001, -.001, .001]).astype(np.float32)
        mesh.vertices.foreach_set('co', coords.ravel())
        mesh.loops.add(faces.size)
        mesh.loops.foreach_set('vertex_index', faces.ravel())
        mesh.polygons.add(len(faces))
        mesh.polygons.foreach_set('loop_start', np.arange(0, faces.size, 4, dtype=np.int32))
        mesh.polygons.foreach_set('use_smooth', np.ones(len(faces), bool))
        paint = mesh.color_attributes.new(name='Pigment', type='BYTE_COLOR', domain='POINT')
        rgba = np.ones((len(xyz), 4), dtype=np.float32)
        rgba[:, :3] = np.concatenate(self.colors)
        paint.data.foreach_set('color', rgba.ravel())
        mesh.update()
        avatar = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(avatar)
        for bone in arm.data.bones:
            group = avatar.vertex_groups.new(name=bone.name)
            if bone.name in self.groups:
                group.add(np.concatenate(self.groups[bone.name]).tolist(), 1., 'REPLACE')
        avatar.parent = arm
        avatar.modifiers.new('Seat rig', 'ARMATURE').object = arm
        return avatar


def sculpt_face(m, p, key):
    # A single continuous head with tapered jaw, orbital recesses, cheekbones and nasal bridge.
    w = 123*p.width
    young = key.startswith(('stu-', 'STU'))
    long_hair = p.style in ('lob', 'bob', 'knot', 'pony')
    h, cy = 135, 1156
    a = np.arange(128) * (2*pi/128)
    t = np.linspace(-1.5707, 1.5707, 90)[:, None]
    y = h*np.sin(t)
    taper = .058 if young or long_hair else .036
    jaw = 1 - taper + taper*np.tanh((y+72)/34)
    x = w*np.cos(t)*np.sin(a)*jaw
    z = 116*np.cos(t)*np.cos(a)
    front = np.maximum(0, np.cos(a))
    def spot(dx, dy, sx, sy):
        return np.exp(-((np.abs(x)-dx)/sx)**2 - ((y-dy)/sy)**2)*front
    z += (spot(60, -42, 38, 25)*6 - spot(48, -14, 27, 18)*5 +
          spot(0, -25, 11, 33)*8 + spot(0, -43, 14, 11)*14 +
          spot(0, -70, 46, 25)*7 + spot(0, -105, 32, 25)*10)
    color = mix(p.skin, 'fd6955', spot(65, -46, 27, 15)*.53 + spot(0, -45, 19, 13)*.37)
    color = mix(color, 'be6051', spot(48, -9, 29, 18)*.35)
    if key in ('T03_exam', 'teacher-engineering', 'TCH2-01', 'PathwayStrategyAgent'):
        beard = np.clip((-y-102+.008*x*x)/10, 0, 1)*front**.25
        color = mix(color, p.hair, beard*.72)
    if key in ('STU0-04', 'stu-freshman-explore', 'STU0-05', 'stu-research-eng'):
        for xx, yy in [(54, -53), (63, -48), (71, -53)]:
            color = mix(color, 'a95537', spot(xx, yy, 3.4, 2.9)*.85)
    m.surface(x, y+cy, z, color)
    eye_y = 1140
    eye_x = 46*p.width
    size = 1.05 if young else .92
    for s in [-1, 1]:
        m.oval((s*w*.97, 1129, 0), (19, 27, 17), mix(p.skin, 'e58167', .29), -.18*s)
        m.oval((s*w*1.015, 1130, 11), (10, 17, 7), 'ec987a', -.15*s)
        if long_hair:
            m.oval((s*w, 1107, 15), (5, 6, 5), 'fff2bf', n=16, rings=10)
        # Recessed whites, two-tone irises, inset pupils and paired catchlights.
        xc = s*eye_x
        m.oval((xc, eye_y, 102), (23*size, 16*size, 10), 'fff9f1', .065*s, .33*s, 44, 22)
        m.oval((xc-s*1.5, eye_y+1, 109), (14*size, 15*size, 5), '321f27', yaw=.29*s)
        m.oval((xc-s*1.7, eye_y, 111), (12*size, 13*size, 4), '794536', yaw=.29*s)
        m.oval((xc-s*1.9, eye_y+2, 113), (9*size, 10.6*size, 3), '211823', yaw=.29*s)
        m.oval((xc-5, eye_y+7, 116), (3.6, 3.6, 2.1), 'ffffff', n=20, rings=12)
        m.oval((xc+3, eye_y-5, 115), (1.6, 1.6, 1.3), 'ffdfaa', n=14, rings=8)
        m.tube([(s*(eye_x+dx), eye_y+dy*size, dz, r) for dx, dy, dz, r in [
            (-21, 1, 110, .2), (-13, 11, 109, 1.6), (0, 15, 105, 2.3),
            (14, 12, 99, 2.7), (22, 5, 94, 2.1), (27 if long_hair else 23, 7, 91, .1)]], '321e26')
        brow = 4 if long_hair else (5.1 if young else 6.8)
        lift = 2*s if p.smile >= 12 else -s
        m.tube([(s*dx*p.width, dy+lift, dz, r) for dx, dy, dz, r in [
            (20, 1177, 113, .3), (29, 1181, 112, brow*.8), (46, 1184, 106, brow),
            (60, 1182, 99, brow*.78), (78, 1173, 86, .15)]], p.hair, flat=.62)
        m.oval((s*6, 1107, 119), (2.3, 1.25, 1.4), 'b9604b', n=16, rings=10)
    smile = [(i*34, 1083+p.smile*i*i, 106-1.8*i*i, 2.6*(1-i**4)+.24) for i in np.linspace(-1, 1, 9)]
    m.tube(smile, '873434' if long_hair else '813c35', samples=36)
    m.tube([(-16, 1080, 104, .2), (0, 1078, 104, 2.2), (16, 1080, 104, .2)], 'e98470')
    if key in ('TCH2-01', 'T05_research', 'teacher-research', 'T09_career'):
        for s in (-1, 1):
            m.tube([(0, 1099, 117, 2), (s*12, 1099, 115, 6), (s*25, 1098, 111, 5),
                    (s*37, 1095, 105, .2)], p.hair, flat=.66)
        m.tube([(-23, 1060, 85, .2), (0, 1057, 89, 7), (23, 1060, 85, .2)], p.hair)
    if p.glasses:
        frame = dict(gold='c28743', ink='241f31', wire='624139', square='342c39')[p.glasses]
        thick = 3 if p.glasses in ('square', 'ink') else 1.9
        power = .6 if p.glasses == 'square' else .92
        def rounded(v):
            return np.sign(v) * np.abs(v)**power
        for s in [-1, 1]:
            rim = [(s*(49+37*rounded(np.cos(u))), eye_y+31*rounded(np.sin(u)),
                    127-7*rounded(np.cos(u)), thick) for u in np.linspace(0, 2*pi, 33)]
            m.tube(rim, frame, samples=88)
            m.tube([(86*s, 1145, 120, thick), (105*s, 1147, 112, thick), (124*s, 1150, 24, thick),
                    (124*s, 1145, 0, thick)], frame, normal=(0, 1, 0))
            m.oval((s*85, 1147, 122), (2.5, 2.5, 2), 'ffd68d', n=12, rings=8)
        m.tube([(-13, 1143, 134, thick), (0, 1149, 136, thick), (13, 1143, 134, thick)], frame)

def style_hair(m, p):
    hair = rgb(p.hair)
    highlight = mix(hair, 'd58e79', .112 if p.style != 'quiff' else .08)
    w = 123*p.width
    # Scalp with a graded hairline, temples and nape.
    a = np.arange(112) * (2*pi/112)
    low = -.075 + .52*np.tanh(3.6*(np.cos(a)-.4))
    t = np.linspace(0, 1, 48)[:, None]
    b = low + (pi/2-.0001-low)*t
    radius = 1.074 + .013*np.cos(19*a + 1.3*t)
    m.surface(w*np.cos(b)*np.sin(a)*radius, 1157+145*np.sin(b),
              120*np.cos(b)*np.cos(a)*radius - 4, mix(hair, highlight, t*.46))

    def lock(path, idx, flat=.6, normal=(0, 0, 1)):
        tone = mix(hair, highlight, (.06, .32, .17, .5)[idx % 4])
        m.tube(path, tone, 22, 38, normal, flat)
        # A fine ridge follows the curve along the light-facing side of each lock.
        ridge = [(x+normal[0]*r*flat, y+normal[1]*r*flat, z+normal[2]*r*flat,
                  .06 if i in (0, len(path)-1) else 1.42) for i, (x, y, z, r) in enumerate(path)]
        m.tube(ridge, mix(tone, highlight, .32), n=8, samples=26, normal=normal)

    if p.style in ('bob', 'lob'):
        length = 107 if p.style == 'bob' else 180
        for i, angle in enumerate(np.linspace(1.04, 2*pi-1.04, 21)):
            u, v = np.sin(angle), np.cos(angle)
            end = 1153-length+8*np.sin(3*i)
            lock([(u*67, 1269, v*68, 30), (u*112, 1231, v*106, 34),
                  (u*126, 1158, v*119, 29), (u*132, end+38, v*128, 26),
                  (u*117, end, v*113, 14), (u*103, end-9, v*106, .18)], i, .68, (u, 0, v))
    else:
        for s in [-1, 1]:
            lock([(s*w*.7, 1242, 41, 23), (s*w*.92, 1208, 56, 23),
                  (s*w*.94, 1160, 45, 13), (s*w*.95, 1130, 34, .14)], 2)
    if p.style in ('knot', 'pony'):
        m.oval((0, 1278, -82), (52, 39, 43), p.trim)
        if p.style == 'knot':
            m.oval((0, 1311, -87), (70, 55, 56), hair, n=56, rings=32)
            for i in range(11):
                u = i*2*pi/11
                lock([(0, 1284, -80, 14), (62*np.cos(u), 1301, -87+49*np.sin(u), 18),
                      (50*np.cos(u+.5), 1340, -87+39*np.sin(u+.5), 19),
                      (0, 1363, -87, 8)], i, .7, (np.cos(u), 0, np.sin(u)))
        else:
            for i, u in enumerate(np.linspace(-1, 1, 9)):
                bend = 32*u*u + 7*np.sin(5*i)
                lock([(u*29, 1276, -87, 15), (u*53, 1283, -140, 21),
                      (u*52+32, 1214, -165+20*u*u, 25), (u*44+85, 1104, -142, 24),
                      (u*38+112, 1038+bend, -109, 17), (u*32+139, 1013+bend, -82, .2)], i)
    if p.style == 'crop':
        for i in range(10):
            x = i*22-99
            y = 1265-abs(x)*.41
            z = 98-.003*x*x
            lock([(x*.76-22, y-16, z, 1), (x*.87-9, y+14, z-13, 17),
                  (x, y+33, z-57, 22), (x, y+44, z-94, 1)], i, .8, (0, .74, .67))
    elif p.style in ('bob', 'pony', 'wave'):
        for i in range(8):
            x = 28*i - 98
            tip = [11, 4, 21, 6, 23, 17, 13, 0][i] if p.style == 'wave' else [3, 12, 13, 17, 15, 11, 9, -1][i]
            tip += 1192 + (13 if p.style == 'pony' else 0)
            z = 116 - .0046*x*x
            lean = 29 if p.style == 'wave' else -10
            lock([(x*.51-lean, 1284, 12, 21), (x*.78-lean*.64, 1285-abs(x)*.26, z*.61, 27),
                  (x-lean*.5, 1255-abs(x)*.18, z, 22), (x, tip+16, z+8, 12),
                  (x+lean*.54, tip, z+3, .18)], i)
    else:
        part = {'split': -9, 'lob': 32, 'quiff': -56, 'knot': 15, 'part': 51}[p.style]
        for s in [-1, 1]:
            high = 15 if p.style == 'quiff' else 0
            span = w-s*part
            for i in range(5):
                start = 1255+high+i*9
                lock([(part, start, 71-12*i, 12), (part+s*span*.38, start+high*.35, 103-12*i, 23),
                      (part+s*span*.78, start-25, 93-i*9, 23),
                      (s*w*.94, 1199+12*i, 60-i*10, 15),
                      (s*w*.98, 1163+13*i, 34-i*12, .18)], i)
    if p.style == 'bob' and p.coat != 'suit':
        for j in range(2):
            m.tube([(76, 1219+j*11, 85, 1), (79, 1220+j*11, 98, 3.5),
                    (109, 1233+j*11, 87, 3.5), (112, 1234+j*11, 64, 1)], p.trim)


def accessories(m, p, key):
    """Small identifying details on the same mesh as their supporting garment."""
    metal = 'f1cb88'
    if key in ('stu-cross-ai', 'STU0-03'):
        # Padded headphones resting around the neck.
        m.tube([(96*np.sin(a), 987+14*np.cos(a), 100*np.cos(a)-7, 11)
                for a in np.linspace(.72, 2*pi-.72, 21)], '232638', n=16, samples=56, normal=(0, 1, 0))
        for s in [-1, 1]:
            m.oval((s*84, 969, 74), (24, 46, 36), '232332', tilt=-.3*s, yaw=-s*.67)
            m.oval((s*98, 966, 94), (16, 42, 33), '40455d', tilt=-.3*s, yaw=-s*.67)
            m.oval((s*109, 966, 105), (7, 32, 25), p.trim, tilt=-.3*s, yaw=-s*.67)
    elif key in ('teacher-postgrad', 'TCH1-01', 'T06_interview', 'T04_cross'):
        # Silk neckerchief, folded knot and offset ends.
        m.tube([(60*np.sin(a), 986-17*np.cos(a), 75*np.cos(a)+3, 18)
                for a in np.linspace(-pi, pi, 24)], p.trim, 18, 48, (0, 1, 0))
        for s in [-1, 1]:
            m.tube([(14, 963, 111, 8), (15+s*14, 944, 116, 15),
                    (12+s*20, 915+s*9, 114, 9), (15+s*21, 903+s*9, 110, .2)], p.trim, flat=.31)
        m.oval((14, 966, 106), (18, 13, 12), mix(p.trim, metal, .27), tilt=-.3)
    elif key in ('TopicSupervisorAgent', 'AcademicPositioningAgent', 'TCH3-02', 'T02_recommendation'):
        chain = [(-55, 996, 59, 2), (-40, 968, 107, 2), (0, 943, 110, 2),
                 (40, 968, 107, 2), (55, 996, 59, 2)]
        m.tube(chain, metal)
        m.oval((0, 935, 110), (8, 11, 4), metal)
        m.oval((0, 935, 113), (5, 8, 2), p.trim)
    elif key in ('stu-paper-start', 'STU1-01', 'STU0-05', 'CompetencyCoachingAgent'):
        for s in [-1, 1]:
            m.tube([(s*50, 1000, 55, 5), (s*53, 975, 94, 5), (s*23, 886, 111, 5),
                    (s*2, 828, 110, 5)], p.trim, flat=.5)
        m.oval((0, 812, 114), (24, 31, 4), p.trim)
        m.oval((0, 812, 118), (20, 27, 3), 'fbf6e7')
        m.oval((0, 820, 121), (10, 10, 2), p.cloth)
    elif key in ('T05_research', 'TCH0-01'):
        for s in [-1, 1]:
            m.oval((s*18, 965, 108), (20, 14, 7), p.trim, tilt=.18*s)
        m.oval((0, 965, 114), (10, 10, 6), mix(p.trim, '443233', .33))


def outfit(m, p, key):
    m.bone = 'neck'
    m.lathe([(924, 43, 44, -11), (988, 47, 42, -6), (1043, 44, 42, -1), (1090, 51, 51, 1)],
            mix(p.skin, '934234', np.linspace(.07, .45, 14)[:, None]), 14)
    m.bone = 'chest'
    fabric = rgb(p.cloth)
    seam = mix(p.cloth, 'ffffff', .085)
    m.lathe([(466, 1, 1, -35), (486, 140, 104, -32), (555, 171, 115, -30),
             (645, 158, 108, -30), (758, 166, 110, -28), (874, 183, 119, -20),
             (933, 195, 111, -19), (961, 161, 96, -18), (986, 89, 74, -12),
             (991, 48, 42, -7), (980, 10, 10, -7)], fabric, 56, 84)
    if p.coat == 'hood':
        m.tube([(72*np.sin(a), 987-29*np.cos(a), 80*np.cos(a)-10, 34+10*np.sin(a)**2)
                for a in np.linspace(-pi, pi, 33)], seam, 24, 80, (0, 1, 0))
        for s in [-1, 1]:
            m.oval((s*38, 962, 96), (8, 8, 4), 'edce8b')
            m.tube([(s*38, 963, 97, 4), (s*43, 934, 104, 4), (s*39, 881+s*14, 101, 4)], 'fff7ea')
            m.oval((s*39, 876+s*14, 101), (4.3, 9, 4.3), p.trim)
    elif p.coat == 'stripe':
        m.lathe([(973, 89, 78, -10), (982, 87, 76, -10), (1007, 63, 57, -8),
                 (1009, 48, 44, -8), (995, 35, 35, -8)], p.trim, 16)
        for j in range(2):
            m.lathe([(908-36*j, 193, 118+j*2, -18), (921-36*j, 195, 117+j*2, -18)], p.trim, 3)
    else:
        # Shirt and folded lapels follow the changing radius of the jacket.
        m.oval((0, 914, 69), (76, 96, 36), 'fff6e8', n=48, rings=28)
        m.lathe([(964, 72, 64, -8), (1009, 57, 53, -7), (1007, 38, 34, -7)], 'fff6e8', 16)
        if (p.coat == 'suit' and p.style not in ('bob', 'knot', 'pony', 'lob')
                and key not in ('T05_research', 'TCH0-01')):
            m.tube([(0, 978, 102, 10), (0, 974, 105, 16), (0, 959, 109, 11),
                    (0, 956, 109, 5)], p.trim, flat=.65)
            m.tube([(0, 959, 106, 7), (0, 886, 109, 17), (0, 846, 99, 10)], p.trim, flat=.37)
        elif p.coat == 'jacket':
            for y in [950, 918, 886]:
                m.oval((0, y, 106), (4, 4, 2.2), mix(p.cloth, 'ffffff', .35), n=16, rings=10)
        for s in [-1, 1]:
            m.tube([(s*42, 1005, 36, 12), (s*48, 992, 72, 17),
                    (s*37, 966, 97, 22), (s*27, 935, 109, .2)], 'fffdf6', flat=.26)
            m.tube([(s*62, 1002, 20, 14), (s*80, 971, 73, 26),
                    (s*68, 939, 94, 25), (s*30, 854, 104, 25),
                    (s*6, 774, 87, .25)], seam, flat=.33)
            m.tube([(s*108, 949, 78, .2), (s*91, 917, 89, 22),
                    (s*65, 875, 98, 23), (s*9, 766, 88, .2)], mix(fabric, seam, .58), flat=.36)
        m.oval((106, 921, 96), (9, 9, 4), 'fbd987')
        m.oval((106, 921, 99), (5, 5, 3), p.trim)
    accessories(m, p, key)
    for s, suffix in [(1, '_L'), (-1, '_R')]:
        m.bone = 'arm'+suffix
        m.tube([(s*123, 967, -6, 8), (s*175, 910, -2, 68), (s*217, 840, 42, 59),
                (s*246, 794, 87, 54), (s*251, 765, 110, 39), (s*256, 754, 121, .1)],
               fabric, 36, 30)
        m.bone = 'forearm'+suffix
        m.tube([(s*251, 788, 47, 1), (s*247, 789, 92, 54), (s*220, 801, 184, 53),
                (s*187, 811, 282, 40), (s*184, 813, 292, 32)], fabric, 36, 28, (0, 1, 0))
        m.tube([(s*192, 811, 267, 42), (s*181, 814, 298, 39), (s*179, 814, 300, 15)],
               seam, 32, 8, (0, 1, 0))
        m.bone = 'hand'+suffix
        m.oval((s*164, 814, 338), (41, 28, 61), p.skin, yaw=-s*.26)
        for f in range(4):
            x = s*(127+18*f)
            m.oval((x, 810, 389-4*abs(f-1)), (11, 14, 33-4*abs(f-1)), p.skin, yaw=-s*.2, n=22, rings=14)
        m.oval((s*124, 818, 347), (15, 19, 36), p.skin, yaw=-s*.67)
        trouser = '283346'
        m.bone = 'thigh'+suffix
        m.tube([(s*92, 531, -96, 2), (s*90, 528, -26, 84), (s*95, 490, 145, 76),
                (s*101, 462, 241, 70), (s*107, 450, 293, .5)], trouser, 32, 28, (0, 1, 0))
        m.bone = 'shin'+suffix
        m.tube([(s*101, 497, 229, .5), (s*102, 443, 240, 68), (s*100, 300, 245, 61),
                (s*100, 116, 249, 52), (s*100, 105, 250, 26)], trouser, 32, 26)
        m.bone = 'foot'+suffix
        m.oval((s*100, 90, 258), (57, 73, 64), '303847')
        m.oval((s*100, 55, 330), (65, 50, 121), '303847')
        m.oval((s*100, 24, 330), (65, 20, 122), 'e9e0ce')


def studio(scene):
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 24
    scene.cycles.max_bounces = 4
    scene.cycles.use_denoising = True
    prefs = bpy.context.preferences.addons['cycles'].preferences
    if 'OPTIX' in [v[0] for v in prefs.get_device_types(bpy.context)]:
        prefs.compute_device_type = 'OPTIX'
        prefs.refresh_devices()
        if any(device.type == 'OPTIX' for device in prefs.devices):
            scene.cycles.device = 'GPU'
            for device in prefs.devices:
                device.use = device.type == 'OPTIX'
    scene.render.resolution_x = scene.render.resolution_y = 640
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'WEBP'
    scene.render.image_settings.quality = 93
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.film_transparent = False
    scene.view_settings.view_transform = 'Khronos PBR Neutral'
    scene.world = bpy.data.worlds.new('Softbox')
    scene.world.color = (.42, .42, .49)
    target = Vector((0, 0, 1.12))

    def aim(obj, loc):
        obj.location = loc
        obj.rotation_euler = (target-obj.location).to_track_quat('-Z', 'Y').to_euler()
        scene.collection.objects.link(obj)

    for name, xyz, watts, size, tint in [
        ('Key', (-.58, -.68, 1.87), 16, .68, (1, .89, .8)),
        ('Fill', (.65, -.76, 1.33), 7, .78, (.8, .88, 1)),
        ('Rim', (.44, .5, 1.82), 28, .53, (1, .84, .68)),
    ]:
        lamp = bpy.data.lights.new(name, 'AREA')
        lamp.energy, lamp.shape, lamp.size, lamp.color = watts, 'DISK', size, tint
        aim(bpy.data.objects.new(name, lamp), xyz)
    camera = bpy.data.cameras.new('Portrait')
    camera.type = 'ORTHO'
    camera.ortho_scale = .444
    obj = bpy.data.objects.new('Portrait', camera)
    aim(obj, (0, -1.3, 1.225))
    scene.camera = obj

    # A gently graded cyclorama, kept out of the exported model.
    bpy.ops.mesh.primitive_plane_add(size=.75, location=(0, .38, 1.09), rotation=(pi/2, 0, 0))
    backdrop = bpy.context.object
    bg = bpy.data.materials.new('Studio paper')
    bg.use_nodes = True
    backdrop.data.materials.append(bg)
    backdrop.visible_shadow = False
    backdrop.visible_diffuse = False
    tree = bg.node_tree
    pos = tree.nodes.new('ShaderNodeTexCoord')
    split = tree.nodes.new('ShaderNodeSeparateXYZ')
    ramp = tree.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = .18
    ramp.color_ramp.elements[1].position = .85
    light = tree.nodes.new('ShaderNodeEmission')
    tree.links.new(pos.outputs['Generated'], split.inputs[0])
    tree.links.new(split.outputs['Y'], ramp.inputs[0])
    tree.links.new(ramp.outputs[0], light.inputs[0])
    tree.links.new(light.outputs[0], tree.nodes.get('Material Output').inputs[0])
    return ramp.color_ramp.elements


def build(key):
    p = PROFILES[key]
    bpy.ops.wm.open_mainfile(filepath=str(ROOT/'blender'/'white-person.blend'), load_ui=False)
    scene = bpy.context.scene
    arm = next(o for o in scene.objects if o.type == 'ARMATURE')
    for o in list(scene.objects):
        if o != arm:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.orphans_purge(do_recursive=True)
    arm.name = 'Portrait Rig'
    m = Sculpture()
    sculpt_face(m, p, key)
    style_hair(m, p)
    outfit(m, p, key)
    avatar = m.finish(key, arm)
    mat = bpy.data.materials.new('Satin clay')
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Roughness'].default_value = .62
    pigment = mat.node_tree.nodes.new('ShaderNodeVertexColor')
    pigment.layer_name = 'Pigment'
    mat.node_tree.links.new(pigment.outputs['Color'], shader.inputs['Base Color'])
    avatar.data.materials.append(mat)
    gradient = studio(scene)
    gradient[0].color = (*mix('fff6e9', p.trim, .16), 1.)
    gradient[1].color = (*mix('e5eeff', p.cloth, .43), 1.)
    bpy.ops.object.select_all(action='DESELECT')
    arm.select_set(True)
    avatar.select_set(True)
    bpy.context.view_layer.objects.active = avatar
    bpy.ops.export_scene.gltf(
        filepath=str(OUT/f'{key}.glb'), export_format='GLB', use_selection=True,
        export_vertex_color='ACTIVE', export_skins=True, export_animations=False,
        export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=6,
        export_draco_position_quantization=14, export_draco_normal_quantization=11)
    arm.rotation_euler.z = np.radians(p.yaw)
    scene.camera.data.ortho_scale = .5 if p.style == 'knot' else .454
    scene.camera.location.z += {'knot': .035, 'quiff': .018, 'pony': .01}.get(p.style, 0)
    scene.render.filepath = f'//../../public/portraits/{key}.webp'
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(SOURCE/f'{key}.blend'), compress=True, relative_remap=False)
    bpy.ops.render.render(write_still=True)
    print(f'PORTRAIT {key} {len(avatar.data.polygons)*2} triangles', flush=True)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    SOURCE.mkdir(exist_ok=True, parents=True)
    keys = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    for key in keys or PROFILES:
        build(key)
