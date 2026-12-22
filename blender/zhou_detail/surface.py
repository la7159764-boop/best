import bpy, math
import numpy as np
from mathutils import Vector
from pathlib import Path
import os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
W = ROOT / 'artifacts' / 'zhou-detail'
OUT = ROOT / 'deliverables' / '周同学精修'


def lin(rgb):
    a = np.asarray(rgb, float)
    if a.ndim == 1:
        return (*np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4), 1)
    return np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)


def obj_name(key):
    return key.replace('.', '_')


def to_blender(x):
    v = np.asarray(x)
    return np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1) * .001


def group(name):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def mesh(name, verts, faces, mat, col, sub=0):
    v = to_blender(verts).reshape(-1, 3)
    m = bpy.data.meshes.new(name)
    m.from_pydata(v.tolist(), [], np.asarray(faces).tolist())
    m.update()
    m.polygons.foreach_set('use_smooth', np.ones(len(m.polygons), dtype='?'))
    ob = bpy.data.objects.new(name, m)
    group(col).objects.link(ob)
    for s in (mat if isinstance(mat, list) else [mat]):
        ob.data.materials.append(s)
    if sub:
        mod = ob.modifiers.new('Catmull-Clark', 'SUBSURF')
        mod.levels = 1
        mod.render_levels = sub
        mod.show_only_control_edges = True
    return ob


def point_color(m, name, colors):
    c = np.asarray(colors, dtype='f4')
    if c.ndim == 1:
        c = np.repeat(c[:, None], 3, 1)
    attr = m.color_attributes.new(name=name, type='FLOAT_COLOR', domain='POINT')
    attr.data.foreach_set('color', np.c_[c, np.ones(len(c))].astype('f4').ravel())


def uvmap(m, name, uv):
    u = m.uv_layers.new(name=name, do_init=False)
    ids = np.empty(len(m.loops), 'i4')
    m.loops.foreach_get('vertex_index', ids)
    u.data.foreach_set('uv', np.asarray(uv)[ids].astype('f4').ravel())


def grid(h, w, ring=True, flip=False):
    a = np.arange(w * h).reshape(h, w)[:-1]
    b = np.roll(a, -1, axis=1)
    if not ring:
        a = a[:, :-1]
        b = b[:, :-1]
    f = np.stack([a, b, b + w, a + w], -1).reshape(-1, 4)
    return f[:, ::-1] if flip else f


def ellipsoid(name, center, scale, mat, col, n=36, h=20):
    t, a = np.meshgrid(np.arange(n) * math.tau / n, np.linspace(-1.569, 1.569, h))
    verts = np.stack([np.sin(t) * np.cos(a), np.sin(a), np.cos(t) * np.cos(a)], -1) * scale + center
    return mesh(name, verts, grid(h, n), mat, col, 1)


def tubes(name, paths, rad, mat, col):
    cv = bpy.data.curves.new(name, 'CURVE')
    cv.dimensions = '3D'
    cv.bevel_depth = .001 * rad
    cv.bevel_resolution = 3
    cv.resolution_u = 3
    cv.use_fill_caps = True
    for path in paths:
        v = to_blender(path)
        s = cv.splines.new('POLY')
        s.points.add(len(v) - 1)
        s.points.foreach_set('co', np.c_[v, np.ones(len(v))].astype('f4').ravel())
    ob = bpy.data.objects.new(name, cv)
    group(col).objects.link(ob)
    cv.materials.append(mat)
    return ob


def curves(name, paths, radii, mat, col):
    n, m, _ = paths.shape
    c = bpy.data.hair_curves.new(name)
    c.add_curves([m] * n)
    c.attributes['position'].data.foreach_set('vector', np.ascontiguousarray(to_blender(paths), dtype='f4').ravel())
    a = c.attributes.new('radius', 'FLOAT', 'POINT')
    a.data.foreach_set('value', np.ascontiguousarray(.001 * np.broadcast_to(radii, (n, m)), dtype='f4').ravel())
    ob = bpy.data.objects.new(name, c)
    group(col).objects.link(ob)
    c.materials.append(mat)
    return ob


class Graph:
    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.tree = self.mat.node_tree
        self.tree.nodes.clear()
        self.out = self.node('OutputMaterial', 940, 290)

    def node(self, typ, x=0, y=0, label=''):
        a = self.tree.nodes.new('ShaderNode' + typ)
        a.location = (x, y)
        if label:
            a.label = label
        return a

    def link(self, v, target, i):
        if isinstance(v, bpy.types.NodeSocket):
            self.tree.links.new(v, target.inputs[i])
        else:
            target.inputs[i].default_value = v

    def bs(self, color, rough, spec=.28, metal=0., sub=0, scale=.001, coat=0., sheen=0., bump=None):
        bs = self.node('BsdfPrincipled', 595, 355)
        self.link(color, bs, 0)
        self.link(rough, bs, 'Roughness')
        for k, val in [('Specular IOR Level', spec), ('Metallic', metal), ('Subsurface Weight', sub),
                       ('Subsurface Scale', scale), ('Coat Weight', coat), ('Sheen Weight', sheen)]:
            self.link(val, bs, k)
        if sub:
            bs.inputs['Subsurface Radius'].default_value = (1., .431, .235)
        if bump is not None:
            self.link(bump, bs, 'Normal')
        self.link(bs.outputs[0], self.out, 0)
        return bs

    def attrib(self, name, x, y):
        v = self.node('VertexColor', x, y, name)
        v.layer_name = name
        return v.outputs[0]

    def mix(self, a, b, f, x, y, mode='MIX'):
        v = self.node('MixRGB', x, y)
        v.blend_type = mode
        for j, z in enumerate([f, a, b]):
            self.link(z, v, j)
        return v.outputs[0]

    def op(self, a, b, mode, x, y):
        v = self.node('Math', x, y)
        v.operation = mode
        self.link(a, v, 0)
        self.link(b, v, 1)
        return v.outputs[0]

    def ramp(self, f, values, x, y):
        ramp = self.node('ValToRGB', x, y)
        e = ramp.color_ramp.elements
        e[0].position = values[0][0]
        e[0].color = values[0][1]
        e[1].position = values[-1][0]
        e[1].color = values[-1][1]
        for pos, col in values[1:-1]:
            e.new(pos).color = col
        self.link(f, ramp, 0)
        return ramp.outputs[0]

    def noise(self, coords, scale, x, y, detail=3.0):
        n = self.node('TexNoise', x, y)
        n.inputs['Scale'].default_value = scale
        n.inputs['Detail'].default_value = detail
        n.inputs['Roughness'].default_value = .64
        self.link(coords, n, 'Vector')
        return n.outputs[0]

    def bump(self, h, depth, strength, x, y, prior=None):
        b = self.node('Bump', x, y)
        b.inputs['Strength'].default_value = strength
        b.inputs['Distance'].default_value = depth
        self.link(h, b, 'Height')
        if prior is not None:
            self.link(prior, b, 'Normal')
        return b.outputs[0]


def material(name, col, r=.5, **kw):
    g = Graph(name)
    g.bs(lin(col), r, **kw)
    g.mat.diffuse_color = lin(col)
    return g.mat


def skin(tex, lip=False):
    g = Graph('02 / 嘴唇 · 湿润表层' if lip else '01 / 肤色 · 微孔与皮下散射')
    elem = g.node('TexCoord', -1370, -310)
    vec = elem.outputs['Object']
    mapping = g.node('UVMap', -1420, 710)
    mapping.uv_map = 'Face'
    t = g.node('TexImage', -1130, 691, '对位肤色')
    t.image = tex
    t.extension = 'EXTEND'
    g.link(mapping.outputs[0], t, 0)
    base = g.attrib('Tissue', -1025, 976)
    mask = g.attrib('Weight', -1039, 387)
    target = g.mix(base, t.outputs[0], mask, -593, 678)
    low = g.noise(vec, 93, -1041, -114, 3.5)
    n = g.noise(vec, 2190, -1040, -466, 2.6)
    pores = g.node('TexVoronoi', -1023, -829, '皮沟与毛孔')
    g.link(vec, pores, 0)
    pores.inputs['Scale'].default_value = 2115.
    p = g.ramp(pores.outputs[0], [(0, (.01, .01, .01, 1)), (.173, (.49, .49, .49, 1)), (.36, (.79, .79, .79, 1)), (1, (.712, .712, .712, 1))], -707, -842)
    h = g.mix(p, n, .365, -353, -568)
    prior = g.bump(low, .00014, .14, -312, -259)
    bump = g.bump(h, .00009, .265 if lip else .28, 92, -219, prior)
    r = g.op(g.op(low, .24, 'MULTIPLY', -371, 62), .185 if lip else .34, 'ADD', -98, 62)
    fine = g.ramp(low, [(.16, (.89, .82, .78, 1)), (.86, (1.07, 1.03, 1.015, 1))], -379, 405)
    tone = g.mix(target, fine, .26, 72, 579, 'MULTIPLY')
    bs = g.bs(tone, r, spec=.285 if not lip else .36, sub=.24 if not lip else .17, scale=.00125, coat=.024 if not lip else .14, bump=bump)
    bs.inputs['Coat Roughness'].default_value = .235 if not lip else .287
    g.mat.diffuse_color = lin([.86, .68, .57])
    return g.mat


def iris():
    g = Graph('06 / 虹膜 · 角膜下放射纹')
    a = g.node('UVMap', -1260, 330)
    a.uv_map = 'Eye'
    u = g.node('VectorMath', -1024, 393)
    u.operation = 'SUBTRACT'
    g.link(a.outputs[0], u, 0)
    g.link((.5, .5, 0.), u, 1)
    d = g.node('VectorMath', -762, 609)
    d.operation = 'LENGTH'
    g.link(u.outputs[0], d, 0)
    r = d.outputs[1]
    norm = g.node('VectorMath', -766, 282)
    norm.operation = 'NORMALIZE'
    g.link(u.outputs[0], norm, 0)
    n = g.noise(norm.outputs[0], 43, -468, 276, 3.52)
    fiber = g.ramp(n, [(.19, (.33, .28, .27, 1)), (.76, (1.72, 1.57, 1.244, 1))], -163, 247)
    col = g.ramp(r, [(0, lin([.006, .005, .004])), (.225, lin([.010, .007, .006])), (.240, lin([.14, .08, .055])),
                     (.29, lin([.20, .12, .068])), (.38, lin([.14, .085, .045])), (.465, lin([.075, .052, .042])),
                     (.488, lin([.11, .082, .068])), (.515, lin([.74, .70, .66])), (.675, lin([.74, .71, .67])), (1., lin([.67, .54, .51]))], -364, 718)
    fg = g.op(.492, r, 'GREATER_THAN', -114, -42)
    c = g.mix(col, fiber, fg, 218, 600, 'MULTIPLY')
    g.bs(c, .45, spec=.055, sub=.045, scale=.00024)
    return g.mat


def hair_material(name, melanin, redness, rough=.34):
    g = Graph(name)
    a = g.node('BsdfHairPrincipled', 420, 330)
    a.parametrization = 'MELANIN'
    for k, v in [('Melanin', melanin), ('Melanin Redness', redness), ('Roughness', rough), ('Radial Roughness', .40),
                 ('Random Color', .16), ('Random Roughness', .13), ('Coat', .18), ('IOR', 1.548)]:
        a.inputs[k].default_value = v
    g.link(a.outputs[0], g.out, 0)
    g.mat.diffuse_color = lin([.07, .06, .05])
    return g.mat


def corneal_surface():
    g = Graph('07 / 角膜 · 泪膜')
    tr = g.node('BsdfTransparent', 0, 650)
    gloss = g.node('BsdfAnisotropic', 0, 366)
    gloss.inputs['Roughness'].default_value = .062
    gloss.inputs['Color'].default_value = (1, 1, 1, 1)
    f = g.node('Fresnel', -230, 773)
    f.inputs[0].default_value = 1.389
    lev = g.op(f.outputs[0], 1.18, 'MULTIPLY', 76, 825)
    mix = g.node('MixShader', 521, 491)
    g.link(lev, mix, 0)
    g.link(tr.outputs[0], mix, 1)
    g.link(gloss.outputs[0], mix, 2)
    g.link(mix.outputs[0], g.out, 0)
    return g.mat
