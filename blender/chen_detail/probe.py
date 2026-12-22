import bpy
h=bpy.data.hair_curves.new('x')
print('CURVES',dir(h))
print(h.add_curves.__doc__)
print('attrs',[(a.name,a.domain,a.data_type) for a in h.attributes])
h.add_curves([4,4,4])
print('attrs',[(a.name,a.domain,a.data_type) for a in h.attributes])
print('POINT',dir(h.points[0]))
m=bpy.data.materials.new('m');m.use_nodes=True
for ID in ['ShaderNodeBsdfHairPrincipled','ShaderNodeHairInfo','ShaderNodeBsdfPrincipled','ShaderNodeTexNoise','ShaderNodeMix','ShaderNodeTexVoronoi']:
 a=m.node_tree.nodes.new(ID);print(ID,[i.name for i in a.inputs],[o.name for o in a.outputs])
 if ID=='ShaderNodeBsdfHairPrincipled':print('hair',a.parametrization,a.model)
print('scene',[x for x in dir(bpy.context.scene.cycles) if 'hair' in x or 'curve' in x])
print('render',[x for x in dir(bpy.context.scene.render) if 'hair' in x or 'curve' in x])
