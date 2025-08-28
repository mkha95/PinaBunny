import trimesh

mesh = trimesh.load_mesh("./stanford_bunny.obj")

slice_2d = mesh.section(plane_origin=[0, 0, 0.0], plane_normal=[0, 0, 1])

if slice_2d is not None and hasattr(slice_2d, 'entities'):
    for entity in slice_2d.entities:
        if hasattr(entity, 'is_closed') and not entity.is_closed:
            entity.close()

slice_2d.export('bunny_slice.dxf')
slice_2d.show()
