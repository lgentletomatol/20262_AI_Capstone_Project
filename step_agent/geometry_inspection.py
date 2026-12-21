"""Read-only representation inspection; mesh closure is not a solid certificate."""
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
from . import cad


def inspect_geometry(session, handle):
    if handle in getattr(session, 'triangle_meshes', {}):
        from .reconstruction_ops import topology
        mesh = session._triangle_mesh(handle)
        vertices, triangles = mesh['vertices'], mesh['triangles']
        info = topology(vertices, triangles)
        return {
            **info, 'representation': 'triangle_mesh', 'geometry_kind': 'mesh',
            'bbox_min': vertices.min(axis=0).tolist(),
            'bbox_max': vertices.max(axis=0).tolist(),
            'volume_mm3': None, 'direct_solid_edit': False,
            'next_tools': ['mesh_to_faceted_body', 'fit_mesh_patch'] if info['closed_oriented']
                          else ['repair_triangle_mesh', 'fit_mesh_patch'],
            'scope': 'Closure/orientation are edge-topology checks only. Self-intersection and enclosed-solid validity require reconstruction and BRep validation; repair does not fill holes.',
        }

    shape = session._geometry(handle)
    solids, faces, edges = cad.solids(shape), cad.faces(shape), cad.edges_of(shape)
    solid_faces = cad._indexed_map(cad.compound(solids), TopAbs_FACE)
    face_edges = cad._indexed_map(cad.compound(faces), TopAbs_EDGE)
    edge_vertices = cad._indexed_map(cad.compound(edges), TopAbs_VERTEX)
    vertices = cad._indexed_map(shape, TopAbs_VERTEX)
    free_faces = sum(solid_faces.FindIndex(face) == 0 for face in faces)
    free_edges = sum(face_edges.FindIndex(edge) == 0 for edge in edges)
    free_vertices = sum(edge_vertices.FindIndex(vertices.FindKey(i)) == 0
                        for i in range(1, vertices.Extent()+1))
    if solids:
        kind = 'mixed' if free_faces or free_edges or free_vertices else 'solid' if len(solids) == 1 else 'multi_solid'
    else:
        kind = ('mixed' if free_edges or free_vertices else 'surface') if faces else ('mixed' if free_vertices else 'curve') if edges else 'point'
    lo, hi = cad.bbox(shape)
    valid = cad.is_valid(shape)
    direct = kind == 'solid' and valid
    tools = {
        'solid': ['inspect_body_faces', 'boolean_bodies', 'apply_body'],
        'multi_solid': ['boolean_bodies'],
        'surface': ['thicken_surface', 'sew_surfaces', 'trim_surface'],
        'curve': ['patch_surface', 'sweep_path', 'curves_to_sketch'],
        'mixed': [], 'point': [],
    }
    return {
        'representation': 'brep', 'geometry_kind': kind, 'valid': valid,
        'solids': len(solids), 'faces': len(faces), 'edges': len(edges),
        'free_faces': free_faces, 'free_edges': free_edges, 'free_vertices': free_vertices,
        'bbox_min': lo.tolist(), 'bbox_max': hi.tolist(),
        'area_mm2': float(sum(cad.area_centroid(face)[0] for face in faces)),
        'volume_mm3': cad.volume(shape) if kind in ('solid', 'multi_solid') else None,
        'direct_solid_edit': direct, 'next_tools': tools[kind] if valid else [],
        'scope': 'Representation classification, not automatic feature history or repair. Listed tools retain their own input checks; apply a single temporary solid before editing agent face IDs.',
    }
