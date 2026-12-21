"""STEP geometry measurements in millimetres; tessellation is display-only."""
from pathlib import Path
import argparse
import csv
import hashlib
import html
import json
import math
import sys

import numpy as np
import plotly.graph_objects as go
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.TColStd import TColStd_SequenceOfAsciiString
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepClass import BRepClass_FaceClassifier
from OCC.Core.BRepTools import breptools
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_REVERSED, TopAbs_SHELL
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopTools import TopTools_IndexedMapOfShape
from OCC.Core.gp import gp_Pnt2d
from OCC.Core import GeomAbs

from .topology import iter_faces, iter_edges, iter_solids

EPS = 1e-7
SURFACES = ['Plane', 'Cylinder', 'Cone', 'Sphere', 'Torus', 'BezierSurface',
            'BSplineSurface', 'SurfaceOfRevolution', 'SurfaceOfExtrusion', 'OffsetSurface', 'OtherSurface']
CURVES = ['Line', 'Circle', 'Ellipse', 'Hyperbola', 'Parabola', 'BezierCurve',
          'BSplineCurve', 'OffsetCurve', 'OtherCurve']


def xyz(point):
    return [float(point.X()), float(point.Y()), float(point.Z())]


def type_name(value, names):
    return next((n for n in names if value == getattr(GeomAbs, 'GeomAbs_' + n)), 'Other')


def bounds(shape):
    box = Bnd_Box()
    brepbndlib.AddOptimal(shape, box, False, False)
    values = list(box.Get())
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Unbounded shape cannot have finite dimensions')
    return {'min_mm': values[:3], 'max_mm': values[3:],
            'xyz_extent_mm': [values[i+3] - values[i] for i in range(3)]}


def load_step(path):
    path = Path(path).resolve()
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError(f'STEP read failed: {path}')
    units = [TColStd_SequenceOfAsciiString() for _ in range(3)]
    reader.FileUnits(*units)
    source_units = [units[0].Value(i).ToCString() for i in range(1, units[0].Length()+1)]
    reader.SetSystemLengthUnit(1.0)  # OCC system length unit: millimetres
    requested = reader.NbRootsForTransfer()
    transferred = reader.TransferRoots()
    shape = reader.OneShape()
    if shape.IsNull() or not transferred or transferred != requested:
        raise ValueError(f'Incomplete STEP transfer: {transferred}/{requested}')
    return shape, {'source': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                   'source_length_units': source_units, 'output_length_unit': 'mm',
                   'roots_requested': requested, 'roots_transferred': transferred}


def face_anchor(face, adaptor, center):
    """Place annotation on the trimmed face, not at an off-surface centroid."""
    u0, u1, v0, v1 = breptools.UVBounds(face)
    candidates = []
    for u in np.linspace(u0, u1, 7):
        for v in np.linspace(v0, v1, 7):
            if BRepClass_FaceClassifier(face, gp_Pnt2d(float(u), float(v)), EPS).State() in (TopAbs_IN, TopAbs_ON):
                p = xyz(adaptor.Value(float(u), float(v)))
                candidates.append(p)
    return min(candidates, key=lambda p: sum((a-b)**2 for a,b in zip(p, center))) if candidates else None


def measure_shape(shape, metadata=None):
    faces, edges, solids = iter_faces(shape), iter_edges(shape), iter_solids(shape)
    edge_map = TopTools_IndexedMapOfShape()
    for edge in edges:
        edge_map.Add(edge)
    adjacency = [[] for _ in edges]
    face_rows = []
    for i, face in enumerate(faces):
        p = GProp_GProps()
        error = brepgprop.SurfaceProperties(face, p, EPS)
        a = BRepAdaptor_Surface(face, True)
        kind = type_name(a.GetType(), SURFACES)
        edge_ids = sorted({edge_map.FindIndex(e)-1 for e in iter_edges(face)})
        for j in edge_ids:
            adjacency[j].append(f'F{i}')
        row = {'id': f'F{i}', 'surface_type': kind, 'area_mm2': p.Mass(),
               'area_error_estimate': error, 'centroid_mm': xyz(p.CentreOfMass()),
               'edge_ids': [f'E{j}' for j in edge_ids]}
        row['annotation_point_mm'] = face_anchor(face, a, row['centroid_mm'])
        if kind in ('Cylinder', 'Sphere'):
            primitive = getattr(a, kind)()
            row.update(radius_mm=primitive.Radius(), diameter_mm=2*primitive.Radius())
        if kind in ('Cylinder', 'Cone', 'Torus', 'Plane'):
            axis = getattr(a, kind)().Axis()
            row.update(axis_origin_mm=xyz(axis.Location()), axis_direction=xyz(axis.Direction()))
        if kind == 'Cone':
            row.update(reference_radius_mm=a.Cone().RefRadius(), semi_angle_deg=math.degrees(a.Cone().SemiAngle()))
        if kind == 'Torus':
            row.update(major_radius_mm=a.Torus().MajorRadius(), minor_radius_mm=a.Torus().MinorRadius())
        face_rows.append(row)
    edge_rows = []
    for i, edge in enumerate(edges):
        p = GProp_GProps()
        brepgprop.LinearProperties(edge, p, False, False)
        row = {'id': f'E{i}', 'length_mm': p.Mass(), 'face_ids': adjacency[i],
               'degenerate': BRep_Tool.Degenerated(edge)}
        if not row['degenerate']:
            a = BRepAdaptor_Curve(edge)
            kind = type_name(a.GetType(), CURVES)
            row.update(curve_type=kind, start_mm=xyz(a.Value(a.FirstParameter())),
                       end_mm=xyz(a.Value(a.LastParameter())))
            if kind == 'Circle':
                row.update(radius_mm=a.Circle().Radius(), diameter_mm=2*a.Circle().Radius(),
                           arc_angle_deg=math.degrees(a.LastParameter()-a.FirstParameter()))
        edge_rows.append(row)
    solid_rows = []
    for i, solid in enumerate(solids):
        valid = BRepCheck_Analyzer(solid).IsValid()
        exp = TopExp_Explorer(solid, TopAbs_SHELL)
        closed = []
        while exp.More():
            closed.append(bool(BRep_Tool.IsClosed(exp.Current())))
            exp.Next()
        row = {'id': f'S{i}', 'valid': valid, 'all_shells_closed': bool(closed) and all(closed),
               'bbox': bounds(solid), 'volume_mm3': None, 'volume_ml': None}
        if valid and row['all_shells_closed']:
            p = GProp_GProps()
            error = brepgprop.VolumeProperties(solid, p, EPS, True, False)
            row.update(volume_mm3=p.Mass(), volume_ml=p.Mass()/1000, volume_error_estimate=error)
        solid_rows.append(row)
    report = dict(metadata or {})
    report.update(valid_brep=bool(BRepCheck_Analyzer(shape).IsValid()), bbox=bounds(shape),
                  counts={'faces': len(faces), 'edges': len(edges), 'solids': len(solids)},
                  unique_face_area_sum_mm2=sum(r['area_mm2'] for r in face_rows),
                  solid_volume_sum_mm3=sum(r['volume_mm3'] for r in solid_rows) if all(r['volume_mm3'] is not None for r in solid_rows) and solid_rows else None,
                  faces=face_rows, edges=edge_rows, solids=solid_rows,
                  notes=['No semantic labels or model inference.',
                         'XYZ extents are world-axis-aligned bounding dimensions.',
                         'Assembly volume is a sum, not a boolean union; face area includes internal faces.',
                         'IDs are local traversal indices, not STEP entity numbers or persistent IDs.',
                         'Kernel tolerance and numerical integration apply; rendered values are rounded.',
                         'Meshes are for display only; no dimensions are measured from meshes.'])
    return report, (shape, faces, edges, solids)


def display_geometry(context, report):
    shape, faces, edges, _ = context
    span = max(report['bbox']['xyz_extent_mm'])
    mesher = BRepMesh_IncrementalMesh(shape, max(span/500, 0.005), False, 0.25, True)
    mesher.Perform()
    meshes, lines = [], []
    for face in faces:
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation(face, loc)
        if tri is None:
            meshes.append({'points': [], 'triangles': []})
            continue
        points = [xyz(tri.Node(j).Transformed(loc.Transformation())) for j in range(1, tri.NbNodes()+1)]
        triangles = [[k-1 for k in tri.Triangle(j).Get()] for j in range(1,tri.NbTriangles()+1)]
        if face.Orientation() == TopAbs_REVERSED:
            triangles = [t[::-1] for t in triangles]
        meshes.append({'points': points, 'triangles': triangles})
    for edge, row in zip(edges, report['edges']):
        if row['degenerate']:
            lines.append([])
            continue
        a = BRepAdaptor_Curve(edge)
        count = 2 if row['curve_type'] == 'Line' else 49
        lines.append([xyz(a.Value(float(t))) for t in np.linspace(a.FirstParameter(), a.LastParameter(), count)])
    return meshes, lines


def color(i):
    import colorsys
    return tuple(round(v*255) for v in colorsys.hsv_to_rgb((i*0.61803398875)%1, .48, .90))


def dimension_traces(report):
    lo, hi = np.array(report['bbox']['min_mm']), np.array(report['bbox']['max_mm'])
    span = max(hi-lo)
    traces = []
    for axis, name in enumerate('XYZ'):
        start = lo - span*.08
        start[axis] = lo[axis]
        end = start.copy(); end[axis] = hi[axis]
        mid = (start+end)/2
        pts = np.array([start, mid, end])
        traces.append(go.Scatter3d(x=pts[:,0], y=pts[:,1], z=pts[:,2], mode='lines+markers+text',
            text=['', f'{name}: {hi[axis]-lo[axis]:.3f} mm', ''], textposition='top center',
            line={'color':['#be123c','#15803d','#1d4ed8'][axis], 'width':5},
            marker={'size':3}, hoverinfo='skip', showlegend=False))
    return traces


def write_viewer(report, meshes, lines, path):
    points, triangles, colors, hover = [], [], [], []
    for i, mesh in enumerate(meshes):
        offset = len(points)
        points.extend(mesh['points'])
        triangles.extend([[v+offset for v in t] for t in mesh['triangles']])
        colors.extend([f'rgb{color(i)}']*len(mesh['points']))
        r = report['faces'][i]
        label = f"{r['id']} · {r['surface_type']}<br>Area: {r['area_mm2']:.3f} mm²"
        if 'diameter_mm' in r:
            label += f"<br>Diameter: {r['diameter_mm']:.3f} mm"
        hover.extend([label]*len(mesh['points']))
    p, t = np.asarray(points), np.asarray(triangles)
    fig = go.Figure(go.Mesh3d(x=p[:,0], y=p[:,1], z=p[:,2], i=t[:,0],j=t[:,1],k=t[:,2],
                           vertexcolor=colors,text=hover,hoverinfo='text',flatshading=True,name='Faces'))
    # Fixed trace indices are used by the HTML selection controls below.
    fig.add_trace(go.Mesh3d(x=[],y=[],z=[],i=[],j=[],k=[],color='#ff1859',hoverinfo='skip',name='Selected face'))
    fig.add_trace(go.Scatter3d(x=[],y=[],z=[],mode='lines',line={'color':'#ff1859','width':9},name='Selected edge'))
    fig.add_trace(go.Scatter3d(x=[],y=[],z=[],mode='markers+text',text=[],textposition='top center',marker={'size':5,'color':'#111'},name='Measurement'))
    poly = [p for line in lines for p in line+[ [None,None,None] ]]
    fig.add_trace(go.Scatter3d(x=[p[0] for p in poly],y=[p[1] for p in poly],z=[p[2] for p in poly],mode='lines',line={'color':'#333','width':1},hoverinfo='skip',name='Edges'))
    for trace in dimension_traces(report): fig.add_trace(trace)
    fig.update_layout(height=780,margin={'l':0,'r':0,'t':30,'b':0},showlegend=False,
                      scene={'aspectmode':'data','xaxis_title':'X (mm)','yaxis_title':'Y (mm)','zaxis_title':'Z (mm)'},
                      title='STEP geometry · mm · select F / E to annotate')
    payload = json.dumps({'report':report,'meshes':meshes,'lines':lines},ensure_ascii=False,allow_nan=False).replace('</','<\\/')
    options = ''.join(f'<option value="{r["id"]}">' for r in report['faces']+report['edges'])
    controls = '<h2>STEP 수치 확인 — '+html.escape(Path(report['source']).name)+'</h2>'
    controls += '<p>전체 XYZ 크기: 세계 좌표축 기준. 면 색은 ID 구분용이며 의미 라벨이 아닙니다. 회전·확대 후 면에 마우스를 올리거나 ID를 입력하세요.</p>'
    controls += '<label>면/엣지 ID <input id="pick" list="ids" placeholder="F0 또는 E0"></label><datalist id="ids">'+options+'</datalist><button id="reset">선택 해제</button><pre id="info">선택하면 측정값과 연결 ID가 표시됩니다.</pre>'
    script = '''<script>
const data=PAYLOAD, plot=document.getElementById('cad'), pick=document.getElementById('pick');
function clearSelection(){Plotly.restyle(plot,{x:[[]],y:[[]],z:[[]]},[1,2,3]);Plotly.restyle(plot,{opacity:1},[0]);}
function select(id){clearSelection(); const face=id.startsWith('F');const rows=face?data.report.faces:data.report.edges;const r=rows.find(r=>r.id===id);if(!r)return;
document.getElementById('info').textContent=JSON.stringify(r,null,2);Plotly.restyle(plot,{opacity:.25},[0]);
let anchor,text;
if(face){const m=data.meshes[Number(id.slice(1))];Plotly.restyle(plot,{x:[m.points.map(p=>p[0])],y:[m.points.map(p=>p[1])],z:[m.points.map(p=>p[2])],i:[m.triangles.map(t=>t[0])],j:[m.triangles.map(t=>t[1])],k:[m.triangles.map(t=>t[2])]},[1]);anchor=r.annotation_point_mm;text=id+' | A='+r.area_mm2.toFixed(3)+' mm²';}
else{const p=data.lines[Number(id.slice(1))];Plotly.restyle(plot,{x:[p.map(p=>p[0])],y:[p.map(p=>p[1])],z:[p.map(p=>p[2])]},[2]);anchor=p[Math.floor(p.length/2)];text=id+' | L='+r.length_mm.toFixed(3)+' mm';}
if(r.diameter_mm!==undefined)text+=' | Ø='+r.diameter_mm.toFixed(3)+' mm';
if(anchor)Plotly.restyle(plot,{x:[[anchor[0]]],y:[[anchor[1]]],z:[[anchor[2]]],text:[[text]]},[3]);}
pick.addEventListener('change',()=>select(pick.value.trim().toUpperCase()));
plot.on('plotly_click',event=>{const p=event.points[0];if(p.curveNumber===0 && typeof p.text==='string'){const id=p.text.split(' ')[0];pick.value=id;select(id);}});
document.getElementById('reset').onclick=()=>{clearSelection();pick.value='';document.getElementById('info').textContent='선택 해제';};
</script>'''.replace('PAYLOAD',payload)
    path.write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>STEP measurements</title><style>body{font:15px system-ui;margin:20px}pre{max-height:180px;overflow:auto;background:#f3f4f6;padding:10px}input,button{padding:8px}</style>'+controls+fig.to_html(full_html=False,include_plotlyjs=True,div_id='cad')+script+'</html>',encoding='utf-8')


def write_preview(report, meshes, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(12,9))
    ax = fig.add_subplot(111,projection='3d')
    for i, mesh in enumerate(meshes):
        if not mesh['triangles']: continue
        p=np.asarray(mesh['points']); t=np.asarray(mesh['triangles'])
        ax.add_collection3d(Poly3DCollection(p[t],facecolor=np.array(color(i))/255,edgecolor='none',alpha=.95))
    lo,hi=np.array(report['bbox']['min_mm']),np.array(report['bbox']['max_mm'])
    span=max(hi-lo)
    for axis,name in enumerate('XYZ'):
        start=lo-span*.12; start[axis]=lo[axis]
        end=start.copy();end[axis]=hi[axis]
        ax.plot(*np.array([start,end]).T,color=['crimson','green','blue'][axis])
        ax.text(*((start+end)/2),f'{name}: {hi[axis]-lo[axis]:.3f} mm',color=['crimson','green','blue'][axis])
    # Small examples show a few actual face values; all values are in the viewer/CSV.
    selected=sorted(report['faces'],key=lambda r:r['area_mm2'],reverse=True)[:4] if len(meshes)<100 else []
    ax.set(xlim=(lo[0]-span*.2,hi[0]+span*.1),ylim=(lo[1]-span*.2,hi[1]+span*.1),zlim=(lo[2]-span*.2,hi[2]+span*.1),xlabel='X (mm)',ylabel='Y (mm)',zlabel='Z (mm)')
    ax.set_box_aspect(np.maximum(hi-lo+span*.3,span*.1))
    ax.set_title(f"{report['counts']['faces']} faces / {report['counts']['edges']} edges / {report['counts']['solids']} solids\nKernel measurements; colors = face IDs")
    from mpl_toolkits.mplot3d import proj3d
    for index,row in enumerate(selected):
        if row['annotation_point_mm']:
            label=f"{row['id']} A={row['area_mm2']:.2f} mm²"
            if 'diameter_mm' in row: label+=f" Ø={row['diameter_mm']:.2f} mm"
            px,py,_=proj3d.proj_transform(*row['annotation_point_mm'],ax.get_proj())
            ax.annotate(label,xy=(px,py),xycoords='data',xytext=(.02,.96-index*.055),textcoords='axes fraction',
                        fontsize=9,zorder=10000,bbox={'facecolor':'white','edgecolor':np.array(color(int(row['id'][1:])))/255,'pad':3},
                        arrowprops={'arrowstyle':'->','color':'#222','lw':.8})
    fig.savefig(path,dpi=140,bbox_inches='tight');plt.close(fig)


def export_case(step_path, output_dir):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    shape,metadata=load_step(step_path)
    report,context=measure_shape(shape,metadata)
    (out/'measurements.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    for key in ('faces','edges','solids'):
        rows=report[key]
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with (out/f'{key}.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in rows)
    meshes,lines=display_geometry(context,report)
    missing=[f'F{i}' for i,m in enumerate(meshes) if not m['triangles']]
    report['display_missing_face_ids']=missing
    (out/'measurements.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    write_viewer(report,meshes,lines,out/'viewer.html')
    write_preview(report,meshes,out/'preview.png')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('step');parser.add_argument('--out',required=True)
    args=parser.parse_args()
    report=export_case(args.step,args.out)
    print(json.dumps({k:report[k] for k in ('source','counts','bbox','valid_brep','solid_volume_sum_mm3','display_missing_face_ids')},ensure_ascii=False,indent=2))
