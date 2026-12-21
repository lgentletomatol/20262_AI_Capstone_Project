"""STEP / binary STL export with independent readback; output path owned by runner."""
import collections,math,struct,tempfile
from pathlib import Path
import numpy as np
from . import cad


def stl_metrics(path):
    raw=Path(path).read_bytes()
    if len(raw)<84:raise cad.CadError('STL header missing')
    n=struct.unpack_from('<I',raw,80)[0]
    if not n or len(raw)!=84+50*n:raise cad.CadError('Binary STL size mismatch')
    dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attr','<u2')]);tri=np.frombuffer(raw,offset=84,dtype=dtype)['vertices'].astype(float)
    if not np.isfinite(tri).all():raise cad.CadError('Nonfinite STL vertex')
    # STEP -> STL loses topology; explicitly weld equal float32 vertex positions.
    edges=collections.Counter();orientation=collections.Counter()
    for triangle in tri:
        for i,j in ((0,1),(1,2),(2,0)):
            a,b=tuple(triangle[i]),tuple(triangle[j]);key=tuple(sorted((a,b)));edges[key]+=1;orientation[key]+=1 if a<b else -1
    closed=all(v==2 and orientation[k]==0 for k,v in edges.items())
    centered=tri-tri[0,0];vol=float(np.einsum('ij,ij->i',centered[:,0],np.cross(centered[:,1],centered[:,2])).sum()/6)
    return {'triangles':n,'closed_oriented_mesh':closed,'signed_volume_mm3':vol,'bbox_min':tri.min(axis=(0,1)).tolist(),'bbox_max':tri.max(axis=(0,1)).tolist()}


def export_geometry(shape,path,format,linear_deflection,angular_deflection):
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.StlAPI import StlAPI_Writer
    from OCP.STEPControl import STEPControl_Reader
    from OCP.IFSelect import IFSelect_RetDone
    if format not in ('step','stl'):raise cad.CadError('format must be step/stl')
    if not math.isfinite(linear_deflection) or not 1e-5<=linear_deflection<=1 or not math.isfinite(angular_deflection) or not .01<=angular_deflection<=1:raise cad.CadError('Deflection: linear 1e-5..1 mm, angular .01..1 radians')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Never overwrite an existing artifact with an unverified export.
    with tempfile.TemporaryDirectory(dir=path.parent,prefix='.export-') as tmp:
        target=Path(tmp)/('result.'+format)
        if format=='step':
            cad.save_step(cad.copy(shape),target);reader=STEPControl_Reader()
            if reader.ReadFile(str(target))!=IFSelect_RetDone:raise cad.CadError('STEP readback failed')
            reader.TransferRoots();loaded=reader.OneShape()
            if not cad.is_valid(loaded) or len(cad.solids(loaded))!=len(cad.solids(shape)):raise cad.CadError('STEP topology validation failed')
            if np.max(abs(np.array(cad.bbox(loaded))-np.array(cad.bbox(shape))))>.001:
                raise cad.CadError('STEP bounding box drift exceeds .001 mm')
            if not cad.solids(shape):
                source_area=sum(cad.area_centroid(f)[0] for f in cad.faces(shape))
                loaded_area=sum(cad.area_centroid(f)[0] for f in cad.faces(loaded))
                if len(cad.faces(shape))!=len(cad.faces(loaded)) or abs(source_area-loaded_area)>max(.001,source_area*1e-4):
                    raise cad.CadError('STEP surface area/topology drift')
            v=cad.volume(shape) if cad.solids(shape) else 0;w=cad.volume(loaded) if cad.solids(loaded) else 0
            if abs(v-w)>max(.001,abs(v)*1e-4):raise cad.CadError('STEP volume drift')
            result={'valid':True,'solids':len(cad.solids(loaded)),'volume_mm3':w,'volume_error_mm3':w-v}
            if cad.solids(shape) and abs(v-w)>max(.001,abs(v)*1e-5):
                from .body_ops import surface_equivalence
                check=surface_equivalence(shape,loaded,rtol=1e-4)
                if not check['same']:raise cad.CadError('STEP surface drift')
                result['surface_check']=check
        else:
            source=cad.copy(shape);mesh=BRepMesh_IncrementalMesh(source,linear_deflection,False,angular_deflection,False)
            if not mesh.IsDone():raise cad.CadError('Meshing failed')
            writer=StlAPI_Writer();writer.ASCIIMode=False
            if not writer.Write(source,str(target)):raise cad.CadError('STL write failed')
            result=stl_metrics(target)
            if cad.solids(shape):
                volume=cad.volume(shape)
                if not result['closed_oriented_mesh'] or result['signed_volume_mm3']<=0:raise cad.CadError('STL not closed and outward-oriented')
                # Tessellation is approximate; report measured error and reject >1%.
                error=abs(result['signed_volume_mm3']-volume)/max(volume,1e-9)
                if error>.01:raise cad.CadError('STL volume error exceeds 1%; decrease deflection')
                result['relative_volume_error']=error
        target.replace(path)
    return {'path':str(path),'format':format,**result}
