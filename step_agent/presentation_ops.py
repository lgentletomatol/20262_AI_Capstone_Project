"""Engineering assembly visualization with explicit colors and exploded poses."""
from __future__ import annotations
import io,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from . import cad
from .advanced_ops import vector
from .render import _triangles


def write_assembly_views(session,assembly,styles,order,instructions,path):
    parts=session._assembly_shapes(session._assembly(assembly));names=[n for n,_ in parts]
    if len(parts)>12 or len(order)!=len(names) or set(order)!=set(names) or len(set(order))!=len(order):raise cad.CadError('At most 12 components, each exactly once in assembly order')
    if len(instructions)!=len(order) or any(not isinstance(t,str) or len(t)>300 for t in instructions):raise cad.CadError('One instruction <=300 chars per step required')
    style={}
    for row in styles:
        n=row['component'];color=vector(row['color']);offset=vector(row['exploded_translation'])
        if n not in names or n in style or np.any(color<0) or np.any(color>1):raise cad.CadError('Unique component styles and RGB values in [0,1] required')
        if row['finish'] not in ('matte','gloss','metal'):raise cad.CadError('Finish matte/gloss/metal required')
        style[n]=(color,offset,row['finish'])
    if set(style)!=set(names):raise cad.CadError('Provide a style for every component')
    meshes={}
    for n,shape in parts:
        lo,hi=cad.bbox(shape);meshes[n]=_triangles(cad.copy(shape),max(float(np.max(hi-lo)),1.))
        if meshes[n].size==0:raise cad.CadError('Cannot triangulate component')
    frames=[('Assembled',names,False),('Exploded',names,True)]+[(f'Step {i+1}: {n}',order[:i+1],False) for i,n in enumerate(order)]
    rows=(len(frames)+2)//3;fig=plt.figure(figsize=(15,4.5*rows),dpi=120)
    allpoints=np.concatenate([meshes[n].reshape(-1,3)+offset for n in names for offset in (np.zeros(3),style[n][1])]);lo=allpoints.min(0);hi=allpoints.max(0);span=max(float(np.max(hi-lo)),1.);center=(lo+hi)/2
    light=np.array([.4,-.5,.75]);light/=np.linalg.norm(light)
    try:
        for i,(title,selected,exploded) in enumerate(frames):
            ax=fig.add_subplot(rows,3,i+1,projection='3d')
            for n in selected:
                color,offset,finish=style[n];tris=meshes[n]+(offset if exploded else 0);norm=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0]);norm/=np.linalg.norm(norm,axis=1,keepdims=True)+1e-15
                diffuse=np.abs(norm@light);shade=.35+.65*diffuse;rgb=shade[:,None]*color
                if finish!='matte':rgb=np.minimum(1,rgb+(.4 if finish=='gloss' else .25)*diffuse[:,None]**20)
                ax.add_collection3d(Poly3DCollection(tris,facecolors=rgb,edgecolors='none'));ax.text(*tris.reshape(-1,3).mean(0),n,fontsize=8)
            ax.set_xlim(center[0]-span*.55,center[0]+span*.55);ax.set_ylim(center[1]-span*.55,center[1]+span*.55);ax.set_zlim(center[2]-span*.55,center[2]+span*.55);ax.set_box_aspect([1,1,1]);ax.view_init(25,-55);ax.set_title(title);ax.set_axis_off()
        fig.tight_layout();buf=io.BytesIO();fig.savefig(buf,format='png')
    finally:plt.close(fig)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.pending.png');tmp.write_bytes(buf.getvalue());tmp.replace(path)
    manifest={'assembly':assembly,'path':str(path),'styles':styles,'steps':[{'step':i+1,'component':n,'instruction':instructions[i],'installed_components':order[:i+1]} for i,n in enumerate(order)],'scope':'engineering color/shading and exploded translation preview; assembly order supplied, not motion/collision certified; finishes are display presets, not material properties'}
    meta=path.with_suffix('.json');tmp=meta.with_suffix('.pending.json');tmp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2));tmp.replace(meta)
    return {**manifest,'manifest_path':str(meta)}
