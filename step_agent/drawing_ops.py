"""Orthographic SVG drawings from OCCT hidden-line projection, measured dimensions."""
from __future__ import annotations
import math
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from OCP.gp import gp_Pnt,gp_Dir,gp_Ax2
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo,HLRBRep_HLRToShape
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from . import cad
from .advanced_ops import direction,vector,finite

VIEWS={'top':([0,0,1],[1,0,0]),'front':([0,-1,0],[1,0,0]),'right':([1,0,0],[0,1,0]),'iso':([1,-1,1],[1,1,0])}
NS='http://www.w3.org/2000/svg';ET.register_namespace('',NS)


def projection(shape,name,deflection=.01):
    if name not in VIEWS:raise cad.CadError('View top/front/right/iso required')
    normal,xdir=map(direction,VIEWS[name]);ydir=np.cross(normal,xdir)
    algo=HLRBRep_Algo();algo.Add(cad.copy(shape));algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0,0,0),gp_Dir(*normal),gp_Dir(*xdir))));algo.Update();algo.Hide()
    extractor=HLRBRep_HLRToShape(algo);result={'visible':[],'hidden':[]}
    for kind,methods in [('visible',['VCompound','Rg1LineVCompound','OutLineVCompound']),('hidden',['HCompound','OutLineHCompound'])]:
        for method in methods:
            projected=getattr(extractor,method)()
            if projected.IsNull():continue
            for edge in cad.edges_of(projected):
                sample=GCPnts_QuasiUniformDeflection(BRepAdaptor_Curve(edge),deflection)
                if not sample.IsDone():raise cad.CadError('Drawing curve sampling failed')
                points=np.array([sample.Value(i).Coord()[:2] for i in range(1,sample.NbPoints()+1)])
                if len(points)>1:result[kind].append(points)
    if not result['visible']:raise cad.CadError('No visible drawing edges')
    return result,xdir,ydir,normal


def write_drawing(session,geometry,views,dimensions,notes,title,scale,path):
    if not 0<finite(scale)<=100 or not 1<=len(views)<=4 or len(set(views))!=len(views):raise cad.CadError('Positive scale <=100 and 1..4 unique views required')
    if len(dimensions)>30 or len(notes)>15 or len(title)>160:raise cad.CadError('Drawing exceeds annotation limits')
    bom=[]
    if geometry.startswith('A'):
        parts=session._assembly_shapes(session._assembly(geometry));shape=cad.compound([s for _,s in parts])
        bom=[{'item':i+1,'name':name,'quantity':1,'volume_mm3':cad.volume(s)} for i,(name,s) in enumerate(parts)]
    else:shape=session._geometry(geometry)
    if len(bom)>15:raise cad.CadError('Drawing BOM limited to 15 components per sheet')
    root=ET.Element(f'{{{NS}}}svg',{'width':'420mm','height':'297mm','viewBox':'0 0 420 297','data-units':'mm','data-scale':str(scale)})
    def element(tag,attrs,text=None):
        el=ET.SubElement(root,f'{{{NS}}}{tag}',{k:str(v) for k,v in attrs.items()})
        if text is not None:el.text=str(text)
        return el
    element('rect',{'x':0,'y':0,'width':420,'height':297,'fill':'white'})
    element('rect',{'x':5,'y':5,'width':410,'height':287,'fill':'none','stroke':'black','stroke-width':'.3'})
    element('text',{'x':12,'y':14,'font-size':5,'font-family':'sans-serif'},title)
    element('text',{'x':300,'y':14,'font-size':3.5},f'UNITS mm | SCALE {scale:g}:1 | SVG')
    layout={};counts={};records=[]
    for index,name in enumerate(views):
        curves,u,v,n=projection(shape,name);allpoints=np.vstack(curves['visible']+curves['hidden']);lo=allpoints.min(axis=0);hi=allpoints.max(axis=0)
        if np.any((hi-lo)*scale>[170,82]):raise cad.CadError(f'{name} exceeds drawing cell; reduce scale')
        center=np.array([105+205*(index%2),70+105*(index//2)]);modelcenter=(lo+hi)/2
        def screen(points, modelcenter=modelcenter.copy(), center=center.copy(), scale=scale):
            values=(np.asarray(points)-modelcenter)*scale;values[...,1]*=-1;return values+center
        layout[name]=(u,v,n,screen,lo,hi)
        element('text',{'x':center[0]-90,'y':center[1]-45,'font-size':4},name.upper())
        counts[name]={k:len(polys) for k,polys in curves.items()}
        for kind in ('hidden','visible'):
            for poly in curves[kind]:
                xy=screen(poly);attrs={'points':' '.join(f'{x:.6f},{y:.6f}' for x,y in xy),'fill':'none','stroke':'#777' if kind=='hidden' else '#111','stroke-width':'.15' if kind=='hidden' else '.3'}
                if kind=='hidden':attrs['stroke-dasharray']='2,1'
                element('polyline',attrs)
    for index,d in enumerate(dimensions):
        name=d['view']
        if name not in layout:raise cad.CadError('Dimension view is not present')
        u,v,n,screen,lo,hi=layout[name];a=vector(d['point1']);b=vector(d['point2']);axis=d['axis'];tol=finite(d['tolerance'])
        if axis not in ('x','y') or tol<0:raise cad.CadError('Dimension axis x/y, nonnegative symmetric tolerance required')
        ia=0 if axis=='x' else 1;pa=np.array([a@u,a@v]);pb=np.array([b@u,b@v]);value=abs(pb[ia]-pa[ia])
        if value<1e-8:raise cad.CadError('Zero projected dimension')
        offset=finite(d['offset']);sa=screen(pa);sb=screen(pb)
        if abs(offset)>40:raise cad.CadError('Dimension offset limited to 40 sheet mm')
        if ia==0:
            y=max(sa[1],sb[1])+offset;da=np.array([sa[0],y]);db=np.array([sb[0],y]);label=(da+db)/2+[0,-1.5]
        else:
            x=max(sa[0],sb[0])+offset;da=np.array([x,sa[1]]);db=np.array([x,sb[1]]);label=(da+db)/2+[1.5,0]
        if np.any(np.vstack([sa,sb,da,db,label])<[6,18]) or np.any(np.vstack([sa,sb,da,db,label])>[414,228]):raise cad.CadError('Dimension extends outside drawing area')
        for x,y in [(sa,da),(sb,db),(da,db)]:element('line',{'x1':x[0],'y1':x[1],'x2':y[0],'y2':y[1],'stroke':'#174e80','stroke-width':'.18'})
        for p in (da,db):element('line',{'x1':p[0]-1,'y1':p[1]+1,'x2':p[0]+1,'y2':p[1]-1,'stroke':'#174e80','stroke-width':'.25'})
        text=f'{value:.3f}'+(f' ±{tol:g}' if tol else '')
        element('text',{'x':label[0],'y':label[1],'font-size':3.2,'fill':'#174e80','text-anchor':'middle' if ia==0 else 'start','data-measured-mm':f'{value:.12g}'},text)
        records.append({'view':name,'axis':axis,'measured_mm':value,'tolerance_mm':tol})
    for i,note in enumerate(notes):
        if len(note)>180:raise cad.CadError('Note too long')
        element('text',{'x':12,'y':235+i*3.5,'font-size':3},note)
    if bom:
        element('text',{'x':220,'y':232,'font-size':3.5},'ITEM / COMPONENT / QTY / VOLUME mm³')
        for i,row in enumerate(bom):element('text',{'x':220,'y':237+i*3.2,'font-size':3},f"{row['item']} / {row['name']} / 1 / {row['volume_mm3']:.3f}")
    metadata={'geometry':geometry,'views':counts,'dimensions':records,'bom':bom,'scale':scale,'scope':'orthographic hidden-line SVG with linear projected dimensions; no GD&T or automatic datum selection'}
    import json
    element('metadata',{},json.dumps(metadata,ensure_ascii=False))
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_suffix('.pending.svg');ET.ElementTree(root).write(tmp,encoding='utf-8',xml_declaration=True);tmp.replace(path)
    return {'path':str(path),**metadata}
