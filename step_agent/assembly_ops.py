"""Immutable named component assemblies and tree-structured scalar joints.

These tools do not pretend to solve closed-loop linkages or compliant mechanics.
Bodies are shared immutable snapshots; every edit returns a new A handle.
"""
from __future__ import annotations
import copy,math
import numpy as np
from . import cad
from .advanced_ops import vector,direction,finite


def rigid_matrix(point,axis,kind,value):
    p=vector(point);d=direction(axis);finite(value);r=np.eye(3);t=np.zeros(3)
    if kind=='revolute':
        angle=math.radians(value);x,y,z=d;k=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        r=np.eye(3)+math.sin(angle)*k+(1-math.cos(angle))*(k@k);t=p-r@p
    elif kind=='slider':t=d*value
    elif kind!='fixed':raise cad.CadError('Joint kind must be fixed/revolute/slider')
    out=np.eye(4);out[:3,:3]=r;out[:3,3]=t;return out


def moved(shape,matrix):
    from OCP.gp import gp_Trsf
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    tr=gp_Trsf();tr.SetValues(*matrix[:3,:].ravel())
    return BRepBuilderAPI_Transform(cad.copy(shape),tr,True).Shape()


class AssemblyMixin:
    def _assembly(self,name):
        if name not in getattr(self,'assemblies',{}):raise cad.CadError('Unknown assembly')
        return self.assemblies[name]

    def _assembly_shapes(self,definition):
        matrices={};result=[]
        for item in definition['components']:
            parent=matrices.get(item['parent'],np.eye(4));j=definition['joints'].get(item['name'])
            local=rigid_matrix(j['point'],j['axis'],j['kind'],j['value']) if j else np.eye(4)
            matrix=parent@local;matrices[item['name']]=matrix
            result.append((item['name'],moved(item['shape'],matrix)))
        return result

    def _store_assembly(self,definition):
        if not hasattr(self,'assemblies'):self.assemblies={}
        shapes=self._assembly_shapes(definition)
        if any(not cad.is_valid(s) or not cad.solids(s) for name,s in shapes):raise cad.CadError('Invalid assembly component')
        name=f'A{len(self.assemblies)+1}';self.assemblies[name]=definition
        return {'assembly':name,'components':[{'name':n,**self._body_info(s)} for n,s in shapes],
                'joints':copy.deepcopy(definition['joints']),'contract':'Tree joints only; component shapes expressed in original assembly world frame'}

    def create_assembly(self,components):
        if not 1<=len(components)<=100:raise cad.CadError('1..100 components required')
        result=[];seen=set()
        for c in components:
            name=c['name'];parent=c['parent']
            if not name or name in seen or (parent and parent not in seen):raise cad.CadError('Unique nonempty component names; parent must precede child, empty for root')
            result.append({'name':name,'parent':parent,'shape':cad.copy(self._body(c['body']))});seen.add(name)
        return self._store_assembly({'components':result,'joints':{}})

    def define_joint(self,assembly,component,kind,point,axis,minimum,maximum):
        old=self._assembly(assembly);names={c['name'] for c in old['components']}
        if component not in names:raise cad.CadError('Unknown joint component')
        finite(minimum);finite(maximum);direction(axis);vector(point)
        if not minimum<=0<=maximum:raise cad.CadError('Joint limits must contain initial value 0')
        if kind not in ('fixed','revolute','slider'):raise cad.CadError('Joint kind must be fixed/revolute/slider')
        if kind=='fixed' and (minimum or maximum):raise cad.CadError('Fixed joint limits must both be zero')
        if component in old['joints']:raise cad.CadError('Component already has a joint; set its value instead')
        new={'components':old['components'],'joints':copy.deepcopy(old['joints'])}
        new['joints'][component]={'kind':kind,'point':list(point),'axis':list(axis),'minimum':minimum,'maximum':maximum,'value':0.}
        return self._store_assembly(new)

    def set_joint(self,assembly,component,value):
        old=self._assembly(assembly)
        if component not in old['joints']:raise cad.CadError('Component has no joint')
        j=old['joints'][component];finite(value)
        if not j['minimum']<=value<=j['maximum']:raise cad.CadError('Joint value outside limits')
        new={'components':old['components'],'joints':copy.deepcopy(old['joints'])};new['joints'][component]['value']=value
        return self._store_assembly(new)

    def assembly_component(self,assembly,component):
        for name,shape in self._assembly_shapes(self._assembly(assembly)):
            if name==component:return self._store_body(shape)
        raise cad.CadError('Unknown component')

    def replace_component(self,assembly,component,body):
        old=self._assembly(assembly)
        if component not in {c['name'] for c in old['components']}:raise cad.CadError('Unknown component')
        new={'components':[dict(c,shape=cad.copy(self._body(body))) if c['name']==component else c for c in old['components']],
             'joints':copy.deepcopy(old['joints'])}
        return self._store_assembly(new)

    def inspect_assembly(self,assembly):
        from .body_ops import boolean
        definition=self._assembly(assembly);shapes=self._assembly_shapes(definition);checks=[]
        for i,(a,x) in enumerate(shapes):
            for b,y in shapes[i+1:]:
                common=boolean(x,y,'intersect')
                if not cad.is_valid(common):raise cad.CadError('Invalid interference result')
                checks.append({'a':a,'b':b,'overlap_mm3':sum(abs(cad.volume(s)) for s in cad.solids(common)),'distance_mm':cad.distance(x,y)})
        return {'assembly':assembly,'component_count':len(shapes),'joints':copy.deepcopy(definition['joints']),'pair_checks':checks}

    def read_step_assembly(self,path):
        from pathlib import Path
        from OCP.STEPCAFControl import STEPCAFControl_Reader
        from OCP.XCAFDoc import XCAFDoc_DocumentTool,XCAFDoc_ShapeTool
        from OCP.TDocStd import TDocStd_Document
        from OCP.TCollection import TCollection_ExtendedString
        from OCP.collections import Sequence_TDF_Label
        from OCP.TDF import TDF_Label
        from OCP.TDataStd import TDataStd_Name
        from OCP.TopLoc import TopLoc_Location
        from OCP.IFSelect import IFSelect_RetDone
        source=Path(path).resolve()
        if not source.is_file() or source.suffix.lower() not in ('.step','.stp'):raise cad.CadError('Existing STEP file required')
        doc=TDocStd_Document(TCollection_ExtendedString('MDTV-XCAF'));reader=STEPCAFControl_Reader();reader.SetNameMode(True)
        if reader.ReadFile(str(source))!=IFSelect_RetDone or not reader.Transfer(doc):raise cad.CadError('STEP XDE import failed')
        tool=XCAFDoc_DocumentTool.ShapeTool_s(doc.Main());roots=Sequence_TDF_Label();tool.GetFreeShapes(roots)
        nodes=[];leaves=[]
        def label_name(label,fallback):
            attr=TDataStd_Name()
            return attr.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(),attr) else fallback
        def visit(instance,parent_location,parent_id,depth):
            if depth>30 or len(nodes)>=1000:raise cad.CadError('Assembly exceeds depth/node limit')
            referred=TDF_Label();is_ref=XCAFDoc_ShapeTool.GetReferredShape_s(instance,referred);definition=referred if is_ref else instance
            location=parent_location*XCAFDoc_ShapeTool.GetLocation_s(instance)
            ident=f'N{len(nodes)}';node={'id':ident,'parent':parent_id,'name':label_name(instance,label_name(definition,ident)),'is_instance':is_ref}
            nodes.append(node);children=Sequence_TDF_Label();XCAFDoc_ShapeTool.GetComponents_s(definition,children)
            if children.Length():
                node['kind']='assembly'
                for i in range(1,children.Length()+1):visit(children.Value(i),location,ident,depth+1)
            else:
                shape=XCAFDoc_ShapeTool.GetShape_s(definition).Located(location)
                if shape.IsNull() or not cad.solids(shape):node['kind']='non_solid';return
                node['kind']='part';node['body']=self._store_body(shape)['body'];leaves.append(node['body'])
        for i in range(1,roots.Length()+1):visit(roots.Value(i),TopLoc_Location(),'',0)
        return {'source':str(source),'nodes':nodes,'solid_instances':len(leaves),'body_handles':leaves,'units':'mm','current_unchanged':True}
