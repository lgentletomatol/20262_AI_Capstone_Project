"""STEPCAF import with occurrence paths and explicit metadata, in millimetres.
This pythonocc build takes Python str for TDocStd_Document, not ExtendedString.
"""
import hashlib
import re
from pathlib import Path
from OCC.Core.TDocStd import TDocStd_Document
from OCC.Core.XCAFDoc import XCAFDoc_DocumentTool,XCAFDoc_ColorTool,XCAFDoc_ColorGen,XCAFDoc_ColorSurf,XCAFDoc_ColorCurv
from OCC.Core.STEPCAFControl import STEPCAFControl_Reader
from OCC.Core.TDF import TDF_LabelSequence,TDF_Label,TDF_AttributeIterator
from OCC.Core.TDataStd import TDataStd_Name
from OCC.Core.TColStd import TColStd_SequenceOfAsciiString
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.Quantity import Quantity_Color
from .geometry import unique,TopAbs,indexed_shapes,shape_indices


def entry(label):
    tags=[]
    while not label.IsNull():
        tags.append(str(label.Tag()));label=label.Father()
    return ':'.join(reversed(tags))


def label_name(label):
    it=TDF_AttributeIterator(label)
    while it.More():
        attribute=it.Value()
        if attribute.DynamicType().Name()=='TDataStd_Name':
            name=TDataStd_Name.DownCast(attribute)
            # Some builds omit GenericExtString.Get from the wrapper; Dump is exposed.
            if hasattr(name,'Get'):return {'value':str(name.Get()),'extraction':'TDataStd_Name.Get'}
            raw=name.Dump();raw=raw[1] if isinstance(raw,tuple) else str(raw)
            match=re.search(r' Name=\|(.*)\|[0-9a-fA-F-]{36}',raw,re.S)
            return {'value':match.group(1) if match else None,'extraction':'TDataStd_Name.Dump compatibility parser','raw_dump':raw}
        it.Next()
    return {'value':None,'extraction':'no name attribute'}


def load_xde(path):
    path=Path(path).resolve();doc=TDocStd_Document('MDTV-XCAF');reader=STEPCAFControl_Reader()
    reader.SetNameMode(True);reader.SetColorMode(True);reader.SetLayerMode(True)
    if reader.ReadFile(str(path))!=IFSelect_RetDone:raise ValueError('STEPCAF ReadFile failed')
    rd=reader.Reader();units=[TColStd_SequenceOfAsciiString() for _ in range(3)];rd.FileUnits(*units)
    rd.SetSystemLengthUnit(1.0);requested=rd.NbRootsForTransfer()
    if not reader.Transfer(doc):raise ValueError('STEPCAF transfer failed')
    shape=rd.OneShape()
    if shape.IsNull():raise ValueError('STEPCAF produced null shape')
    transferred=rd.NbShapes()
    if transferred!=requested:raise ValueError(f'Partial STEPCAF transfer: {transferred}/{requested}')
    st=XCAFDoc_DocumentTool.ShapeTool(doc.Main());ct=XCAFDoc_DocumentTool.ColorTool(doc.Main());lt=XCAFDoc_DocumentTool.LayerTool(doc.Main())
    roots=TDF_LabelSequence();st.GetFreeShapes(roots);occurrences=[];attributes=[];root_shapes=[]
    # Same traversal and map used by measure_shape, so these are actual source face IDs.
    from .topology import iter_faces
    faces=iter_faces(shape)
    face_index=indexed_shapes(faces)
    def face_ids(subshapes):
        return [f'F{i}' for i in shape_indices(face_index,subshapes)]
    def metadata(label):
        colors={}
        for name,kind in [('general',XCAFDoc_ColorGen),('surface',XCAFDoc_ColorSurf),('curve',XCAFDoc_ColorCurv)]:
            color=Quantity_Color()
            if XCAFDoc_ColorTool.GetColor(label,kind,color):colors[name]=[color.Red(),color.Green(),color.Blue()]
        layers=[];seq=TDF_LabelSequence()
        if lt.GetLayers(label,seq):
            for i in range(1,seq.Length()+1):layers.append({'label_entry':entry(seq.Value(i)),'name':label_name(seq.Value(i))})
        return {'label_entry':entry(label),'name':label_name(label),'colors_rgb':colors,'layers':layers}
    def walk(label,parent_location,path,ancestors):
        eid=entry(label)
        if eid in ancestors:raise ValueError('Cyclic XDE assembly reference')
        definition=label;is_reference=bool(st.IsReference(label))
        if is_reference:
            definition=TDF_Label()
            if not st.GetReferredShape(label,definition):raise ValueError('Broken XDE reference')
        located=st.GetShape(label).Moved(parent_location);children=TDF_LabelSequence();st.GetComponents(definition,children,False)
        occpath=path+[eid];subfaces=unique(located,TopAbs.TopAbs_FACE)
        ids=face_ids(subfaces)
        data=metadata(label);data.update(path=occpath,definition_label_entry=entry(definition),is_reference=is_reference,is_assembly=bool(children.Length()),face_ids=ids,
             location_matrix_3x4=[[located.Location().Transformation().Value(i,j) for j in range(1,5)] for i in range(1,4)],definition_name=label_name(definition),definition_metadata=metadata(definition))
        occurrences.append(data)
        sublabels=TDF_LabelSequence();st.GetSubShapes(definition,sublabels)
        for i in range(1,sublabels.Length()+1):
            sub=sublabels.Value(i);sh=st.GetShape(sub).Moved(located.Location());md=metadata(sub)
            md.update(occurrence_path=occpath,face_ids=face_ids([sh]))
            if md['name']['value'] or md['colors_rgb'] or md['layers']:attributes.append(md)
        for i in range(1,children.Length()+1):walk(children.Value(i),located.Location(),occpath,ancestors|{eid})
    for i in range(1,roots.Length()+1):
        root=roots.Value(i);root_shapes.append(st.GetShape(root));walk(root,TopLoc_Location(),[],set())
    meta={'source':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source_length_units':[units[0].Value(i).ToCString() for i in range(1,units[0].Length()+1)],'output_length_unit':'mm','roots_requested':requested,'roots_transferred':transferred,'loader':'STEPCAF/XDE'}
    authored={'status':'read','evidence_type':'authored_metadata','free_shape_count':roots.Length(),'occurrences':occurrences,'subshape_attributes':attributes,
              'limitations':['Missing metadata is not reconstructed from geometry.','PMI, material definitions and authoring-history payloads are not decoded in v2.','Names are authored metadata, never used as semantic ground truth or detector input.','Duplicate instances at exactly the same placement may share TopoDS identity; occurrence paths remain separate.']}
    return shape,meta,authored
