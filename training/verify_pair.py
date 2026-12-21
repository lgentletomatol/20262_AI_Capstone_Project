"""Killable isolated STEP geometry check, without unnecessary feature recognition."""
import argparse,json
import math
import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from step_agent import cad

def geometry_limits(reference_volume):
    """Scale-relative tolerances: an absolute floor can dwarf tiny CAD parts."""
    if not math.isfinite(reference_volume) or reference_volume<=0:
        raise ValueError('Positive finite reference volume required')
    return {'volume_error_mm3':reference_volume*1e-4,
            'symmetric_difference_mm3':reference_volume*1e-5,
            'policy':'positive_volume_relative_1e-4_symmetric_difference_relative_1e-5_no_absolute_floor_v2'}

def check_files(actual,reference):
    a,b=cad.load_step(actual),cad.load_step(reference)
    if not cad.is_valid(a) or not cad.is_valid(b):return {'ok':False,'reason':'invalid_brep'}
    va,vb=cad.volume(a),cad.volume(b)
    if not np.isfinite([va,vb]).all() or min(va,vb)<=0:return {'ok':False,'reason':'nonpositive_or_nonfinite_volume'}
    limits=geometry_limits(vb)
    if abs(va-vb)>limits['volume_error_mm3']:return {'ok':False,'reason':'volume_mismatch','actual_volume_mm3':va,'reference_volume_mm3':vb,'limits':limits}
    if np.max(np.abs(np.array(cad.bbox(a))-np.array(cad.bbox(b))))>.005:return {'ok':False,'reason':'bbox_mismatch'}
    difference=0.
    for first,second in [(a,b),(b,a)]:
        cut=BRepAlgoAPI_Cut();cut.SetNonDestructive(True);cut.SetFuzzyValue(1e-6)
        from OCP.collections import List_TopoDS_Shape
        args=List_TopoDS_Shape();args.Append(first);tools=List_TopoDS_Shape();tools.Append(second);cut.SetArguments(args);cut.SetTools(tools);cut.Build()
        if not cut.IsDone() or not cad.is_valid(cut.Shape()):return {'ok':False,'reason':'invalid_boolean_difference'}
        for solid in cad.solids(cut.Shape()):
            volume=cad.volume(solid)
            if volume < -1e-6:return {'ok':False,'reason':'negative_difference_solid'}
            difference+=abs(volume)
    return {'ok':difference<=limits['symmetric_difference_mm3'],'symmetric_difference_mm3':difference,'reference_volume_mm3':vb,'limits':limits}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--actual');p.add_argument('--reference');p.add_argument('--server',action='store_true');a=p.parse_args()
    def run(actual,reference):
        try:return check_files(actual,reference)
        except Exception as e:return {'ok':False,'reason':repr(e)}
    if a.server:
        import sys
        for line in sys.stdin:
            request=json.loads(line);print(json.dumps({'id':request['id'],'result':run(request['actual'],request['reference'])}),flush=True)
    else:print(json.dumps(run(a.actual,a.reference)),flush=True)
