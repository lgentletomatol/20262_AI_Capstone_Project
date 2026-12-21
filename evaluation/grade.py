import argparse, json
from pathlib import Path

def grade(ref,output):
    from step_agent import cad
    from step_agent.body_ops import symmetric_difference
    from training.verify_pair import check_files
    actual=cad.load_step(output);gold=cad.load_step(ref)
    valid=cad.is_valid(actual); solids=cad.solids(actual)
    result=dict(valid=valid,passed=False,solid_count=len(solids))
    if not valid or len(solids)!=1:return dict(result,reason='invalid_solid')
    solid=cad.single_solid(actual)
    if any(len(get(actual))!=len(get(solid)) for get in (cad.faces,cad.edges_of)):return dict(result,reason='detached_topology')
    proof=check_files(output,ref);result.update(passed=bool(proof['ok']),reason=proof.get('reason'),volume_abs_error_mm3=abs(cad.volume(actual)-cad.volume(gold)),
        bbox_max_error_mm=max(abs(float(a)-float(b)) for v,w in zip(cad.bbox(actual),cad.bbox(gold)) for a,b in zip(v,w)))
    if 'symmetric_difference_mm3' in proof:result['symmetric_difference_mm3']=proof['symmetric_difference_mm3']
    else:
        try:result['symmetric_difference_mm3']=symmetric_difference(actual,gold)
        except Exception: result['symmetric_difference_mm3']=None
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('reference',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    print(json.dumps(grade(args.reference,args.output)))
