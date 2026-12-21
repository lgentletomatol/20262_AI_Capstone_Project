"""Requested sampled orientation comparison, independent of final STEP judging."""
import json,math
from pathlib import Path
from training.breadth_checks import near

PROVENANCE='synthetic_print_orientation'
FAMILIES=('tee','bridge','ledge')


def downward(analysis,bed_z=0.,threshold=45.):
    if analysis.get('sample_format')=='face_summary':
        if analysis.get('pull_direction')!=[0,0,1]:raise ValueError('Orientation summary must project onto world Z+')
        summaries=analysis.get('face_summaries',[])
        if not summaries:raise ValueError('No face summaries')
        count=0;total=0
        for row in summaries:
            lo,hi=row['draft_range_deg'];zlo,zhi=row['pull_coordinate_range_mm'];n=row['sample_count']
            if type(n) is not int or n<=0 or not all(math.isfinite(v) for v in [lo,hi,zlo,zhi]) or lo>hi or zlo>zhi:raise ValueError('Invalid summary bounds/count')
            total+=n
            if zhi<=bed_z+1e-5 or lo>=-threshold:continue
            if zlo>bed_z+1e-5 and hi < -threshold:count+=n
            else:raise ValueError('Summary straddles threshold; full samples required')
        if total!=analysis.get('sample_count'):raise ValueError('Summary sample counts disagree')
        return count
    samples=analysis.get('samples',[])
    if not samples:raise ValueError('Orientation analysis has no surface samples')
    for row in samples:
        if len(row['point'])!=3 or not all(math.isfinite(float(x)) for x in [*row['point'],row['signed_draft_deg']]):
            raise ValueError('Invalid orientation sample')
    return sum(r['point'][2]>bed_z+1e-5 and r['signed_draft_deg'] < -threshold for r in samples)


def check(row,successful):
    if row.get('provenance')!=PROVENANCE:return []
    c=row['construction'];grid=c['grid'];checks=[]
    analyses={}
    for args,result in successful.get('analyze_draft',[]):
        if args.get('grid')!=grid or args.get('pull_direction')!=[0,0,1] or not near(args.get('minimum_angle'),0):continue
        try:count=downward(result,c['bed_z'],c['threshold'])
        except (KeyError,TypeError,ValueError):continue
        if result.get('method')!='sampled_normals_and_pull_rays' or result.get('undercut_free_certified') is not False:continue
        analyses.setdefault(args.get('body'),[]).append(count)
    candidates=[]
    for args,result in successful.get('transform_body',[]):
        axis=args.get('axis_direction',[]);point=args.get('axis_point',[])
        correct=(args.get('body')=='current' and args.get('translation')==[0,0,0] and args.get('scale')==[1,1,1]
                 and len(axis)==3 and abs(axis[0])>1e-6 and near(axis[1],0) and near(axis[2],0)
                 and len(point)==3 and near(point[1],c['y']/2) and near(point[2],(c['h']+c['t'])/2)
                 and near(abs(args.get('angle',0)),180))
        if correct:candidates.append(result.get('body'))
    source_counts=analyses.get('current',[])
    source_seen=any(n>0 if c['source_top'] else n==0 for n in source_counts)
    opposite_seen=any(any(n==0 if c['source_top'] else n>0 for n in analyses.get(body,[])) for body in candidates)
    checks.append({'name':'both_requested_orientation_candidates_analyzed','ok':source_seen and opposite_seen})
    applied={args.get('body') for args,result in successful.get('apply_body',[])}
    selected_verified=(any(body in applied and 0 in analyses.get(body,[]) for body in candidates) if c['source_top'] else (0 in source_counts and not applied))
    checks.append({'name':'selected_analyzed_candidate_committed_or_source_preserved','ok':selected_verified})
    checked=False
    for args,result in successful.get('get_model',[]):
        box=result.get('bbox',{});size=box.get('size',[]);lo=box.get('min',[])
        checked |= (len(size)==3 and len(lo)==3 and all(a<=b+1e-4 for a,b in zip(size,c['envelope']))
                    and all(abs(a)<1e-4 for a in lo) and near(result.get('volume'),c['volume'],1e-3))
    for args,result in successful.get('inspect_body',[]):
        lo=result.get('bbox_min',[]);hi=result.get('bbox_max',[])
        checked |= (args.get('body')=='current' and len(lo)==len(hi)==3 and all(b-a<=limit+1e-4 for a,b,limit in zip(lo,hi,c['envelope']))
                    and all(abs(a)<1e-4 for a in lo) and near(result.get('volume_mm3'),c['volume'],1e-3))
    checks.append({'name':'printer_envelope_and_analytic_volume_measured','ok':checked})
    return checks


def teacher_checks(row,directory):
    if row.get('provenance')!=PROVENANCE:return []
    successful={}
    for e in json.loads((Path(directory)/'trace.json').read_text()):
        if not e.get('error'):successful.setdefault(e['name'],[]).append((e['arguments'],e['result']))
    return check(row,successful)
