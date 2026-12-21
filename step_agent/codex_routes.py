"""Codex-authored, closed CAD routes. The model selects a route and binds its inputs."""
import math

from jsonschema import Draft202012Validator
from step_agent.batch_plan import validate_plan

NUM={'type':'number'}
POS={'type':'number','exclusiveMinimum':0}
SIGN={'type':'integer','enum':[-1,1]}
FILE={'type':'string','minLength':1}
PARAMS={
    'centered_mounting_pair':{'spacing':POS,'diameter':POS},
    'registered_mounting_pair':{'source_file':FILE,'x_sign':SIGN,'y_sign':SIGN,'x_offset':NUM,'y_offset':NUM},
    'extend_straight_bottle':{'split_z':NUM,'length':POS},
    'shorten_straight_bottle':{'split_z':NUM,'length':POS},
}
PATHS={
    'centered_mounting_pair':('create_body','boolean_bodies','create_body','boolean_bodies','apply_body'),
    'registered_mounting_pair':('create_body','boolean_bodies','create_body','boolean_bodies','apply_body'),
    'shorten_straight_bottle':('clip_body','clip_body','transform_body','boolean_bodies','apply_body'),
    'extend_straight_bottle':('clip_body','clip_body','clip_body','transform_body','boolean_bodies','boolean_bodies','apply_body'),
}


def obj(fields,required=None):
    return dict(type='object',properties=fields,required=list(fields) if required is None else required,additionalProperties=False)


def ref(name):
    return {'$ref':name+'.body'}


def step(name,tool,**args):
    return dict(id=name,tool=tool,args=args)


JOB={'oneOf':[obj(dict(file_id=FILE,route={'const':name},args=obj(spec))) for name,spec in PARAMS.items()]}
SCHEMA=obj(dict(jobs=dict(type='array',items=JOB),clarification=FILE),['jobs'])
TOOLS=[dict(type='function',function=dict(name='submit_plan',description='Select catalog routes and bind parameters.',parameters=SCHEMA))]
SYSTEM=('Choose only the named CAD route for each edited file. Return jobs in manifest order. '
        'Do not emit primitives. centered_mounting_pair drills two plate-centred X holes. '
        'registered_mounting_pair copies source hole positions and diameters after the supplied registration. '
        'extend_straight_bottle and shorten_straight_bottle preserve the neck. '
        'Omit preserved files. If registration is missing return empty jobs and clarification.')


def compile_jobs(selection,files):
    Draft202012Validator(SCHEMA).validate(selection)
    if 'clarification' in selection and selection['jobs']: raise ValueError('Mixed edit and clarification')
    plans={}
    for job in selection['jobs']:
        name,route,a=job['file_id'],job['route'],job['args']
        if name not in files or name in plans: raise ValueError('Unknown or repeated file')
        lo,hi=files[name]['bbox']
        if route in ('registered_mounting_pair','centered_mounting_pair'):
            if route=='registered_mounting_pair':
                source=a['source_file']
                if source==name or source not in files: raise ValueError('Invalid source')
                holes=files[source]['holes']
                if len(holes)!=2: raise ValueError('Expected two measured holes')
                centers=[(a['x_sign']*x+a['x_offset'],a['y_sign']*y+a['y_offset'],d) for x,y,d in holes]
            else:
                x,y=(lo[0]+hi[0])/2,(lo[1]+hi[1])/2
                centers=[(x+k*a['spacing']/2,y,a['diameter']) for k in (-1,1)]
            steps=[];body='current'
            for i,(x,y,d) in enumerate(centers):
                steps.append(step(f'hole{i}','create_body',kind='cylinder',origin=[x,y,lo[2]],size=[d/2,0,hi[2]-lo[2]],axis=[0,0,1]))
                steps.append(step(f'cut{i}','boolean_bodies',a=body,b=ref(f'hole{i}'),operation='cut'))
                body=ref(f'cut{i}')
        else:
            z,length=a['split_z'],a['length']
            extend=route=='extend_straight_bottle'
            steps=[step('lower','clip_body',body='current',axis=2,position=z if extend else z-length,side='below'),
                   step('upper','clip_body',body='current',axis=2,position=z,side='above')]
            if extend:
                steps.append(step('band','clip_body',body=ref('lower'),axis=2,position=z-length,side='above'))
            steps.append(step('moved','transform_body',body=ref('lower'),translation=[0,0,-length if extend else length],
                              axis_point=[0,0,0],axis_direction=[0,0,1],angle=0,scale=[1,1,1]))
            upper=ref('upper')
            if extend:
                steps.append(step('extended','boolean_bodies',a=upper,b=ref('band'),operation='join'))
                upper=ref('extended')
            steps.append(step('joined','boolean_bodies',a=upper,b=ref('moved'),operation='join'))
            body=ref('joined')
        steps.append(step('commit','apply_body',body=body))
        if tuple(s['tool'] for s in steps)!=PATHS[route]: raise ValueError('Route contract violation')
        plans[name]=steps
    return plans
