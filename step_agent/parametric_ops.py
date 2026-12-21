"""Bounded numeric constraints and declarative primitive replay; never eval/exec."""
from __future__ import annotations
import ast,copy,math,re
import numpy as np
from . import cad


def expressions(definitions):
    if len(definitions)>100:raise cad.CadError('At most 100 parameters')
    trees={};values={};active=set();deps={}
    for item in definitions:
        name=item['name'];expr=item['expression']
        if not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,47}',name) or name in ('pi','sqrt','sin','cos','tan','abs','min','max') or name in trees:
            raise cad.CadError('Parameter names must be unique identifiers, not function names')
        if len(expr)>512:raise cad.CadError('Expression too long')
        try:tree=ast.parse(expr,mode='eval')
        except SyntaxError as e:raise cad.CadError('Invalid expression syntax') from e
        if sum(1 for _ in ast.walk(tree))>100:raise cad.CadError('Expression too complex')
        trees[name]=tree.body
    functions={'sqrt':math.sqrt,'sin':math.sin,'cos':math.cos,'tan':math.tan,'abs':abs,'min':min,'max':max}
    def value(name):
        if name=='pi':return math.pi
        if name in values:return values[name]
        if name not in trees:raise cad.CadError(f'Unknown parameter {name}')
        if name in active:raise cad.CadError('Cyclic parameter dependency')
        active.add(name)
        def visit(n):
            if isinstance(n,ast.Constant) and type(n.value) in (int,float):out=float(n.value)
            elif isinstance(n,ast.Name):deps.setdefault(name,set()).add(n.id);out=value(n.id)
            elif isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
                out=visit(n.operand)*(1 if isinstance(n.op,ast.UAdd) else -1)
            elif isinstance(n,ast.BinOp):
                a,b=visit(n.left),visit(n.right)
                if isinstance(n.op,ast.Add):out=a+b
                elif isinstance(n.op,ast.Sub):out=a-b
                elif isinstance(n.op,ast.Mult):out=a*b
                elif isinstance(n.op,ast.Div):out=a/b
                elif isinstance(n.op,ast.Pow) and abs(b)<=16:out=a**b
                else:raise cad.CadError('Unsupported arithmetic operator/exponent')
            elif isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in functions and not n.keywords and 1<=len(n.args)<=8:
                out=functions[n.func.id](*(visit(x) for x in n.args))
            else:raise cad.CadError('Only numeric constants, parameter names and arithmetic/functions allowed')
            if not isinstance(out,(int,float)) or not math.isfinite(out) or abs(out)>1e12:raise cad.CadError('Parameter is nonfinite or outside +/-1e12')
            return float(out)
        try:out=visit(trees[name])
        except (ZeroDivisionError,OverflowError,ValueError,TypeError) as e:raise cad.CadError(f'Invalid numeric expression for {name}: {e}') from e
        active.remove(name);values[name]=out;return out
    for name in trees:value(name)
    return values,{k:sorted(v-{'pi'}) for k,v in deps.items()}


def solve_points(points,constraints):
    from scipy.optimize import least_squares
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=2 or not 2<=len(p)<=100 or not np.isfinite(p).all():raise cad.CadError('2..100 finite 2D points required')
    if not 1<=len(constraints)<=200:raise cad.CadError('1..200 constraints required')
    counts={'fixed':(1,2),'horizontal':(2,0),'vertical':(2,0),'distance':(2,1),'coincident':(2,0),
            'parallel':(4,0),'perpendicular':(4,0),'equal_length':(4,0),'angle':(4,1),'midpoint':(3,0),'symmetric':(4,0)}
    for c in constraints:
        if c['kind'] not in counts:raise cad.CadError('Unknown constraint kind')
        ni,nv=counts[c['kind']]
        if len(c['indices'])!=ni or len(c['values'])!=nv or any(type(i) is not int or not 0<=i<len(p) for i in c['indices']) or not all(math.isfinite(v) for v in c['values']):raise cad.CadError('Invalid constraint indices/values')
        if c['kind']=='distance' and c['values'][0]<=0:raise cad.CadError('Distance must be positive; use coincident for zero')
    def residual(x):
        q=x.reshape(-1,2);out=[]
        for c in constraints:
            kind=c['kind'];a=q[c['indices']];v=c['values']
            if kind=='fixed':out.extend(a[0]-v)
            elif kind=='horizontal':out.append(a[1,1]-a[0,1])
            elif kind=='vertical':out.append(a[1,0]-a[0,0])
            elif kind=='distance':out.append(np.linalg.norm(a[1]-a[0])-v[0])
            elif kind=='coincident':out.extend(a[1]-a[0])
            elif kind=='midpoint':out.extend(a[0]-(a[1]+a[2])/2)
            elif kind=='symmetric':
                axis=a[3]-a[2];axis=axis/max(np.linalg.norm(axis),1e-9);mid=(a[0]+a[1])/2-a[2]
                out.extend([mid[0]*axis[1]-mid[1]*axis[0],np.dot(a[1]-a[0],axis)])
            else:
                u=a[1]-a[0];w=a[3]-a[2];lu=np.linalg.norm(u);lw=np.linalg.norm(w)
                if kind=='equal_length':out.append(lu-lw)
                elif kind=='parallel':out.append((u[0]*w[1]-u[1]*w[0])/max(lu,lw,1e-9))
                elif kind=='perpendicular':out.append(np.dot(u,w)/max(lu,lw,1e-9))
                else:
                    angle=math.atan2(u[0]*w[1]-u[1]*w[0],np.dot(u,w))-math.radians(v[0]);out.append(math.atan2(math.sin(angle),math.cos(angle)))
        return np.array(out)
    solved=least_squares(residual,p.ravel(),max_nfev=1000,ftol=1e-12,xtol=1e-12,gtol=1e-12)
    error=float(np.max(np.abs(residual(solved.x))))
    if not solved.success or error>1e-6:raise cad.CadError(f'Conflicting/unsolved constraints (max residual {error:.6g})')
    q=solved.x.reshape(-1,2)
    for c in constraints:
        if c['kind']=='symmetric' and np.linalg.norm(q[c['indices'][3]]-q[c['indices'][2]])<1e-6:raise cad.CadError('Degenerate symmetry axis')
        if c['kind'] in ('parallel','perpendicular','angle','equal_length'):
            a=q[c['indices']]
            if min(np.linalg.norm(a[1]-a[0]),np.linalg.norm(a[3]-a[2]))<1e-6:raise cad.CadError('Constraint produced degenerate segment')
    rank=int(np.linalg.matrix_rank(solved.jac,tol=1e-7));dof=len(solved.x)-rank
    return {'points':q.tolist(),'max_residual':error,'degrees_of_freedom':dof,'fully_constrained':dof==0,'solver':'scipy_least_squares'}


# Explicit finite-language whitelist. Recipes cannot recurse, execute arbitrary
# attributes, export files, launch the encoder, or call the language model.
RECIPE_TOOLS={'create_body','create_sketch','create_sketch_frame','sketch_circle','sketch_rectangle','sketch_polygon','sketch_polyline','sketch_spline','constrained_polygon','constrained_circles',
    'extrude_body','revolve_body','loft_body','sweep_body','sweep_path','create_path','helix_path',
    'clip_body','clip_body_plane','split_body_plane','split_body_tool','transform_body','align_body','boolean_bodies','mirror_body','pattern_body',
    'shell_body','draft_body','replace_planar_face','move_planar_faces','round_body_edges','extract_faces','patch_surface','offset_geometry','thicken_surface','sew_surfaces','split_face',
    'offset_body_faces','remove_body_faces','trim_surface','curves_to_sketch','pattern_path','bspline_surface','edit_surface_poles','bend_sheet','involute_gear','helical_spring','radial_cam','helical_ridges','interpolate_surface_grid'}

class ParametricMixin:
    def evaluate_parameters(self,definitions):
        values,deps=expressions(definitions)
        return {'values':values,'dependencies':deps,'units':'caller must use mm/degrees consistently; trig functions take radians'}

    def constrained_polygon(self,sketch,points,constraints):
        result=solve_points(points,constraints);sk=self._sketch(sketch)
        pts=[(sk.origin+x*sk.u+y*sk.v).tolist() for x,y in result['points']]
        candidate=copy.deepcopy(sk);candidate.polyline(pts);face=candidate.profile(len(candidate.curves)-1)
        if not cad.is_valid(face) or cad.area_centroid(face)[0]<1e-8:raise cad.CadError('Solved polygon is invalid or has zero area')
        self.sketches[sketch]=candidate
        return {**candidate.summary(),'constraints':result}

    def constrained_circles(self,sketch,circles,lines,constraints):
        from scipy.optimize import least_squares
        q=np.asarray(circles,float);ln=np.asarray(lines,float)
        if q.ndim!=2 or q.shape[1]!=3 or not 1<=len(q)<=50 or not np.isfinite(q).all() or np.any(q[:,2]<=0):raise cad.CadError('1..50 circles as [u,v,radius], positive radii required')
        if len(lines) and (ln.ndim!=3 or ln.shape[1:]!=(2,2) or not np.isfinite(ln).all() or np.any(np.linalg.norm(ln[:,1]-ln[:,0],axis=1)<1e-9)):raise cad.CadError('Fixed lines require two distinct finite UV points')
        if not 1<=len(constraints)<=200:raise cad.CadError('1..200 circle constraints required')
        counts={'center':(1,2),'radius':(1,1),'concentric':(2,0),'equal_radius':(2,0),'tangent_external':(2,0),'tangent_internal':(2,0),'tangent_line':(2,1)}
        for c in constraints:
            if c['kind'] not in counts:raise cad.CadError('Unknown circle constraint')
            ni,nv=counts[c['kind']];idx=c['indices'];values=c['values']
            if len(idx)!=ni or len(values)!=nv or any(type(i) is not int or i<0 for i in idx) or not all(math.isfinite(v) for v in values):raise cad.CadError('Invalid circle constraint indices/values')
            if c['kind']=='tangent_line':
                if idx[0]>=len(q) or idx[1]>=len(lines) or values[0] not in (-1,1):raise cad.CadError('tangent_line indices=[circle,line], values=[signed side -1 or +1]')
            elif any(i>=len(q) for i in idx):raise cad.CadError('Circle index outside range')
            if c['kind']=='radius' and values[0]<=0:raise cad.CadError('Positive target radius required')
        def residual(x):
            p=x.reshape(-1,3);out=[]
            for c in constraints:
                k=c['kind'];idx=c['indices'];v=c['values'];a=p[idx[0]]
                if k=='center':out.extend(a[:2]-v)
                elif k=='radius':out.append(a[2]-v[0])
                elif k=='tangent_line':
                    start,end=ln[idx[1]];d=end-start;normal=np.array([-d[1],d[0]])/np.linalg.norm(d);out.append((a[:2]-start)@normal-v[0]*a[2])
                else:
                    b=p[idx[1]]
                    if k=='concentric':out.extend(a[:2]-b[:2])
                    elif k=='equal_radius':out.append(a[2]-b[2])
                    elif k=='tangent_external':out.append(np.linalg.norm(a[:2]-b[:2])-a[2]-b[2])
                    else:out.append(np.linalg.norm(a[:2]-b[:2])-abs(a[2]-b[2]))
            return np.asarray(out)
        lower=np.tile([-np.inf,-np.inf,1e-6],len(q));fit=least_squares(residual,q.ravel(),bounds=(lower,np.inf),max_nfev=2000,xtol=1e-12,ftol=1e-12,gtol=1e-12)
        maximum=float(np.max(abs(fit.fun)))
        if not fit.success or maximum>1e-6:raise cad.CadError(f'Conflicting/unresolved circle constraints; max residual {maximum:g} mm')
        solved=fit.x.reshape(-1,3)
        for c in constraints:
            if c['kind']=='tangent_internal' and abs(solved[c['indices'][0],2]-solved[c['indices'][1],2])<1e-6:raise cad.CadError('Coincident circles are not internally tangent')
        rank=int(np.linalg.matrix_rank(fit.jac,tol=1e-7));sk=self._sketch(sketch);candidate=copy.deepcopy(sk)
        applied=True;reason=None;individual=[]
        try:
            for x,y,r in solved:candidate.circle((sk.origin+x*sk.u+y*sk.v).tolist(),2*r)
        except cad.CadError as e:
            # Tangent circles are valid constraints but this profile kernel only
            # accepts disjoint/nested loops. Keep the requested sketch unchanged
            # and provide independent circle sketches for subsequent operations.
            applied=False;reason=str(e);candidate=sk
            for x,y,r in solved:
                one=copy.deepcopy(sk);one.curves=[];one.id=f'S{len(self.sketches)+1}'
                one.circle((sk.origin+x*sk.u+y*sk.v).tolist(),2*r);self.sketches[one.id]=one;individual.append(one.id)
        if applied:self.sketches[sketch]=candidate
        return {**candidate.summary(),'applied_to_requested_sketch':applied,'separate_circle_sketches':individual,'profile_limit':reason,'constraints':{'circles':solved.tolist(),'max_residual_mm':maximum,'jacobian_rank':rank,'degrees_of_freedom':int(q.size-rank),'scope':'local numeric solution from initial circles; fixed construction lines; touching/intersecting circles returned as independent sketches'}}

    def define_recipe(self,name,parameters,steps,result):
        if not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,47}',name):raise cad.CadError('Invalid recipe name')
        if not 1<=len(steps)<=100:raise cad.CadError('Recipe needs 1..100 primitive steps')
        expressions(parameters);ids=set()
        for step in steps:
            if step['tool'] not in RECIPE_TOOLS:raise cad.CadError(f'Primitive not allowed in recipe: {step["tool"]}')
            if not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,47}',step['id']) or step['id'] in ids:raise cad.CadError('Unique step identifiers required')
            if not isinstance(step['arguments'],dict):raise cad.CadError('Step arguments must be an object')
            ids.add(step['id'])
        if not isinstance(result,str) or not result.startswith('$'):raise cad.CadError('result must reference a step output, e.g. $cut.body')
        definition=copy.deepcopy({'parameters':parameters,'steps':steps,'result':result})
        # Trial replay first: no invalid recipe or temporary handles escape on failure.
        shape,trace,values=self._replay_recipe(definition,{})
        if not hasattr(self,'recipes'):self.recipes={}
        definition['base_shape']=cad.copy(self.model.shape);self.recipes[name]=definition
        return {**self._store_body(shape),'recipe':name,'parameters':values,'trace':trace}

    def rebuild_recipe(self,name,overrides):
        if name not in getattr(self,'recipes',{}):raise cad.CadError('Unknown recipe')
        values={}
        for item in overrides:
            if item['name'] in values:raise cad.CadError('Duplicate parameter override')
            values[item['name']]=item['value']
        shape,trace,params=self._replay_recipe(self.recipes[name],values)
        return {**self._store_body(shape),'recipe':name,'parameters':params,'trace':trace,'current_unchanged':True}

    def _replay_recipe(self,definition,overrides):
        from .session import EditSession
        from jsonschema import Draft202012Validator
        from .tools import TOOLS
        validators={t['name']:Draft202012Validator(t['input_schema']) for t in TOOLS}
        parameters=copy.deepcopy(definition['parameters']);known={p['name'] for p in parameters}
        if set(overrides)-known:raise cad.CadError('Unknown override parameter')
        for p in parameters:
            if p['name'] in overrides:
                value=overrides[p['name']]
                if type(value) not in (int,float) or not math.isfinite(value):raise cad.CadError('Override must be finite number')
                p['expression']=repr(value)
        values,deps=expressions(parameters)
        temp=object.__new__(EditSession);temp.source=self.source;temp.model=temp._analyze(cad.copy(definition.get('base_shape',self.model.shape)),None);temp.history=[];temp.sketches={}
        outputs={};trace=[]
        def resolve(x):
            if isinstance(x,str) and x.startswith('$'):
                parts=x[1:].split('.')
                if parts[0]=='params':obj=values
                elif parts[0] in outputs:obj=outputs[parts[0]]
                else:raise cad.CadError(f'Unknown/forward recipe reference {x}')
                for part in parts[1:]:
                    if isinstance(obj,list) and part.isdigit():obj=obj[int(part)]
                    elif isinstance(obj,dict) and part in obj:obj=obj[part]
                    else:raise cad.CadError(f'Invalid recipe reference {x}')
                return copy.deepcopy(obj)
            if isinstance(x,list):return [resolve(y) for y in x]
            if isinstance(x,dict):return {k:resolve(v) for k,v in x.items()}
            return x
        for step in definition['steps']:
            args=resolve(step['arguments'])
            validators[step['tool']].validate(args)
            output=getattr(temp,step['tool'])(**args);outputs[step['id']]=output
            trace.append({'id':step['id'],'tool':step['tool'],'arguments':args,'result':output})
        body=resolve(definition['result']);shape=temp._body(body)
        if not cad.is_valid(shape) or not cad.solids(shape):raise cad.CadError('Recipe must yield valid solid body')
        return shape,trace,values
