"""v9 task generator core. Every edit is run twice: the labelled plan, and an independently built reference."""
import sys,json,math,random,re,hashlib,collections,os
from pathlib import Path as P
out=P(__file__).resolve().parent;base=out.parent
sys.path[:0]=[str(base/'v4')]
import replay as R
import numpy as np
from step_agent import cad
from step_agent.body_ops import primitive,boolean,transform
from step_agent.batch_plan import execute_plan,validate_plan,resolve
from step_agent.tools import ToolRunner
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon,BRepBuilderAPI_MakeFace,BRepBuilderAPI_Transform
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.gp import gp_Pnt,gp_Vec,gp_Trsf,gp_Ax2,gp_Dir
src=base/'v8_en2_off'
defs=json.load(open(src/'stage1_definitions.json'));defs2=json.load(open(src/'stage2_definitions.json'))
macros=json.load(open(src/'macro_bindings.json'))
class Skip(Exception):pass
def need(c,m='no'):
    if not c:raise Skip(m)
AX='XYZ'
def r4(v):
    v=[round(float(x),4) for x in v];return [0.0 if x==0 else (int(x) if x==int(x) else x) for x in v]
def num(x):
    x=round(float(x),4);return int(x) if x==int(x) else x
def fmt(v):return '('+', '.join(f'{x:g}' if abs(x)<1e5 else str(x) for x in map(num,v))+')'
def nice(x):
    """Round to a value a designer would type."""
    if x>=20:s=1
    elif x>=4:s=.5
    elif x>=1:s=.25
    elif x>=.2:s=.05
    else:s=.01
    return num(max(s,round(x/s)*s))
_op=re.compile(r'\{([^{}]*)\}')
def spin(rng,t):
    while True:
        m=_op.search(t)
        if not m:return t
        t=t[:m.start()]+rng.choice(m[1].split('|'))+t[m.end():]
def cap(s):return s[:1].upper()+s[1:]
def prism(pts,vec):
    w=BRepBuilderAPI_MakePolygon()
    for p in pts:w.Add(gp_Pnt(*map(float,p)))
    w.Close();return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(w.Wire(),True).Face(),gp_Vec(*map(float,vec))).Shape()
def mirrored(shape,point,normal):
    t=gp_Trsf();t.SetMirror(gp_Ax2(gp_Pnt(*map(float,point)),gp_Dir(*map(float,normal))));return BRepBuilderAPI_Transform(cad.copy(shape),t,True).Shape()
class Task:
    def __init__(t,path,rng):
        t.s=R.EditSession(path,verify_operations=False);t.g=R.EditSession(path,verify_operations=True)
        t.rng=rng;t.steps=[];t.res={};t.text=[];t.names=[];t.used=set();t.modes=[]
        t.first={f.id:f for f in t.s.model.features};t.lo,t.hi=t.s.model.bbox;t.size=t.hi-t.lo;t.scale=float(max(t.size))
        t.runner=ToolRunner(t.s,out/'unused.step');t.indep=True;t.whole=False;t.multi=False
    def say(t,s):return spin(t.rng,s)
    # --- labelled plan
    def do(t,tool,**args):
        i='op'+str(len(t.steps)+1);real=resolve(args,t.res,t.s)
        content,err=t.runner.run(tool,real);r=json.loads(next(b['text'] for b in content if b['type']=='text'))
        need(not err,'op '+tool);t.steps.append(dict(id=i,tool=tool,args=args));t.res[i]=r;return i
    def ref(t,i,f='body'):return {'$ref':f'{i}.{f}'}
    def new(t,i,kind,**where):
        q=dict(kind=kind,expect_count=1)
        if where:q=dict(kind=kind,where=where,tolerance=.001,expect_count=1)
        return {'$ref':i,'select':q}
    def apply(t,i):return t.do('apply_body',body=t.ref(i))
    def join(t,i,how):return t.apply(t.do('boolean_bodies',a='current',b=t.ref(i),operation=how))
    # --- reference
    def gset(t,shape):t.g._commit('ref',lambda:cad.single_solid(cad.heal(cad.copy(shape))))
    def gbool(t,tool,how):t.gset(boolean(t.g.model.shape,tool,how))
    def cyl(t,p,ax,r,h):return primitive('cylinder',[float(x) for x in p],[r,0,h],[float(x) for x in ax])
    def snap(t):return (t.s.model,dict(t.s.sketches),dict(getattr(t.s,'bodies',{})),t.g.model,len(t.steps),dict(t.res),len(t.text),len(t.names),set(t.used),t.indep,len(t.modes),t.whole)
    def back(t,z):
        t.s.model,t.s.sketches,t.s.bodies,t.g.model=z[0],z[1],z[2],z[3];del t.steps[z[4]:];t.res=z[5];del t.text[z[6]:];del t.names[z[7]:];t.used=z[8];t.indep=z[9];del t.modes[z[10]:];t.whole=z[11]
    # --- selection of targets that both sessions still agree on
    def live(t,f):
        """Same ID still means the same geometry as in the input the model sees."""
        try:c=t.s.model.get(f.id);g=t.g.model.get(f.id)
        except KeyError:return False
        return c.kind==f.kind and all(k not in f.key or np.allclose(f.key[k],c.key[k],atol=1e-4*t.scale) and np.allclose(f.key[k],g.key[k],atol=1e-4*t.scale) for k in ('n','p','c') if k!='c')
    def feats(t,kind):return [f for f in t.first.values() if f.kind==kind and f.id not in t.used and t.live(f)]
    def planes(t):
        z=[]
        for f in t.feats('face'):
            if f.params['surface']!='plane':continue
            n=f.key['n'];a=int(np.argmax(abs(n)))
            if abs(n[a])>1-1e-9:z.append((f,a,1 if n[a]>0 else -1))
        return z
    def on(t,f,pts):
        face=t.s.model.face_list[t.s.model.get(f.id).faces[0]];return all(cad.point_distance(face,np.asarray(p,float))<2e-4 for p in pts)
    def spot(t,r,want=1,big=True):
        """A planar host face plus a centre where a circle of radius r fits on it."""
        z=t.planes();t.rng.shuffle(z);need(z,'plane')
        if big:z.sort(key=lambda q:-q[0].params['area']*t.rng.uniform(.3,1))
        for f,a,sg in z[:6]:
            lo,hi=np.array(f.params['bbox_min']),np.array(f.params['bbox_max']);u,v=[i for i in range(3) if i!=a]
            c=np.array(f.params['centroid']);rad=r(math.sqrt(f.params['area'])) if callable(r) else r
            if rad<max(.25,.012*t.scale):continue
            cands=[(c.copy(),'center')]
            for _ in range(7):
                p=c.copy();du,dv=[t.rng.choice([-1,1])*t.rng.choice([0,.1,.15,.2,.25,.3])*(hi-lo)[i] for i in (u,v)]
                if du==dv==0:continue
                p[u]+=(nice(abs(du))*np.sign(du) if du else 0);p[v]+=(nice(abs(dv))*np.sign(dv) if dv else 0);cands.append((np.array(r4(p)),'off'))
            if t.rng.random()<.6:cands=cands[1:]+cands[:1]
            for p,how in cands:
                n=np.zeros(3);n[a]=sg
                if t.on(f,[p]+t.ring(p,a,rad*1.12)):return f,a,sg,n,np.array(r4(p)),how,rad
        raise Skip('spot')
    def ring(t,p,a,r,k=10):
        u,v=[i for i in range(3) if i!=a];z=[]
        for j in range(k):
            q=np.array(p,float);q[u]+=r*math.cos(2*math.pi*j/k);q[v]+=r*math.sin(2*math.pi*j/k);z.append(q)
        return z
    # --- wording of targets. Every ID-free description is checked to be unique.
    def face_name(t,f,force=None):
        a=int(np.argmax(abs(f.key['n'])));sg=1 if f.key['n'][a]>0 else -1;c=f.key['c'][a];opts=[]
        peers=[g for g in t.first.values() if g.kind=='face' and g.params['surface']=='plane' and g.id!=f.id and g.key['n'][a]*sg>.999]
        d=('+' if sg>0 else '-')+AX[a];edge=t.hi[a] if sg>0 else t.lo[a]
        if abs(c-edge)<1e-4*t.scale and all(abs(g.key['c'][a]-c)>1e-3*t.scale for g in peers):
            opts+=[{'+Z':'{the top face|the topmost face|the upper face (+Z side)}','-Z':'{the bottom face|the underside|the lowest face (-Z side)}'}.get(d,'{the '+d+' end face|the outermost face on the '+d+' side|the face at the far '+d+' end}')]*2
        areas=sorted((g.params['area'] for g in t.first.values() if g.kind=='face' and g.params['surface']=='plane' and g.id!=f.id),reverse=True)
        if areas and f.params['area']>1.1*areas[0]:opts.append('{the largest flat face|the biggest planar face}')
        if t.multi:opts=[o+' of the original part' for o in opts]
        if all(abs(g.key['c'][a]-c)>2e-3*t.scale for g in peers):opts.append('{the flat face at '+AX[a]+f'={num(c):g} facing {d}|the {d}-facing plane at {AX[a]}={num(c):g}'+'}')
        if force=='id' or not opts or (force is None and t.rng.random()<.45):t.modes.append('id');return t.say('{face '+f.id+'|'+f.id+'|planar face '+f.id+'}')
        t.modes.append('desc');return t.say(t.rng.choice(opts))
    def feat_name(t,f):
        noun={'hole':'hole','boss':'boss','pocket':'pocket','fillet':'fillet'}[f.kind];peers=[g for g in t.first.values() if g.kind==f.kind and g.id!=f.id];opts=[]
        k={'hole':'diameter','boss':'diameter','fillet':'radius','pocket':'depth'}[f.kind];v=f.params[k];o=[g.params[k] for g in peers]
        if f.kind=='hole' and any(g.kind=='thread' for g in t.first.values()):peers=peers+[f]
        if not peers and f.kind!='boss':opts+=['{the only '+noun+'|the '+noun+'|the single '+noun+' on this part}']
        if o:
            if v>1.05*max(o):opts.append({'diameter':'{the largest '+noun+'|the '+noun+' with the biggest diameter}','radius':'{the fillet with the largest radius|the biggest fillet}','depth':'{the deepest pocket}'}[k])
            if v<.95*min(o):opts.append({'diameter':'{the smallest '+noun+'|the '+noun+' with the smallest diameter}','radius':'{the fillet with the smallest radius|the smallest fillet}','depth':'{the shallowest pocket}'}[k])
            if all(abs(x-v)>.03*v for x in o):opts.append({'diameter':f'the {{Ø{v:g} mm|{v:g} mm diameter}} {noun}','radius':f'the {{R{v:g}|{v:g} mm radius}} fillet','depth':f'the pocket that is {v:g} mm deep'}[k])
            ck={'hole':'entry_center','boss':'top_center','pocket':'floor_center','fillet':'center'}[f.kind];c=np.array(f.params[ck])
            for a in range(3):
                q=[g.params[ck][a] for g in peers if g is not f]
                if q and c[a]>max(q)+.06*t.size[a]:opts.append('{the '+noun+' closest to the +'+AX[a]+' end|the '+noun+' farthest toward +'+AX[a]+'}')
                if q and c[a]<min(q)-.06*t.size[a]:opts.append('{the '+noun+' closest to the -'+AX[a]+' end|the '+noun+' farthest toward -'+AX[a]+'}')
        if not opts or t.rng.random()<.4:t.modes.append('id');return t.say('{'+noun+' '+f.id+'|'+f.id+'}')
        t.modes.append('desc');return t.say(t.rng.choice(opts)).replace(' on this part','')+(' of the original part' if t.multi else '')
    def where(t,f,a,p,how):
        """Location phrase for a point on a face, e.g. 'at the center of the top face'."""
        name=t.face_name(f)
        if how=='center' and t.rng.random()<.8:t.modes.append('rel');return t.say('{at the center of '+name+'|centered on '+name+'|in the middle of '+name+'}'),name
        d=np.array(r4(p-np.array(f.params['centroid'])));u,v=[i for i in range(3) if i!=a]
        if t.rng.random()<.5 and how!='center':
            t.modes.append('rel');w=[f'{d[i]:+g} mm in {AX[i]}' for i in (u,v) if abs(d[i])>1e-9]
            return t.say('{on '+name+', offset '+' and '.join(w)+' from its center|on '+name+', shifted '+' and '.join(w)+' from the face center}'),name
        return t.say('{on '+name+' at '+fmt(p)+'|at '+fmt(p)+' on '+name+'}'),name
    # --- check
    def close(t,v0,dv,rel=2e-3):
        real=t.s.model.volume-v0
        if dv is not None:need(abs(real-dv)<=rel*abs(dv)+1e-7*v0,'volume')
        need(abs(real)>1e-5*v0 or dv==0,'tiny')
def compare(a,b):
    """Fast in-memory equivalence of labelled result and reference."""
    va,vb=a.volume,b.volume
    return abs(va-vb)<=1e-4*vb and np.max(np.abs(np.array(a.bbox)-np.array(b.bbox)))<.005
