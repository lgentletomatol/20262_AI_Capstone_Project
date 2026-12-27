from core import *
A={}
def act(w,kind='edit',last=False):
    def d(f):A[f.__name__]=(f,w,kind,last);return f
    return d
def frac(t,a,b):return lambda s:nice(s*t.rng.uniform(a,b)/2)
def V(t):return t.s.model.volume
def ax3(a,sg=1):
    z=[0,0,0];z[a]=sg;return z
def uv(a):return [i for i in range(3) if i!=a]
# ---------- additive
@act(5)
def boss(t):
    f,a,sg,n,p,how,r=t.spot(frac(t,.12,.4));h=nice(t.scale*t.rng.uniform(.04,.25));v=V(t);w,_=t.where(f,a,p,how)
    k=t.do('create_sketch',plane=f.id,offset=0);t.do('sketch_circle',sketch=t.ref(k,'sketch'),center=r4(p),diameter=num(2*r))
    t.do('extrude',sketch=t.ref(k,'sketch'),profiles=[0],operation='join',direction='positive',extent='distance',distance=h)
    t.close(v,math.pi*r*r*h);t.gbool(t.cyl(p-n*.05*h,n,r,1.05*h),'join');t.used.add(f.id)
    t.text.append(t.say(f'{{add|create|extrude|build}} a {{round boss|cylindrical boss|cylindrical post}} {{{2*r:g} mm in diameter and {h:g} mm tall|with a diameter of {2*r:g} mm and a height of {h:g} mm|(Ø{2*r:g} x {h:g} mm)}} {w}'))
def rect(t,lo,hi,asp):
    q={}
    def rad(s):
        x=nice(s*t.rng.uniform(lo,hi));y=nice(x*t.rng.uniform(*asp));q['d']=(x,y);return math.hypot(x,y)/2
    f,a,sg,n,p,how,_=t.spot(rad);x,y=q['d'];u,v=uv(a)
    if t.rng.random()<.5:x,y=y,x
    c1,c2=p.copy(),p.copy();c1[u]-=x/2;c2[u]+=x/2;c1[v]-=y/2;c2[v]+=y/2
    b,d=c1.copy(),c2.copy();b[u]=c2[u];d[u]=c1[u];return f,a,sg,n,p,how,x,y,u,v,[c1,b,c2,d]
@act(4)
def pad(t,asp=(.45,1),noun='{rectangular boss|rectangular pad|raised rectangular block}',hh=(.03,.18)):
    f,a,sg,n,p,how,x,y,u,v,c=rect(t,.15,.45,asp);h=nice(t.scale*t.rng.uniform(*hh));v0=V(t);w,_=t.where(f,a,p,how)
    k=t.do('create_sketch',plane=f.id,offset=0);t.do('sketch_rectangle',sketch=t.ref(k,'sketch'),corner1=r4(c[0]),corner2=r4(c[2]))
    t.do('extrude',sketch=t.ref(k,'sketch'),profiles=[0],operation='join',direction='positive',extent='distance',distance=h)
    t.close(v0,x*y*h);t.gbool(prism([q-n*.05*h for q in c],n*1.05*h),'join');t.used.add(f.id)
    t.text.append(t.say(f'{{add|create|extrude}} a {noun} {{measuring {x:g} mm in {AX[u]} by {y:g} mm in {AX[v]} and {h:g} mm high|{x:g} mm ({AX[u]}) x {y:g} mm ({AX[v]}) x {h:g} mm high}} {w}'))
@act(3)
def rib(t):pad(t,(.08,.2),'{thin rib|stiffening rib|narrow rib}',(.05,.25))
@act(3)
def polyboss(t,cut=False):
    k=t.rng.choice([3,5,6,6,6,8]);f,a,sg,n,p,how,r=t.spot(frac(t,.15,.4));h=nice(t.scale*t.rng.uniform(.04,.18));v0=V(t);u,_=uv(a);w,_=t.where(f,a,p,how)
    if t.rng.random()<.5 and k%2==0:ins=False;rv=r/math.cos(math.pi/k);sz=f'{2*r:g} mm across flats'
    else:ins=True;rv=r;sz=f'inscribed in a {2*r:g} mm diameter circle'
    s=t.do('create_sketch',plane=f.id,offset=0);t.do('sketch_polygon',sketch=t.ref(s,'sketch'),center=r4(p),sides=k,radius=num(r),inscribed=ins,angle=0)
    t.do('extrude',sketch=t.ref(s,'sketch'),profiles=[0],operation='cut' if cut else 'join',direction='negative' if cut else 'positive',extent='distance',distance=h)
    area=k/2*rv*rv*math.sin(2*math.pi/k);t.close(v0,area*h*(-1 if cut else 1));e1=np.eye(3)[u];e2=np.cross(n,e1)
    pts=[p+rv*(math.cos(2*math.pi*j/k)*e1+math.sin(2*math.pi*j/k)*e2) for j in range(k)]
    t.gbool(prism([q+(n if cut else -n)*.05*h for q in pts],(-n if cut else n)*1.05*h),'cut' if cut else 'join');t.used.add(f.id)
    nm={3:'triangular',5:'pentagonal',6:'{hexagonal|hex}',8:'octagonal'}[k];art='an' if k==8 else 'a';vx=f'one corner pointing toward +{AX[u]}'
    t.text.append(t.say((f'{{cut|mill|machine}} {art} {nm} {{pocket|recess}} {h:g} mm deep, {sz}, with {vx}, {w}' if cut else f'{{add|create|extrude}} {art} {nm} boss {h:g} mm high, {sz}, with {vx}, {w}')))
@act(3)
def polypocket(t):polyboss(t,True)
@act(3)
def ring_wall(t,cut=False):
    f,a,sg,n,p,how,r=t.spot(frac(t,.2,.5));q=nice(r*t.rng.uniform(.5,.85));need(q<r*.93);h=nice(t.scale*t.rng.uniform(.03,.15));v0=V(t);w,_=t.where(f,a,p,how)
    k=t.do('create_sketch',plane=f.id,offset=0)
    for x in (r,q):t.do('sketch_circle',sketch=t.ref(k,'sketch'),center=r4(p),diameter=num(2*x))
    t.do('extrude',sketch=t.ref(k,'sketch'),profiles=[0],operation='cut' if cut else 'join',direction='negative' if cut else 'positive',extent='distance',distance=h)
    t.close(v0,math.pi*(r*r-q*q)*h*(-1 if cut else 1));m=-n if cut else n
    t.gbool(boolean(t.cyl(p-m*.05*h,m,r,1.05*h),t.cyl(p-m*h,m,q,3*h),'cut'),'cut' if cut else 'join');t.used.add(f.id)
    t.text.append(t.say((f'{{cut|machine}} {{an annular groove|a ring-shaped groove}} {h:g} mm deep' if cut else f'{{add|create|extrude}} {{a ring-shaped wall|an annular collar|a circular rim}} {h:g} mm high')+f' with {{an outer diameter of {2*r:g} mm and an inner diameter of {2*q:g} mm|OD {2*r:g} mm and ID {2*q:g} mm}} {w}'))
@act(3)
def ring_groove(t):ring_wall(t,True)
@act(3)
def cone_boss(t):
    f,a,sg,n,p,how,r=t.spot(frac(t,.18,.42));q=nice(r*t.rng.uniform(.4,.8));need(q<r*.95);h=nice(t.scale*t.rng.uniform(.05,.2));v0=V(t);w,_=t.where(f,a,p,how)
    s1=t.do('create_sketch',plane=f.id,offset=0);t.do('sketch_circle',sketch=t.ref(s1,'sketch'),center=r4(p),diameter=num(2*r))
    s2=t.do('create_sketch',plane=f.id,offset=h);t.do('sketch_circle',sketch=t.ref(s2,'sketch'),center=r4(p+n*h),diameter=num(2*q))
    b=t.do('loft_body',sketches=[t.ref(s1,'sketch'),t.ref(s2,'sketch')],profiles=[0,0],ruled=True);t.join(b,'join')
    t.close(v0,math.pi*h*(r*r+r*q+q*q)/3)
    c=f.key['c'];pe=p.astype(float).copy();pe[a]=c[a];t.gbool(primitive('cone',pe,[r,q,h],n),'join');t.used.add(f.id)
    t.text.append(t.say(f'{{add|build|loft}} a {{tapered|conical|frustum-shaped}} boss {h:g} mm high that {{narrows|tapers}} from {{Ø|diameter }}{2*r:g} mm at its base to {{Ø|diameter }}{2*q:g} mm at the top, {w}'))
@act(3)
def dome(t,cut=False):
    f,a,sg,n,p,how,r=t.spot(frac(t,.12,.36));v0=V(t);w,_=t.where(f,a,p,how)
    b=t.do('create_body',kind='sphere',origin=r4(p),size=[num(r),0,0],axis=[0,0,1]);t.join(b,'cut' if cut else 'join')
    t.close(v0,2/3*math.pi*r**3*(-1 if cut else 1),6e-3);pe=p.astype(float).copy();pe[a]=f.key['c'][a]
    t.gbool(primitive('sphere',pe,[r,0,0],[1,0,0]),'cut' if cut else 'join');t.used.add(f.id)
    t.text.append(t.say(f'{{cut|machine}} a {{hemispherical dimple|spherical recess}} of radius {r:g} mm {w}' if cut else f'{{add|place}} a {{hemispherical dome|half-sphere bump}} of radius {r:g} mm {w}'))
@act(3)
def dimple(t):dome(t,True)
@act(4)
def standoff(t):
    f,a,sg,n,p,how,r=t.spot(frac(t,.18,.4));h=nice(t.scale*t.rng.uniform(.06,.22));q=nice(r*t.rng.uniform(.35,.65));need(q<.8*r);thru=t.rng.random()<.4;v0=V(t);w,_=t.where(f,a,p,how)
    k=t.do('create_sketch',plane=f.id,offset=0);t.do('sketch_circle',sketch=t.ref(k,'sketch'),center=r4(p),diameter=num(2*r))
    t.do('extrude',sketch=t.ref(k,'sketch'),profiles=[0],operation='join',direction='positive',extent='distance',distance=h);v1=V(t);t.close(v0,math.pi*r*r*h)
    top={'$select':dict(kind='face',where=dict(surface='plane',centroid=r4(p+n*h)),tolerance=.001,expect_count=1)};d=nice(h*t.rng.uniform(.4,.9));need(d<h)
    t.do('hole',face=top,centers=[r4(p+n*h)],diameter=num(2*q),extent='all' if thru else 'distance',depth=0 if thru else d)
    if not thru:t.close(v1,-math.pi*q*q*d)
    else:need(v1-V(t)>math.pi*q*q*h*1.02)
    t.gbool(t.cyl(p-n*.05*h,n,r,1.05*h),'join');t.gbool(t.cyl(p+n*(h+1),-n,q,1+(d if not thru else h+2*t.scale)),'cut');t.used.add(f.id)
    hole=f'a {2*q:g} mm hole through the boss and the part' if thru else f'a {2*q:g} mm blind hole {d:g} mm deep from its top'
    t.text.append(t.say(f'{{add|create|build}} a {{standoff|screw boss|mounting post}} {w}: {{outer diameter|OD}} {2*r:g} mm, height {h:g} mm, with {hole}{{| on the same axis}}'))
@act(3)
def boss_finish(t):
    f,a,sg,n,p,how,r=t.spot(frac(t,.15,.35));h=nice(t.scale*t.rng.uniform(.08,.2));c=nice(min(r,h)*t.rng.uniform(.1,.25));need(c<.4*min(r,h));base_=t.rng.random()<.5;v0=V(t);w,_=t.where(f,a,p,how)
    need(not base_ or t.on(f,t.ring(p,a,(r+c)*1.08)))
    k=t.do('create_sketch',plane=f.id,offset=0);t.do('sketch_circle',sketch=t.ref(k,'sketch'),center=r4(p),diameter=num(2*r))
    e=t.do('extrude',sketch=t.ref(k,'sketch'),profiles=[0],operation='join',direction='positive',extent='distance',distance=h)
    top={'$select':dict(kind='face',where=dict(surface='plane',centroid=r4(p+n*h)),tolerance=.001,expect_count=1)}
    kind='fillet' if base_ or t.rng.random()<.4 else 'chamfer';t.do(kind,edges=[[t.new(e,'boss'),f.id]] if base_ else [[top,'*']],**{'radius' if kind=='fillet' else 'distance':c})
    pe=p.astype(float);pe[a]=f.key['c'][a];sh=boolean(t.g.model.shape,primitive('cylinder',pe-n*.05*h,[r,0,1.05*h],n),'join')
    if kind=='chamfer':
        t.close(v0,math.pi*r*r*h-(math.pi*r*r*c-math.pi*c*(r*r+r*(r-c)+(r-c)**2)/3));cut=boolean(t.cyl(pe+n*(h-c),n,2*r,2*c),primitive('cone',pe+n*(h-c),[r,r-c,c],n),'cut');sh=boolean(sh,cut,'cut')
        t.gset(sh)
    else:
        s=(1-math.pi/4)*c*c;x=c*(1-(10-3*math.pi)/(12-3*math.pi)) ;off=(10-3*math.pi)/(12-3*math.pi)*c
        cen=c-off if False else c*(1-(10-3*math.pi)/(3*(4-math.pi)))
        cen=c*(1-(2/(3*(4-math.pi)))) if True else cen
        dist=(c-cen);t.close(v0,math.pi*r*r*h+(2*math.pi*(r+dist)*s if base_ else -2*math.pi*(r-dist)*s),4e-3)
        t.gset(t.s.model.shape);t.indep=False
    t.used.add(f.id);fin={'fillet':f'an R{c:g} mm fillet','chamfer':f'a {c:g} mm chamfer'}[kind]
    t.text.append(t.say(f'{{add|create}} a {{cylindrical|round}} boss (Ø{2*r:g} x {h:g} mm high) {w}, {{with {fin}|and put {fin}}} '+('{where it meets the face|around its base}' if base_ else '{on its top edge|around the top rim}')))
@act(3)
def handle(t):
    f,a,sg,n,p,how,x,y,u,v,c=rect(t,.3,.65,(.05,.12));r=nice(t.scale*t.rng.uniform(.012,.035));L=max(x,y);w=u if x>y else v;h=L/2;need(L>6*r)
    e=np.zeros(3);e[w]=h;need(all(t.on(f,t.ring(z,a,1.2*r)) for z in (p-e,p+e)));v0=V(t);nm,_=t.where(f,a,p,how)
    path=t.do('create_path',kind='arc',points=[r4(p-e),r4(p+n*h),r4(p+e)],closed=False);k=t.do('create_sketch_frame',origin=r4(p-e),normal=[int(z) for z in n],x_direction=ax3(w))
    t.do('sketch_circle',sketch=t.ref(k,'sketch'),center=r4(p-e),diameter=num(2*r));b=t.do('sweep_path',sketch=t.ref(k,'sketch'),profile=0,path=t.ref(path,'geometry'),frenet=False);t.join(b,'join')
    t.close(v0,math.pi*r*r*math.pi*h,2e-2)
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus as M
    pe=p.astype(float);pe[a]=f.key['c'][a];e/=h;t.gbool(M(gp_Ax2(gp_Pnt(*pe),gp_Dir(*np.cross(e,n)),gp_Dir(*e)),h,r,math.pi).Shape(),'join');t.used.add(f.id)
    t.text.append(t.say(f'{{add|sweep}} a {{semicircular handle|half-ring grab handle|arched handle}} {{made from a {2*r:g} mm round bar|with a {2*r:g} mm circular cross-section}} {nm}: the two feet are {L:g} mm apart along {AX[w]} (center to center) and the bar follows a semicircle of radius {h:g} mm'))
@act(3)
def profile(t):
    f,a,sg,n,p,how,x,y,u,v,c=rect(t,.2,.5,(.6,1));kind=t.rng.choice(['L','T','cross','U']);w=nice(min(x,y)*t.rng.uniform(.2,.33));cut=t.rng.random()<.5;h=nice(t.scale*t.rng.uniform(.03,.15))
    X,Y=x/2,y/2;q=w/2
    P2={'L':[(-X,-Y),(X,-Y),(X,-Y+w),(-X+w,-Y+w),(-X+w,Y),(-X,Y)],'T':[(-X,Y-w),(-q,Y-w),(-q,-Y),(q,-Y),(q,Y-w),(X,Y-w),(X,Y),(-X,Y)],'cross':[(-q,-Y),(q,-Y),(q,-q),(X,-q),(X,q),(q,q),(q,Y),(-q,Y),(-q,q),(-X,q),(-X,-q),(-q,-q)],'U':[(-X,-Y),(X,-Y),(X,Y),(X-w,Y),(X-w,-Y+w),(-X+w,-Y+w),(-X+w,Y),(-X,Y)]}[kind]
    pts=[]
    for i,j in P2:z=p.astype(float).copy();z[u]+=i;z[v]+=j;pts.append(np.array(r4(z)))
    area=abs(sum(P2[i-1][0]*P2[i][1]-P2[i][0]*P2[i-1][1] for i in range(len(P2))))/2;v0=V(t);nm,_=t.where(f,a,p,how);k=t.do('create_sketch',plane=f.id,offset=0);t.do('sketch_polyline',sketch=t.ref(k,'sketch'),points=[r4(z) for z in pts])
    t.do('extrude',sketch=t.ref(k,'sketch'),profiles=[0],operation='cut' if cut else 'join',direction='negative' if cut else 'positive',extent='distance',distance=h);t.close(v0,area*h*(-1 if cut else 1))
    m=-n if cut else n;t.gbool(prism([z-m*.05*h for z in pts],m*1.05*h),'cut' if cut else 'join');t.used.add(f.id)
    ori={'L':f'the corner of the L at the -{AX[u]}/-{AX[v]} side','T':f'the crossbar at the +{AX[v]} side','cross':f'arms parallel to {AX[u]} and {AX[v]}','U':f'the open side facing +{AX[v]}'}[kind];nmk={'L':'L-shaped','T':'T-shaped','cross':'cross-shaped','U':'U-shaped'}[kind]
    act_=f'{{cut|mill}} a {nmk} {{pocket|recess}} {h:g} mm deep' if cut else f'{{add|extrude}} a {nmk} {{boss|raised pad}} {h:g} mm high'
    t.text.append(t.say(f'{act_} {nm}; its outline is {x:g} mm in {AX[u]} by {y:g} mm in {AX[v]} overall (centered on that point), the legs are {w:g} mm wide, with {ori}'))
@act(3)
def stepped_post(t):
    f,a,sg,n,p,how,r=t.spot(frac(t,.2,.4));q=nice(r*t.rng.uniform(.45,.8));need(q<.92*r);h1,h2=nice(t.scale*t.rng.uniform(.03,.12)),nice(t.scale*t.rng.uniform(.04,.15));u,_=uv(a);e=np.eye(3)[u];v0=V(t);nm,_=t.where(f,a,p,how)
    k=t.do('create_sketch_frame',origin=r4(p),normal=[int(round(z)) for z in np.cross(e,n)],x_direction=ax3(u));pts=[p,p+e*r,p+e*r+n*h1,p+e*q+n*h1,p+e*q+n*(h1+h2),p+n*(h1+h2)]
    t.do('sketch_polyline',sketch=t.ref(k,'sketch'),points=[r4(z) for z in pts]);b=t.do('revolve_body',sketch=t.ref(k,'sketch'),profile=0,axis_point=r4(p),axis_direction=[int(z) for z in n],angle=360);t.join(b,'join');t.close(v0,math.pi*(r*r*h1+q*q*h2))
    t.gbool(t.cyl(p-n*.05*h1,n,r,1.05*h1),'join');t.gbool(t.cyl(p,n,q,h1+h2),'join');t.used.add(f.id)
    t.text.append(t.say(f'{{add|revolve}} a {{stepped post|two-diameter turned post|stepped cylindrical boss}} {nm}: the lower section is Ø{2*r:g} mm and {h1:g} mm high, the upper section is Ø{2*q:g} mm and {h2:g} mm high'))
@act(3)
def spline_pad(t):
    f,a,sg,n,p,how,r=t.spot(frac(t,.2,.45));cut=t.rng.random()<.5;h=nice(t.scale*t.rng.uniform(.03,.12));u,v=uv(a);k_=t.rng.choice([5,6,8]);pts=[]
    for j in range(k_):
        z=p.astype(float).copy();s=r*t.rng.uniform(.65,.95);z[u]+=s*math.cos(2*math.pi*j/k_);z[v]+=s*math.sin(2*math.pi*j/k_);pts.append([num(round(x,2)) if i!=a else num(x) for i,x in enumerate(z)])
    v0=V(t);nm=t.face_name(f);k=t.do('create_sketch',plane=f.id,offset=0);t.do('sketch_spline',sketch=t.ref(k,'sketch'),points=pts);t.do('extrude',sketch=t.ref(k,'sketch'),profiles=[0],operation='cut' if cut else 'join',direction='negative' if cut else 'positive',extent='distance',distance=h)
    area=abs(V(t)-v0)/h;P2=[(z[u],z[v]) for z in pts];pa=abs(sum(P2[i-1][0]*P2[i][1]-P2[i][0]*P2[i-1][1] for i in range(k_)))/2;need(pa<area<1.6*pa);need((V(t)<v0)==cut);t.gset(t.s.model.shape);t.indep=False;t.used.add(f.id)
    t.text.append(t.say((f'{{cut|mill}} a {{freeform|smooth free-form}} pocket {h:g} mm deep into {nm}' if cut else f'{{add|extrude}} a {{freeform|smooth free-form}} pad {h:g} mm high on {nm}')+' whose outline is a closed smooth spline through '+', '.join(fmt(z) for z in pts)))
@act(2)
def constrained_pad(t):
    f,a,sg,n,p,how,x,y,u,v,c=rect(t,.2,.45,(.3,1));need(how!='center' or 1);h=nice(t.scale*t.rng.uniform(.03,.15));v0=V(t);nm,_=t.where(f,a,p,how);org=np.zeros(3);k=t.do('create_sketch',plane=f.id,offset=0)
    sk=t.s._sketch(t.res[k]['sketch']);loc=[list(map(float,q)) for q in sk._uv(np.array(c,float))]
    pts=[r4(q) for q in loc];w1,w2=[num(np.linalg.norm(np.array(pts[i])-pts[j])) for i,j in ((0,1),(1,2))]
    C=[dict(kind='fixed',indices=[0],values=pts[0])]+[dict(kind='horizontal' if abs(pts[i][1]-pts[j][1])<1e-6 else 'vertical',indices=[i,j],values=[]) for i,j in ((0,1),(1,2),(2,3),(3,0))][:3]+[dict(kind='distance',indices=[0,1],values=[w1]),dict(kind='distance',indices=[1,2],values=[w2]),dict(kind='vertical' if abs(pts[3][0]-pts[0][0])<1e-6 else 'horizontal',indices=[3,0],values=[])]
    t.do('constrained_polygon',sketch=t.ref(k,'sketch'),points=pts,constraints=C);t.do('extrude',sketch=t.ref(k,'sketch'),profiles=[0],operation='join',direction='positive',extent='distance',distance=h);t.close(v0,x*y*h)
    t.gbool(prism([q-n*.05*h for q in c],n*1.05*h),'join');t.used.add(f.id)
    t.text.append(t.say(f'{{add|create}} a rectangular pad {x:g} mm ({AX[u]}) x {y:g} mm ({AX[v]}) x {h:g} mm high {nm}, {{using a fully constrained sketch (horizontal, vertical and distance constraints)|with its profile driven by geometric and distance constraints}}'))
# ---------- subtractive
@act(6)
def drill(t,k=1):
    f,a,sg,n,p,how,r=t.spot(frac(t,.08,.3));thru=t.rng.random()<.5;d=nice(t.scale*t.rng.uniform(.04,.25));v0=V(t);w,_=t.where(f,a,p,how)
    t.do('hole',face=f.id,centers=[r4(p)],diameter=num(2*r),extent='all' if thru else 'distance',depth=0 if thru else d)
    if not thru:t.close(v0,-math.pi*r*r*d)
    t.gbool(t.cyl(p+n,-n,r,1+(d if not thru else 3*t.scale)),'cut');t.used.add(f.id)
    t.text.append(t.say(f'{{drill|make|bore}} a {2*r:g} mm {{hole all the way through|through-hole}} {w}' if thru else f'{{drill|bore}} a blind hole {{Ø{2*r:g} mm, {d:g} mm deep,|{2*r:g} mm in diameter and {d:g} mm deep}} {w}'))
@act(6)
def drill_many(t):
    mode=t.rng.choice(['row','pair','corners','bolt','bolt']);q={}
    def rad(s):q['R']=nice(s*t.rng.uniform(.18,.38));q['r']=nice(q['R']*t.rng.uniform(.08,.22));return q['R']+q['r']
    f,a,sg,n,p,how,_=t.spot(rad);R_,r=q['R'],q['r'];u,v=uv(a);need(r>0 and r*2<R_)
    e1,e2=np.eye(3)[u],np.eye(3)[v]
    if mode=='pair':off=[(-R_,0),(R_,0)];d=f'two {2*r:g} mm holes spaced {2*R_:g} mm apart along {AX[u]}, symmetric about the point'
    elif mode=='row':
        k=t.rng.choice([3,4,5]);sp=nice(2*R_/(k-1));need(sp>2.4*r and sp*(k-1)/2<=R_*1.04);off=[((j-(k-1)/2)*sp,0) for j in range(k)];d=f'a row of {k} holes, Ø{2*r:g} mm, spaced {sp:g} mm apart along {AX[u]} and centered on the point'
    elif mode=='corners':
        x=nice(R_*1.3);y=nice(R_*t.rng.uniform(.8,1.3));need(math.hypot(x,y)/2<=R_);off=[(i*x/2,j*y/2) for i in(-1,1) for j in(-1,1)];d=f'four {2*r:g} mm holes on a rectangular layout {x:g} mm ({AX[u]}) by {y:g} mm ({AX[v]}), centered on the point'
    else:
        k=t.rng.choice([3,4,5,6,8]);need(2*R_*math.sin(math.pi/k)>2.4*r);off=[(R_*math.cos(2*math.pi*j/k),R_*math.sin(2*math.pi*j/k)) for j in range(k)];d=f'{k} equally spaced {2*r:g} mm holes on a {2*R_:g} mm bolt circle, the first one toward +{AX[u]}'
    pts=[np.array(r4(p+x*e1+y*e2)) for x,y in off];need(all(t.on(f,[z]) for z in pts));thru=t.rng.random()<.55;h=nice(t.scale*t.rng.uniform(.04,.18));v0=V(t);w,_=t.where(f,a,p,how)
    t.do('hole',face=f.id,centers=[r4(z) for z in pts],diameter=num(2*r),extent='all' if thru else 'distance',depth=0 if thru else h)
    if not thru:t.close(v0,-len(pts)*math.pi*r*r*h)
    for z in pts:t.gbool(t.cyl(z+n,-n,r,1+(h if not thru else 3*t.scale)),'cut')
    t.used.add(f.id);d=d.replace('about the point','about the reference point').replace('on the point','on the reference point')
    t.text.append(t.say(f'{{drill|machine}} {d}, {{all through the part|through all}}; the reference point is {w}' if thru else f'{{drill|machine}} {d}, each {h:g} mm deep; the reference point is {w}'))
@act(4)
def counterbore(t):
    f,a,sg,n,p,how,r=t.spot(frac(t,.18,.4));d=nice(t.scale*t.rng.uniform(.03,.12));q=nice(r*t.rng.uniform(.4,.65));need(q<.85*r);v0=V(t);w,_=t.where(f,a,p,how)
    t.do('hole',face=f.id,centers=[r4(p)],diameter=num(2*r),extent='distance',depth=d);t.close(v0,-math.pi*r*r*d);v1=V(t)
    fl={'$select':dict(kind='face',where=dict(surface='plane',centroid=r4(p-n*d)),tolerance=.001,expect_count=1)}
    t.do('hole',face=fl,centers=[r4(p-n*d)],diameter=num(2*q),extent='all',depth=0);need(V(t)<v1)
    t.gbool(t.cyl(p+n,-n,q,3*t.scale),'cut');t.gbool(t.cyl(p+n,-n,r,1+d),'cut');t.used.add(f.id)
    t.text.append(t.say(f'{{make|machine|drill}} a counterbored through-hole {w}: {{{2*q:g} mm through, with a {2*r:g} mm counterbore {d:g} mm deep|counterbore Ø{2*r:g} x {d:g} mm deep, through diameter {2*q:g} mm}}'))
@act(4)
def hole_edge(t):
    f,a,sg,n,p,how,r=t.spot(frac(t,.12,.35));c=nice(r*t.rng.uniform(.12,.35));need(t.on(f,t.ring(p,a,(r+c)*1.08)));d=nice(t.scale*t.rng.uniform(.08,.25));need(d>2*c);thru=t.rng.random()<.5;v0=V(t);w,_=t.where(f,a,p,how)
    k=t.do('hole',face=f.id,centers=[r4(p)],diameter=num(2*r),extent='all' if thru else 'distance',depth=0 if thru else d);v1=V(t)
    fil=t.rng.random()<.3;t.do('fillet' if fil else 'chamfer',edges=[[t.new(k,'hole'),f.id]],**{'radius' if fil else 'distance':c})
    if not fil:t.close(v1,-(math.pi*c*(r*r+r*(r+c)+(r+c)**2)/3-math.pi*r*r*c),6e-3)
    pe=p.astype(float);pe[a]=f.key['c'][a]
    t.gbool(t.cyl(pe+n,-n,r,1+(d if not thru else 3*t.scale)),'cut')
    if fil:t.g.fillet([[max((x.id for x in t.g.model.features if x.kind=='hole' and np.linalg.norm(np.array(x.params['entry_center'])-pe)<.01 and abs(x.params['diameter']-2*r)<.01),default='none'),f.id]],c)
    else:t.gbool(primitive('cone',pe,[r+c,r,c],-n),'cut')
    t.used.add(f.id);fin=f'an R{c:g} mm fillet' if fil else f'a {c:g} mm x 45° chamfer'
    t.text.append(t.say(f'{{drill|make}} a {2*r:g} mm '+('through-hole' if thru else f'hole {d:g} mm deep')+f' {w} and {{break|finish}} its {{entry edge|opening}} with {fin}'))
ISO={3:.5,4:.7,5:.8,6:1,8:1.25,10:1.5,12:1.75,16:2}
@act(2.5,'edit',True)
def tapped(t):
    m=t.rng.choice([k for k in ISO if .03*t.scale<k<.4*t.scale] or [0]);need(m,'M');pit=ISO[m];f,a,sg,n,p,how,_=t.spot(m/2);d=nice(pit*t.rng.uniform(4,7));v0=V(t);w,_=t.where(f,a,p,how);dr=num(m-pit);left=t.rng.random()<.15
    k=t.do('hole',face=f.id,centers=[r4(p)],diameter=dr,extent='distance',depth=d);t.close(v0,-math.pi*dr*dr/4*d)
    t.do('thread',face=t.new(k,'hole'),nominal_diameter=m,pitch=pit,hand='left' if left else 'right',length=0)
    th=[x for x in t.s.model.features if x.kind=='thread' and x.id not in t.first];need(len(th)==1,'thread');q=th[0].params;need(abs(q['nominal_diameter']-m)<.02*m and abs(q['pitch']-pit)<.02*pit and q['hand']==('left' if left else 'right') and q['internal'],'thread spec');t.spec={k:q[k] for k in q if isinstance(q[k],(int,float,str,bool))}
    t.gset(t.s.model.shape);t.indep=False;t.used.add(f.id);t.thread=dict(m=m,pitch=pit,left=left)
    t.text.append(t.say(f'{{add|make|cut}} {{an M{m} tapped hole|a threaded M{m} hole}} ({{coarse pitch {pit:g} mm|M{m}x{pit:g}}}{", left-hand" if left else ""}) {w}, {{drilled Ø{dr:g} mm to a depth of {d:g} mm and threaded over its full length|{d:g} mm deep, full-length thread, {dr:g} mm tap drill}}'))
@act(5)
def pocket(t):
    f,a,sg,n,p,how,x,y,u,v,c=rect(t,.2,.6,(.35,1));h=nice(t.scale*t.rng.uniform(.03,.18));v0=V(t);w,_=t.where(f,a,p,how);thru=t.rng.random()<.25
    k=t.do('create_sketch',plane=f.id,offset=0);t.do('sketch_rectangle',sketch=t.ref(k,'sketch'),corner1=r4(c[0]),corner2=r4(c[2]))
    t.do('extrude',sketch=t.ref(k,'sketch'),profiles=[0],operation='cut',direction='negative',extent='all' if thru else 'distance',distance=0 if thru else h)
    if not thru:t.close(v0,-x*y*h)
    t.gbool(prism([q+n for q in c],-n*(1+(3*t.scale if thru else h))),'cut');t.used.add(f.id)
    t.text.append(t.say(f'{{cut|mill|machine}} a rectangular {{window through the whole part|opening all the way through}}, {x:g} mm in {AX[u]} by {y:g} mm in {AX[v]}, {w}' if thru else f'{{cut|mill|machine}} a rectangular {{pocket|recess}}, {x:g} mm in {AX[u]} by {y:g} mm in {AX[v]} and {h:g} mm deep, {w}'))
@act(4)
def slot(t):
    f,a,sg,n,p,how,x,y,u,v,c=rect(t,.25,.55,(.12,.35));r=min(x,y)/2;L=max(x,y);w_=u if x>=y else v;need(L>3*r);h=nice(t.scale*t.rng.uniform(.03,.15));v0=V(t);w,_=t.where(f,a,p,how)
    e=np.zeros(3);e[w_]=L/2-r;o=np.zeros(3);o[u if w_==v else v]=r;e1,e2=np.array(r4(p-e)),np.array(r4(p+e));need(t.on(f,t.ring(e1,a,r)+t.ring(e2,a,r)))
    t.do('hole',face=f.id,centers=[r4(e1),r4(e2)],diameter=num(2*r),extent='distance',depth=h);k=t.do('create_sketch',plane=f.id,offset=0)
    t.do('sketch_rectangle',sketch=t.ref(k,'sketch'),corner1=r4(e1-o),corner2=r4(e2+o));t.do('extrude',sketch=t.ref(k,'sketch'),profiles=[0],operation='cut',direction='negative',extent='distance',distance=h)
    t.close(v0,-(math.pi*r*r+2*r*(L-2*r))*h);z=[e1-o,e1+o,e2+o,e2-o]
    t.gbool(prism([q+n for q in z],-n*(1+h)),'cut');[t.gbool(t.cyl(q+n,-n,r,1+h),'cut') for q in (e1,e2)];t.used.add(f.id)
    t.text.append(t.say(f'{{cut|mill}} {{an obround slot|a slot with rounded ends}} {w}, {L:g} mm long overall along {AX[w_]}, {2*r:g} mm wide and {h:g} mm deep'))
@act(4)
def channel(t):
    z=[q for q in t.planes() if abs(q[0].key['c'][q[1]]-(t.hi if q[2]>0 else t.lo)[q[1]])<1e-4*t.scale];need(z);f,a,sg=t.rng.choice(z);u,v=uv(a)
    if t.rng.random()<.5:u,v=v,u
    wd=nice(t.size[v]*t.rng.uniform(.1,.3));h=nice(t.size[a]*t.rng.uniform(.08,.3));mid=num(t.rng.choice([(t.lo[v]+t.hi[v])/2]*2+[t.lo[v]+t.size[v]*t.rng.uniform(.3,.7)]));m=nice(max(1,t.scale*.02))
    lo=np.zeros(3);hi=np.zeros(3);lo[u]=t.lo[u]-m;hi[u]=t.hi[u]+m;lo[v]=mid-wd/2;hi[v]=mid+wd/2;top=f.params['centroid'][a]
    lo[a],hi[a]=(top-h,top+m) if sg>0 else (top-m,top+h);lo=np.array(r4(lo));sz=r4(hi-lo);v0=V(t);nm=t.face_name(f)
    b=t.do('create_body',kind='box',origin=r4(lo),size=sz,axis=[0,0,1]);t.join(b,'cut');need(v0*.995>V(t)>v0*.4)
    c=[lo,lo+[sz[0],0,0],lo+[sz[0],sz[1],0],lo+[0,sz[1],0]];t.gbool(prism(c,[0,0,sz[2]]),'cut');t.used.add(f.id)
    t.text.append(t.say(f'{{cut|mill}} a straight {{channel|groove}} across {nm}, running {{the full length|end to end}} along {AX[u]}: {wd:g} mm wide, {h:g} mm deep, centered at {AX[v]}={mid:g}'))
@act(3)
def notch(t):
    sg=[t.rng.choice([-1,1]) for _ in AX];d=[nice(s*t.rng.uniform(.12,.35)) for s in t.size];m=nice(max(1,.02*t.scale));lo=[];sz=[];thru=t.rng.randrange(4)
    for i in range(3):
        if i==thru:lo.append(t.lo[i]-m);sz.append(t.size[i]+2*m)
        else:lo.append(t.hi[i]-d[i] if sg[i]>0 else t.lo[i]-m);sz.append(d[i]+m)
    lo,sz=r4(lo),r4(sz);v0=V(t);b=t.do('create_body',kind='box',origin=lo,size=sz,axis=[0,0,1]);t.join(b,'cut');need(v0*.998>V(t)>v0*.5)
    q=np.array(lo,float);t.gbool(prism([q,q+[0,sz[1],0],q+[0,sz[1],sz[2]],q+[0,0,sz[2]]],[sz[0],0,0]),'cut')
    who=[i for i in range(3) if i!=thru];nm=''.join(('+' if sg[i]>0 else '-')+AX[i] for i in who);dim=' x '.join(f'{d[i]:g} mm ({AX[i]})' for i in who);t.whole=True
    t.text.append(t.say(f'{{cut|remove}} a {{rectangular notch|step}} measuring {dim} from the {nm} {"edge" if thru<3 else "corner"} of the bounding box{f", running the full {AX[thru]} length" if thru<3 else ""}'))
@act(3)
def cross_drill(t):
    a=t.rng.randrange(3);u,v=uv(a);r=nice(min(t.size[u],t.size[v])*t.rng.uniform(.06,.2)/2*2)/2;r=num(r);c=np.zeros(3);c[u],c[v]=[num(t.lo[i]+t.size[i]*t.rng.choice([.5,.5,.3,.4,.6,.7])) for i in (u,v)];m=nice(max(1,.02*t.scale));c[a]=t.lo[a]-m
    v0=V(t);b=t.do('create_body',kind='cylinder',origin=r4(c),size=[r,0,num(t.size[a]+2*m)],axis=ax3(a));t.join(b,'cut');need(v0*.998>V(t)>v0*.6)
    e=np.array(c);e[a]=t.hi[a]+2*m;t.gbool(t.cyl(e,ax3(a,-1),r,t.size[a]+4*m),'cut')
    t.text.append(t.say(f'{{drill|bore}} a {2*r:g} mm hole {{straight|all the way}} through the {{whole part|entire body}} parallel to the {AX[a]} axis at {AX[u]}={num(c[u]):g}, {AX[v]}={num(c[v]):g}'));t.whole=True
@act(4)
def pattern(t):
    f,a,sg,n,p,how,x,y,u,v,c=rect(t,.4,.7,(.1,.3));L=max(x,y);w=u if x>=y else v;r=nice(min(x,y)*.3)
    circ=t.rng.random()<.45
    if circ:f,a,sg,n,p,how,R_=t.spot(frac(t,.4,.75));k=t.rng.choice([4,5,6,8,10,12]);q=nice(R_*.75);r=nice(R_*.12);need(2*q*math.sin(math.pi/k)>2.5*r);first=p.astype(float).copy();first[uv(a)[0]]+=q;pts=[p+q*(math.cos(2*math.pi*j/k)*np.eye(3)[uv(a)[0]]+math.sin(2*math.pi*j/k)*np.cross(n,np.eye(3)[uv(a)[0]])) for j in range(k)]
    else:k=t.rng.choice([3,4,5,6]);sp=nice((L-2*r)/(k-1));need(sp>2.4*r and sp*(k-1)+2*r<=L*1.05);first=p.astype(float).copy();first[w]-=sp*(k-1)/2;pts=[first+np.eye(3)[w]*sp*j for j in range(k)]
    need(all(t.on(f,t.ring(z,a,1.05*r)) for z in pts));join=t.rng.random()<.5;h=nice(t.scale*t.rng.uniform(.03,.12));o=nice(max(.5,.02*t.scale));v0=V(t);nm,_=t.where(f,a,p,how)
    st=np.array(r4(first-n*o)) if join else np.array(r4(first-n*h));b=t.do('create_body',kind='cylinder',origin=r4(st),size=[num(r),0,num(h+o)],axis=[int(z) for z in n])
    if circ:b=t.do('pattern_body',body=t.ref(b),count=k,translation=[0,0,0],axis_point=r4(p),axis_direction=[int(z) for z in n],angle=num(360/k))
    else:b=t.do('pattern_body',body=t.ref(b),count=k,translation=r4(np.eye(3)[w]*sp),axis_point=[0,0,0],axis_direction=[0,0,1],angle=0)
    t.join(b,'join' if join else 'cut');t.close(v0,k*math.pi*r*r*h*(1 if join else -1),4e-3)
    for z in pts:t.gbool(t.cyl(z-n*o if join else z+n*o,n if join else -n,r,h+o),'join' if join else 'cut')
    t.used.add(f.id);lay=f'evenly spaced around a {2*q:g} mm circle, starting toward +{AX[uv(a)[0]]}' if circ else f'in a line along {AX[w]} at {sp:g} mm pitch'
    t.text.append(t.say(f'{{pattern|make a pattern of}} {k} '+(f'{{round pins|cylindrical pegs}} (Ø{2*r:g} mm, {h:g} mm tall)' if join else f'{{blind holes|round recesses}} (Ø{2*r:g} mm, {h:g} mm deep)')+f' {lay}; the pattern center is {nm}'))
@act(3)
def shaft_groove(t):
    z=t.feats('boss');z=[f for f in z if f.params['height']>.12*t.scale and max(abs(np.array(f.params['axis_out'])))>1-1e-9];need(z);f=t.rng.choice(z);d=np.array(f.params['axis_out'],float);a=int(np.argmax(abs(d)));R_=f.params['diameter']/2;H=f.params['height']
    dp=nice(R_*t.rng.uniform(.08,.25));w=nice(H*t.rng.uniform(.08,.25));s=nice(H*t.rng.uniform(.15,.5));need(s+w<H*.95 and dp<.5*R_);top=np.array(f.params['top_center'],float);c=top-d*(s+w);u=uv(a)[0];e=np.eye(3)[u];m=nice(max(.5,.1*R_));v0=V(t)
    nn=np.cross(d,e);k=t.do('create_sketch_frame',origin=r4(c),normal=[int(round(x)) for x in nn],x_direction=ax3(u))
    t.do('sketch_rectangle',sketch=t.ref(k,'sketch'),corner1=r4(c+e*(R_-dp)),corner2=r4(c+e*(R_+m)+d*w));t.do('revolve',sketch=t.ref(k,'sketch'),profiles=[0],operation='cut',axis_point=r4(c),axis_direction=[int(round(x)) for x in d],angle=360)
    t.close(v0,-math.pi*(R_**2-(R_-dp)**2)*w,6e-3);t.gbool(boolean(t.cyl(c,d,R_+m,w),t.cyl(c-d,d,R_-dp,w+2),'cut'),'cut');t.used.add(f.id)
    t.text.append(t.say(f'{{turn|cut}} {{a retaining-ring groove|a circumferential groove}} around {t.feat_name(f)}, {w:g} mm wide and {dp:g} mm deep (radially), with its {{upper edge|near edge}} {s:g} mm below the top of the boss'))
# ---------- modify existing
@act(5)
def push(t):
    z=t.planes();need(z);f,a,sg=t.rng.choice(z);d=nice(t.size[a]*t.rng.uniform(.04,.2))*t.rng.choice([-1,1]);v0=V(t);nm=t.face_name(f)
    t.do('press_pull',faces=[f.id],distance=num(d));need(abs(V(t)-v0-d*f.params['area'])<2e-3*abs(d)*f.params['area'] );t.g.press_pull([f.id],d);t.indep=False
    vals=f'{abs(d):g} mm';t.used.add(f.id)
    t.text.append(t.say(f'{{move|offset|press-pull}} {nm} {{outward|out}} by {vals}{{|, adding material}}' if d>0 else f'{{move|offset|press-pull}} {nm} {{inward|in}} by {vals}{{|, removing material}}'))
@act(6)
def resize_hole(t):
    z=t.feats('hole');need(z,'hole');f=t.rng.choice(z);D=f.params['diameter'];k=t.rng.choice([.6,.75,.85,1.15,1.3,1.5]);N=nice(D*k);need(abs(N-D)>.04*D);v0=V(t);nm=t.feat_name(f);dp=f.params['depth'];d=num((D-N)/2)
    t.do('press_pull',faces=[f.id],distance=d);t.close(v0,-math.pi/4*(N*N-D*D)*dp,5e-3)
    e,b=np.array(f.params['entry_center'],float),np.array(f.params['bottom_center'],float);x=np.array(f.params['axis_out'],float)
    if N>D:t.gbool(t.cyl(b-(x if f.params['through'] else 0),x,N/2,dp+(2 if f.params['through'] else 1)),'cut')
    else:t.g.press_pull([f.id],d);t.indep=False
    t.used.add(f.id);t.text.append(t.say(f'{{change|resize|modify}} {nm} {{to a diameter of {N:g} mm|to Ø{N:g} mm|from Ø{D:g} to Ø{N:g} mm}}{{|, keeping its axis and depth}}'))
def host(t,f):
    e=np.array(f.params['entry_center']);x=np.array(f.params['axis_out'])
    for q,a,sg in t.planes():
        if (q.key['n']@x)>.999 and abs((q.key['c']-e)@x)<2e-4:yield q,a
@act(4)
def move_hole(t):
    z=[(f,q,a) for f in t.feats('hole') for q,a in host(t,f)];need(z,'hole');f,q,a=t.rng.choice(z);u,v=uv(a);D=f.params['diameter'];e=np.array(f.params['entry_center'],float);n=np.array(q.key['n']).round();dv=np.zeros(3)
    ax=t.rng.choice([(u,),(v,),(u,v)])
    for _ in range(12):
        dv=np.zeros(3)
        for i in ax:dv[i]=t.rng.choice([-1,1])*nice(D*t.rng.uniform(.25,1.6))
        c=np.array(r4(e+dv))
        if t.on(q,t.ring(c,a,D/2*1.08)[::2]) or t.on(q,t.ring(c,a,D/2*1.08)[1:2]):break
    thru=f.params['through'];v0=V(t);nm=t.feat_name(f);t.do('delete_faces',faces=[f.id]);need(t.on(q,t.ring(c,a,D/2*1.08)));dp=f.params['depth']
    t.do('hole',face=q.id,centers=[r4(c)],diameter=num(D),extent='all' if thru else 'distance',depth=0 if thru else num(dp));t.close(v0,None) if abs(V(t)-v0)>2e-3*math.pi*D*D/4*dp else None
    need(abs(V(t)-v0)<.3*math.pi*D*D/4*dp)
    t.gbool(t.cyl(e-n*(dp if not thru else dp),n,D/2+1e-5,dp),'join');t.gbool(t.cyl(c+n,-n,D/2,1+(dp if not thru else 3*t.scale)),'cut');need(compare(t.s.model,t.g.model),'MISMATCH');t.gset(t.s.model.shape);t.used|={f.id,q.id}
    t.text.append(t.say(f'{{move|shift|relocate}} {nm} by '+' and '.join(f'{dv[i]:+g} mm in {AX[i]}' for i in ax)+'{, keeping its size and depth| without changing its diameter or depth}'))
@act(3)
def hole_to_bore(t):
    z=[(f,q,a) for f in t.feats('hole') for q,a in host(t,f)];need(z,'hole');f,q,a=t.rng.choice(z);D=f.params['diameter'];e=np.array(f.params['entry_center'],float);n=np.array(q.key['n']).round();c=nice(D*t.rng.uniform(.08,.25))
    need(t.on(q,t.ring(e,a,(D/2+c)*1.08)) and c<.5*f.params['depth']);v0=V(t);nm=t.feat_name(f);fil=t.rng.random()<.35
    t.do('fillet' if fil else 'chamfer',edges=[[f.id,q.id]],**{'radius' if fil else 'distance':c});r=D/2
    if fil:t.g.fillet([[f.id,q.id]],c);t.indep=False
    else:t.close(v0,-(math.pi*c*(r*r+r*(r+c)+(r+c)**2)/3-math.pi*r*r*c),6e-3);t.gbool(primitive('cone',e,[r+c,r,c],-n),'cut')
    t.used|={f.id};t.text.append(t.say(f'{{add|put|apply}} '+(f'an R{c:g} mm fillet' if fil else f'a {c:g} mm {{equal-distance |}}chamfer')+f' {{to the rim of {nm}|around the opening of {nm}}} on {t.face_name(q)}'))
@act(4)
def fill(t):
    k=t.rng.choice(['hole','hole','pocket','fillet','fillet']);z=t.feats(k);need(z,k);f=t.rng.choice(z);v0=V(t);same=[f]
    if k=='fillet':
        q=[g for g in z if abs(g.params['radius']-f.params['radius'])<1e-3];al=[g for g in t.first.values() if g.kind=='fillet' and abs(g.params['radius']-f.params['radius'])<.03*f.params['radius']]
        if 1<len(q)==len(al)<=8:same=q
    ids=[g.id for g in same];t.do('delete_faces',faces=ids);t.g.delete_faces(ids);t.indep=False;dv=V(t)-v0
    if k!='fillet':need(dv>1e-4*v0)
    else:need(abs(dv)>1e-6*v0)
    if len(ids)>1:t.modes.append('desc');nm=t.say(f'{{all|every one of the|all {len(ids)} of the}} {{R{f.params["radius"]:g}|{f.params["radius"]:g} mm radius}} fillets');t.text.append(t.say(f'{{remove|delete}} {nm} {{and restore the sharp edges|so the adjacent faces meet at sharp edges}}'))
    else:
        nm=t.feat_name(f);t.text.append(t.say(f'{{remove|delete}} {nm} {{and extend the neighboring faces until they meet|and restore the sharp edge}}' if k=='fillet' else f'{{fill|close|plug|remove}} {nm} {{so the surface is continuous|completely|and close the opening}}'))
    t.used|=set(ids)
def pairs(t):
    from step_agent import ops
    m=t.s.model;adj=cad.Adjacency(m.shape);own={f.faces[0]:f for f,_,_ in t.planes()};z=collections.defaultdict(list)
    for k,(e,i,j) in adj.edges.items():
        if i in own and j in own and i!=j:z[frozenset((i,j))].append(e)
    return [(own[i],own[j],e) for (i,j),e in ((tuple(k),v) for k,v in z.items()) if len(e)==1 and cad.edge_convexity(e[0],m.face_list[i],m.face_list[j],m.scale)=='convex']
@act(7)
def edge(t):
    z=pairs(t);need(z,'pair');k=t.rng.choice([1,1,2,3]);t.rng.shuffle(z);z=z[:k];s=nice(float(min(t.size))*t.rng.uniform(.02,.1));need(s>=.1);kind=t.rng.choice(['fillet','chamfer']);v0=V(t)
    es=[[x[0].id,x[1].id] for x in z];t.do(kind,edges=es,**{'radius' if kind=='fillet' else 'distance':s});need(V(t)<v0*(1-1e-6));L=sum(float(np.sum(np.linalg.norm(np.diff(cad.sample_edge(e[0],33),axis=0),axis=1))) for _,_,e in z)
    need(.6<(v0-V(t))/(L*s*s*(.5 if kind=='chamfer' else 1-math.pi/4))<1.4);getattr(t.g,kind)(es,s);t.indep=False
    ph=[t.say(f'the edge {{between {t.face_name(a)} and {t.face_name(b)}|where {t.face_name(a)} meets {t.face_name(b)}}}') for a,b,_ in z];w=ph[0] if len(ph)==1 else ', '.join(ph[:-1])+' and '+ph[-1]
    t.used|={x for e in es for x in e};t.text.append(t.say((f'{{round|fillet}} {w} {{with a {s:g} mm radius|to R{s:g} mm}}' if kind=='fillet' else f'{{chamfer|bevel}} {w} {{by {s:g} mm|with a {s:g} mm equal-distance chamfer}}')))
@act(3)
def face_edges(t):
    z=t.planes();need(z);f,a,_=t.rng.choice(z);s=nice(float(min(t.size))*t.rng.uniform(.02,.08));need(s>=.1);kind=t.rng.choice(['fillet','chamfer']);v0=V(t)
    t.do(kind,edges=[[f.id,'*']],**{'radius' if kind=='fillet' else 'distance':s});need(abs(V(t)-v0)>1e-6*v0);getattr(t.g,kind)([[f.id,'*']],s);t.indep=False;t.used.add(f.id)
    t.text.append(t.say(f'{{apply|add}} a {s:g} mm {kind if kind=="chamfer" else "radius fillet"} {{to every edge of|all around}} {t.face_name(f)}'))
@act(4)
def refillet(t):
    m=t.s.model;adj=cad.Adjacency(m.shape);own={f.faces[0]:f for f,_,_ in t.planes()};z=[]
    for f in t.feats('fillet'):
        if f.params['surface']!='cylinder' or len(f.faces)!=1:continue
        i=m.get(f.id).faces[0];q=[own[j] for j in adj.neighbors(i) if j in own and abs(own[j].key['n']@np.array(f.params['axis']))<.01]
        if len(q)==2 and abs(q[0].key['n']@q[1].key['n'])<.01:z.append((f,q))
    need(z,'refillet');f,q=t.rng.choice(z);r=f.params['radius'];N=nice(r*t.rng.choice([.4,.5,.7,1.3,1.6]));need(abs(N-r)>.08*r);nm=t.feat_name(f);sw=t.rng.random()<.3;v0=V(t)
    t.do('delete_faces',faces=[f.id]);v1=V(t);e=[[q[0].id,q[1].id]];kd='chamfer' if sw else 'fillet';t.do(kd,edges=e,**{'distance' if sw else 'radius':N});need((V(t)-v1)*(-1 if f.params['convex'] else 1)>0)
    t.g.delete_faces([f.id]);getattr(t.g,kd)(e,N);t.indep=False;t.used|={f.id,q[0].id,q[1].id}
    t.text.append(t.say(f'{{replace {nm} with a {N:g} mm chamfer|convert {nm} into a {N:g} mm equal-distance chamfer}}' if sw else f'{{change|modify}} the radius of {nm} {{to {N:g} mm|from {r:g} mm to {N:g} mm}}'))
@act(3)
def boss_diameter(t):
    z=[f for f in t.feats('boss') if len(f.faces)<=3 and max(abs(np.array(f.params['axis_out'])))>1-1e-9];need(z);f=t.rng.choice(z);D=f.params['diameter'];N=nice(D*t.rng.choice([.7,.8,.9,1.15,1.3]));need(abs(N-D)>.04*D);m=t.s.model;side=[i for i in m.get(f.id).faces if cad.surface_type(m.face_list[i])=='cylinder'];need(len(side)==1);c=cad.area_centroid(m.face_list[side[0]])[1];v0=V(t);nm=t.feat_name(f)
    k=t.do('inspect_body_faces',body='current');b=t.do('offset_body_faces',body='current',faces=[{'$ref':k+'.faces','select':dict(where=dict(surface='cylinder',centroid=r4(c)),tolerance=.001,field='index',expect_count=1)}],distance=num((N-D)/2));t.apply(b)
    H=f.params['height'];t.close(v0,math.pi/4*(N*N-D*D)*H,6e-3);ax=np.array(f.params['axis_out'],float);bc=np.array(f.params['base_center'],float)
    if N>D:t.gbool(t.cyl(bc,ax,N/2,H),'join')
    else:t.gbool(boolean(t.cyl(bc,ax,D,H),t.cyl(bc-ax,ax,N/2,H+2),'cut'),'cut')
    t.used.add(f.id);t.text.append(t.say(f'{{change|resize}} the {{outer |}}diameter of {nm} {{to {N:g} mm|from {D:g} mm to {N:g} mm}}{{|, leaving its height as is}}'))
# ---------- whole part (last)
@act(3,'whole',True)
def shell(t):
    z=[q for q in t.planes() if q[0].params['area']>.12*max(g[0].params['area'] for g in t.planes())];need(z);f,a,sg=t.rng.choice(z);th=nice(float(min(t.size))*t.rng.uniform(.04,.12));v0=V(t);c=cad.area_centroid(t.s.model.face_list[t.s.model.get(f.id).faces[0]])[1];nm=t.face_name(f)
    k=t.do('inspect_body_faces',body='current');b=t.do('shell_body',body='current',remove_faces=[{'$ref':k+'.faces','select':dict(where=dict(surface='plane',centroid=r4(c)),tolerance=.001,field='index',expect_count=1)}],thickness=-th);t.apply(b);need(.03*v0<V(t)<.85*v0)
    b=t.g;i=b.model.get(f.id).faces;b.apply_body(b.shell_body('current',i,-th)['body']);t.indep=False
    t.text.append(t.say(f'{{hollow out|shell}} the part {{with a {th:g} mm wall|to a uniform {th:g} mm wall thickness (inward)}}, {{leaving {nm} open|removing {nm}}}'))
@act(4,'whole',True)
def scale(t):
    c=[num(x) for x in r4((t.lo+t.hi)/2)] if t.rng.random()<.5 else [0,0,0];cn=f'the point {fmt(c)}' if any(c) else 'the origin';uni=t.rng.random()<.45
    if uni:
        k=t.rng.choice([.5,.75,.8,.9,1.1,1.2,1.25,1.5,2]);s=[k]*3;w=f'{{scale the {{whole|entire}} part|resize the whole part}} uniformly by {{a factor of {k:g}|{k*100:g}%}} about {cn}'
    elif t.rng.random()<.5:
        a=t.rng.randrange(3);L=nice(t.size[a]*t.rng.choice([.8,1.2,1.4]));k=L/t.size[a];cur=t.s.model.bbox;need(np.allclose(cur[1]-cur[0],t.size,atol=1e-4*t.scale));k=round(k,6);s=[k]*3;w=f'{{scale the part uniformly|proportionally resize the part}} about {cn} so its {{overall |}}{AX[a]} dimension becomes {L:g} mm'
    else:a=t.rng.randrange(3);k=t.rng.choice([.8,.9,1.1,1.25,1.5]);s=[1,1,1];s[a]=k;w=f'{{stretch|scale}} the part only along {AX[a]} by a factor of {k:g} about {cn}{{|, leaving the other two axes unchanged}}'
    w=w.replace('{scale the {whole|entire} part|','{scale the whole part|');v0=V(t);b=t.do('transform_body',body='current',translation=[0,0,0],axis_point=c,axis_direction=[0,0,1],angle=0,scale=s);t.apply(b);t.close(v0,v0*(s[0]*s[1]*s[2]-1))
    if len(set(s))==1:
        from OCP.gp import gp_Trsf as T;q=T();q.SetScale(gp_Pnt(*map(float,c)),float(s[0]));t.gset(BRepBuilderAPI_Transform(cad.copy(t.g.model.shape),q,True).Shape())
    else:t.gset(transform(t.g.model.shape,[0,0,0],c,[0,0,1],0,s));t.indep=False
    t.text.append(t.say(w))
@act(2,'whole',True)
def volume_scale(t):
    cur=t.s.model.volume;need(abs(cur-t.g.model.volume)<1e-6*cur and not t.steps);v=num(round(cur,4));k=t.rng.choice([.5,.6,.8,1.2,1.5,2]);N=num(float(f'{v*k:.3g}'));i=t.do('evaluate_parameters',definitions=[dict(name='k',expression=f'({N:.10g}/{v:.10g})**(1/3)')]);r={'$ref':i+'.values.k'}
    b=t.do('transform_body',body='current',translation=[0,0,0],axis_point=[0,0,0],axis_direction=[0,0,1],angle=0,scale=[r,r,r]);t.apply(b);need(abs(V(t)-N)<2e-3*N);t.gset(transform(t.g.model.shape,[0,0,0],[0,0,0],[0,0,1],0,[(N/v)**(1/3)]*3));t.indep=False
    t.text.append(t.say(f'{{scale the part uniformly|enlarge or shrink the part proportionally}} about the origin so its {{material |solid |}}volume becomes {N:g} mm³'))
@act(4,'whole',True)
def place(t):
    a=t.rng.randrange(3);k=t.rng.choice(['rot','rot','move','corner','center']);v0=V(t);lo,hi=t.s.model.bbox
    if k=='rot':
        c=r4((t.lo+t.hi)/2) if t.rng.random()<.5 else [0,0,0];g=t.rng.choice([15,30,45,60,90,120,180,-30,-45,-90]);args=dict(translation=[0,0,0],axis_point=c,axis_direction=ax3(a),angle=g);w=f'{{rotate|turn}} the {{part|whole part}} {g:g}{{°| degrees}} about the +{AX[a]} axis through '+(fmt(c) if any(c) else 'the origin')
    else:
        need(np.allclose(lo,t.lo,atol=1e-4) and np.allclose(hi,t.hi,atol=1e-4) or k=='move')
        if k=='move':d=[0,0,0];[d.__setitem__(i,t.rng.choice([-1,1])*nice(t.scale*t.rng.uniform(.1,.8))) for i in t.rng.sample(range(3),t.rng.choice([1,2,3]))];w='{move|translate} the {part|whole part} by '+', '.join(f'{d[i]:+g} mm in {AX[i]}' for i in range(3) if d[i])
        elif k=='corner':d=r4(-t.lo);w='{move|translate} the part so the minimum corner of its bounding box {sits at|coincides with} the origin'
        else:d=r4(-(t.lo+t.hi)/2);w='{move|translate} the part so the center of its bounding box is at the origin'
        need(any(d));args=dict(translation=d,axis_point=[0,0,0],axis_direction=[0,0,1],angle=0)
    b=t.do('transform_body',body='current',**args,scale=[1,1,1]);t.apply(b);t.close(v0,0)
    from OCP.gp import gp_Trsf as T,gp_Ax1;q=T();q.SetRotation(gp_Ax1(gp_Pnt(*map(float,args['axis_point'])),gp_Dir(*map(float,args['axis_direction']))),math.radians(args['angle']));m=T();m.SetTranslation(gp_Vec(*map(float,args['translation'])));t.gset(BRepBuilderAPI_Transform(cad.copy(t.g.model.shape),m.Multiplied(q),True).Shape());t.text.append(t.say(w))
@act(3,'whole',True)
def symmetric(t):
    a=t.rng.randrange(3);sg=t.rng.choice([-1,1]);v0=V(t);lo,hi=t.s.model.bbox;need(np.allclose(lo,t.lo,atol=1e-4) and np.allclose(hi,t.hi,atol=1e-4));nrm=ax3(a);mode=t.rng.choice(['double','half','copy'])
    if mode=='double':
        pos=num((hi if sg>0 else lo)[a]);p=[0,0,0];p[a]=pos;b=t.do('mirror_body',body='current',point=p,normal=nrm);t.join(b,'join');t.close(v0,v0,1e-3);t.gset(boolean(t.g.model.shape,mirrored(t.g.model.shape,p,nrm),'join'))
        w=f'{{mirror the part across|duplicate the part by mirroring it about}} its {"+" if sg>0 else "-"}{AX[a]} end plane ({AX[a]}={pos:g}) and {{fuse|join}} both halves into one solid'
    elif mode=='half':
        pos=num((lo[a]+hi[a])/2);p=[0,0,0];p[a]=pos;side='above' if sg>0 else 'below';c=t.do('clip_body',body='current',axis=a,position=pos,side=side);b=t.do('mirror_body',body=t.ref(c),point=p,normal=nrm);j=t.do('boolean_bodies',a=t.ref(c),b=t.ref(b),operation='join');t.apply(j);need(abs(V(t)-v0)>1e-3*v0)
        from step_agent.body_ops import clip;h=clip(t.g.model.shape,a,pos,side);t.gset(boolean(mirrored(h,p,nrm),h,'join'))
        w=f'{{make the part symmetric|force symmetry}} about the plane {AX[a]}={pos:g}: keep the {"+" if sg>0 else "-"}{AX[a]} half and mirror it to replace the other half'
    else:
        pos=num(t.rng.choice([0,(lo[a]+hi[a])/2]));p=[0,0,0];p[a]=pos;b=t.do('mirror_body',body='current',point=p,normal=nrm);t.apply(b);t.gset(mirrored(t.g.model.shape,p,nrm));w=f'{{make the mirror-image version of this part|flip the part to its opposite-hand version}} by reflecting it across the plane {AX[a]}={pos:g}{{ (replace the original)|, replacing the original}}'
    t.text.append(t.say(w))
@act(3,'whole',True)
def crop(t):
    a=t.rng.randrange(3);u,v=uv(a);lo,hi=t.s.model.bbox;c=r4((t.lo+t.hi)/2);v0=V(t);pl={0:'YZ',1:'XZ',2:'XY'}[a];k=t.do('create_sketch',plane=pl,offset=0);c2=list(c);c2[a]=0
    if t.rng.random()<.5:
        r=nice(max(t.size[u],t.size[v])*t.rng.uniform(.6,.95))/2;t.do('sketch_circle',sketch=t.ref(k,'sketch'),center=c2,diameter=num(2*r));w=f'inside a {2*r:g} mm diameter cylinder parallel to {AX[a]} and centered at {AX[u]}={c[u]:g}, {AX[v]}={c[v]:g}';e=np.array(c2,float);e[a]=lo[a]-5;g=t.cyl(e,ax3(a),r,t.size[a]*3+10)
    else:
        x,y=[nice(t.size[i]*t.rng.uniform(.55,.9)) for i in (u,v)];d=np.zeros(3);d[u]=x/2;d[v]=y/2;p=np.array(c2,float);t.do('sketch_rectangle',sketch=t.ref(k,'sketch'),corner1=r4(p-d),corner2=r4(p+d));w=f'within a {x:g} mm ({AX[u]}) by {y:g} mm ({AX[v]}) rectangle centered at {AX[u]}={c[u]:g}, {AX[v]}={c[v]:g}';q=p.copy();q[a]=lo[a]-5;s=np.zeros(3);s[u]=x/2;m=np.zeros(3);m[v]=y/2;g=prism([q-s-m,q+s-m,q+s+m,q-s+m],np.eye(3)[a]*(t.size[a]*3+10))
    t.do('extrude',sketch=t.ref(k,'sketch'),profiles=[0],operation='intersect',direction='symmetric',extent='all',distance=0);need(.25*v0<V(t)<.97*v0);t.gbool(g,'intersect');t.text.append(t.say(f'{{trim the part so only the material {w} remains|keep only the portion of the part {w}}} (through its full {AX[a]} length)'))
@act(3,'whole',True)
def chop(t):
    a=t.rng.randrange(3);b=(a+t.rng.choice([1,2]))%3;c=np.array(r4((t.lo+t.hi)/2),float);v0=V(t);deg=t.rng.choice([0,0,0,10,15,20,30]);
    if deg==0:
        from step_agent.body_ops import clip;pos=num(round(t.lo[a]+t.size[a]*t.rng.uniform(.25,.75),1));side=t.rng.choice(['above','below']);k=t.do('clip_body',body='current',axis=a,position=pos,side=side);t.apply(k);need(.1*v0<V(t)<.95*v0);p=np.array(t.lo)-5;q=np.array(t.hi)+5;q[a]=p[a]=pos;L=(np.max(t.size)*2+10)*(1 if side=='below' else -1);u,v=uv(a);z=[p.copy() for _ in range(4)];z[1][u]=z[2][u]=q[u];z[2][v]=z[3][v]=q[v];t.gbool(prism(z,-np.eye(3)[a]*L),'intersect')
        w=f'{{cut|slice}} the part at {AX[a]}={pos:g} and {{keep only|discard everything except}} the {{side|portion}} with {"larger" if side=="above" else "smaller"} {AX[a]} values'
    else:
        from step_agent.advanced_ops import plane_clip;n=np.zeros(3);n[a]=round(math.cos(math.radians(deg)),6);n[b]=round(math.sin(math.radians(deg)),6);c[a]=num(round(t.lo[a]+t.size[a]*t.rng.uniform(.55,.8),1));k=t.do('split_body_plane',body='current',point=r4(c),normal=[float(x) for x in n]);
        t.apply_neg=t.do('apply_body',body={'$ref':k+'.negative.body'});need(.15*v0<V(t)<.97*v0);t.gset(plane_clip(t.g.model.shape,r4(c),[float(x) for x in n],'negative'));w=f'{{split|cut}} the part with a plane through {fmt(c)} whose normal is the +{AX[a]} direction tilted {deg}° toward +{AX[b]}, and keep the piece on the side opposite the normal'
    t.text.append(t.say(w))
@act(2,'report',True)
def report(t):
    k=t.rng.choice(['mass','wall','measure','section','clash']);v0=V(t)
    if k=='mass':r=t.rng.choice([(2.7,'aluminum'),(7.85,'steel'),(8.96,'copper'),(1.24,'PLA'),(4.43,'titanium')]);t.do('measure_mass',body='current',density_g_cm3=r[0]);w=f'{{report|calculate}} the {{resulting |finished |}}mass assuming {r[1]} at {r[0]:g} g/cm³'
    elif k=='wall':n=t.rng.choice([3,4,5]);t.do('sample_wall_thickness',body='current',grid=n);w=f'{{check|sample}} the wall thickness of the result on a {n} x {n} grid per face'
    elif k=='section':a=t.rng.randrange(3);p=num(round((t.lo[a]+t.hi[a])/2,2));t.do('section_body',body='current',axis=a,position=p);w=f'{{inspect|report}} the cross-section at {AX[a]}={p:g}'
    elif k=='clash':a=t.rng.randrange(3);p=(t.lo+t.hi)/2;r=nice(.05*t.scale);p[a]=t.lo[a]-1;b=t.do('create_body',kind='cylinder',origin=r4(p),size=[r,0,num(t.size[a]+2)],axis=ax3(a));t.do('interference',a='current',b=t.ref(b));u,v=uv(a);w=f'check how much the result interferes with a {2*r:g} mm shaft along {AX[a]} from {AX[a]}={num(p[a]):g} to {AX[a]}={num(p[a]+t.size[a]+2):g} at {AX[u]}={num(p[u]):g}, {AX[v]}={num(p[v]):g} (measurement only)'
    else:
        z=t.planes();z=[(f,g) for f,a,s in z for g,b,q in z if a==b and s==1 and q==-1];need(z);f,g=t.rng.choice(z);t.do('measure',a=f.id,b=g.id);w=f'measure the distance between {t.face_name(f)} and {t.face_name(g)}'
    t.text.append(t.say(w))
