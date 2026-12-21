"""Parametric mechanical geometry and explicit analytical design checks.

No material constants or manufacturing compensation are silently inferred.
"""
from __future__ import annotations
import math
import numpy as np
from OCP.gp import gp_Pnt,gp_Vec
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge,BRepBuilderAPI_MakeWire,BRepBuilderAPI_MakeFace
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.GC import GC_MakeArcOfCircle
from . import cad
from .advanced_ops import finite
from .body_ops import primitive,boolean


def positive(*values):
    if any(finite(x)<=0 for x in values):raise cad.CadError('Positive finite dimensions required')


def polygon_solid(points,height):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon
    wire=BRepBuilderAPI_MakePolygon()
    for p in points:wire.Add(gp_Pnt(*p))
    wire.Close();face=BRepBuilderAPI_MakeFace(wire.Wire(),True).Face()
    return BRepPrimAPI_MakePrism(face,gp_Vec(0,0,height)).Shape()


class MechanicalMixin:
    def bend_sheet(self,thickness,width,inner_radius,angle,flange_before,flange_after,k_factor):
        positive(thickness,width,inner_radius,flange_before,flange_after)
        if not 0<finite(angle)<175 or not 0<=finite(k_factor)<=1:raise cad.CadError('Angle in (0,175) degrees, explicit K-factor in [0,1]')
        theta=math.radians(angle);r=inner_radius;t=thickness;e=np.array([math.cos(theta),math.sin(theta),0.]);tangent=np.array([-e[1],e[0],0.])
        p0=np.array([r,-flange_before,0.]);p1=np.array([r+t,-flange_before,0.]);outer0=np.array([r+t,0,0.]);inner0=np.array([r,0,0.])
        outer1=(r+t)*e;inner1=r*e;outertip=outer1+flange_after*tangent;innertip=inner1+flange_after*tangent
        wire=BRepBuilderAPI_MakeWire()
        def line(a,b):wire.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(*a),gp_Pnt(*b)).Edge())
        def arc(a,m,b):wire.Add(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(gp_Pnt(*a),gp_Pnt(*m),gp_Pnt(*b)).Value()).Edge())
        line(p0,p1);line(p1,outer0)
        arc(outer0,[(r+t)*math.cos(theta/2),(r+t)*math.sin(theta/2),0],outer1)
        line(outer1,outertip);line(outertip,innertip);line(innertip,inner1)
        arc(inner1,[r*math.cos(theta/2),r*math.sin(theta/2),0],inner0);line(inner0,p0)
        shape=BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire.Wire(),True).Face(),gp_Vec(0,0,width)).Shape()
        if not cad.is_valid(shape):raise cad.CadError('Bend/flanges self-overlap or geometry failed')
        allowance=theta*(r+k_factor*t);length=flange_before+flange_after+allowance
        flat=primitive('box',[0,0,0],[length,width,t],[0,0,1])
        return {'formed':self._store_body(shape),'flat':self._store_body(flat),'bend_allowance_mm':allowance,'flat_length_mm':length,
                'bend_lines_mm':[flange_before,flange_before+allowance],'k_factor':k_factor,
                'scope':'single cylindrical bend with two straight tangent flanges; K-factor supplied by caller, no springback/material model'}

    def cantilever_check(self,length,width,thickness,young_modulus,tip_deflection):
        positive(length,width,thickness,young_modulus);finite(tip_deflection)
        if abs(tip_deflection)>length*.1:raise cad.CadError('Small-deflection beam model limited to abs(deflection)<=0.1*length')
        if length/thickness<10:raise cad.CadError('Euler-Bernoulli check requires length/thickness >=10')
        inertia=width*thickness**3/12;force=3*young_modulus*inertia*tip_deflection/length**3
        strain=1.5*thickness*tip_deflection/length**2
        return {'tip_force_N':force,'root_bending_stress_MPa':young_modulus*strain,'root_surface_strain':strain,
                'strain_energy_N_mm':force*tip_deflection/2,'model':'uniform rectangular cantilever; end load, linear elasticity, small displacement',
                'fatigue_or_snapfit_certified':False}

    def involute_gear(self,module,teeth,pressure_angle,thickness,bore,backlash,samples):
        positive(module,thickness)
        if type(teeth) is not int or not 12<=teeth<=200 or type(samples) is not int or not 8<=samples<=128:raise cad.CadError('12..200 teeth and 8..128 flank samples required')
        if not 14<=finite(pressure_angle)<=30 or finite(bore)<0 or not 0<=finite(backlash)<math.pi*module/2:raise cad.CadError('Pressure angle 14..30 deg, bore >=0, backlash < half circular pitch')
        alpha=math.radians(pressure_angle);rp=module*teeth/2;rb=rp*math.cos(alpha);ra=rp+module;rf=rp-1.25*module
        # Zero-shift rack-generated involute below this limit needs an undercut
        # trochoid model. Reject instead of presenting radial roots as a correct gear.
        minimum=math.ceil(2/math.sin(alpha)**2)
        if teeth<minimum:raise cad.CadError(f'Undercut/profile-shift model unsupported: need at least {minimum} teeth for this pressure angle')
        if bore/2>=rf:raise cad.CadError('Bore must remain inside root circle')
        inv=lambda radius: math.sqrt(max(0.,(radius/rb)**2-1))-math.acos(min(1.,rb/radius))
        half=math.pi/(2*teeth)-backlash/(2*rp);offset=half+inv(rp)
        if offset-inv(ra)<=0:raise cad.CadError('Pointed/inverted tooth tip; reduce backlash or change gear parameters')
        radii=np.linspace(max(rb,rf),ra,samples);points=[]
        def point(radius,angle):return [radius*math.cos(angle),radius*math.sin(angle),0.]
        for tooth in range(teeth):
            center=2*math.pi*tooth/teeth
            left=[point(float(radius),center-offset+inv(float(radius))) for radius in radii]
            if rf<rb:points.append(point(rf,center-offset))
            points.extend(left)
            tip_half=offset-inv(ra)
            points.extend(point(ra,float(a)) for a in np.linspace(center-tip_half,center+tip_half,6)[1:])
            points.extend(point(float(radius),center+offset-inv(float(radius))) for radius in radii[::-1][1:])
            root_half=offset-inv(max(rb,rf))
            if rf<rb:points.append(point(rf,center+root_half))
            end=2*math.pi*(tooth+1)/teeth-root_half
            points.extend(point(rf,float(a)) for a in np.linspace(center+root_half,end,6)[1:-1])
        shape=polygon_solid(points,thickness)
        if bore:shape=boolean(shape,primitive('cylinder',[0,0,-1],[bore/2,0,thickness+2],[0,0,1]),'cut')
        return {**self._store_body(shape),'pitch_diameter_mm':2*rp,'base_diameter_mm':2*rb,'outside_diameter_mm':2*ra,'root_diameter_mm':2*rf,
                'tooth_count':teeth,'pitch_circle_tooth_thickness_mm':2*rp*half,
                'profile':'sampled involute flanks with radial root transitions; no hob trochoid/root fillet or gear strength rating',
                'flank_samples':samples}

    def helical_spring(self,mean_radius,wire_radius,pitch,turns,hand):
        positive(mean_radius,wire_radius,pitch,turns)
        if mean_radius<=wire_radius*2 or pitch<=2*wire_radius or turns>50:raise cad.CadError('Mean radius >2*wire radius, pitch > wire diameter, turns<=50')
        path=self.helix_path([0,0,0],[0,0,1],mean_radius,pitch,turns,hand)
        # Axial-normal section keeps each circular wire cross-section normal to helix.
        p=path['start'];sign=1 if hand=='right' else -1
        tangent=[0,sign*mean_radius,pitch/(2*math.pi)]
        sk=self.create_sketch_frame(p,tangent,[1,0,0])['sketch'];self.sketch_circle(sk,p,2*wire_radius)
        result=self.sweep_path(sk,0,path['geometry'],True)
        centerline=turns*math.hypot(2*math.pi*mean_radius,pitch);expected=math.pi*wire_radius**2*centerline
        if abs(result['volume_mm3']-expected)>max(.001,expected*.002):raise cad.CadError('Spring sweep volume disagrees with centerline length')
        return {**result,'centerline_length_mm':centerline,'expected_volume_mm3':expected,'ends':'open, not ground','hand':hand}

    def radial_cam(self,base_radius,lift,rise_angle,dwell_angle,return_angle,thickness,bore,samples):
        positive(base_radius,lift,rise_angle,return_angle,thickness)
        if finite(dwell_angle)<0 or rise_angle+dwell_angle+return_angle>360 or not 0<=finite(bore)<2*base_radius:raise cad.CadError('Rise+dwell+return <=360 degrees; bore inside base circle')
        if type(samples) is not int or not 120<=samples<=2000:raise cad.CadError('120..2000 angular samples required')
        a,b,c=map(math.radians,(rise_angle,dwell_angle,return_angle));points=[];pressures=[];angles=sorted(set(np.linspace(0,2*math.pi,samples,endpoint=False).tolist()+[a,a+b,a+b+c]))
        angles=[t for t in angles if t<2*math.pi-1e-12]
        def law(t):
            if t<a:
                u=t/a;return lift*(u-math.sin(2*math.pi*u)/(2*math.pi)),lift/a*(1-math.cos(2*math.pi*u))
            if t<a+b:return lift,0.
            if t<a+b+c:
                u=(t-a-b)/c;return lift*(1-u+math.sin(2*math.pi*u)/(2*math.pi)),-lift/c*(1-math.cos(2*math.pi*u))
            return 0.,0.
        for t in angles:
            displacement,derivative=law(t);r=base_radius+displacement;points.append([r*math.cos(t),r*math.sin(t),0.]);pressures.append(abs(math.degrees(math.atan2(derivative,r))))
        shape=polygon_solid(points,thickness)
        if bore:shape=boolean(shape,primitive('cylinder',[0,0,-1],[bore/2,0,thickness+2],[0,0,1]),'cut')
        return {**self._store_body(shape),'max_sampled_pressure_angle_degrees':max(pressures),'profile_vertices':len(points),'lift_mm':lift,'base_radius_mm':base_radius,
                'scope':'radial translating knife-edge follower, cycloidal rise/return; sampled polygon profile; no roller offset, contact stress or dynamics certification'}

    def helical_ridges(self,origin,axis,root_radius,apex_radius,root_width,apex_width,pitch,length,starts,start_angle,hand):
        from bd_warehouse.thread import Thread
        from OCP.gp import gp_Ax3,gp_Dir,gp_Trsf
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
        from .advanced_ops import vector,direction
        from .body_ops import transform
        positive(root_radius,apex_radius,root_width,apex_width,pitch,length)
        if root_radius==apex_radius or not apex_width<=root_width<pitch:raise cad.CadError('Distinct root/apex radii; apex_width<=root_width<pitch required')
        if type(starts) is not int or not 1<=starts<=8 or length/(pitch*starts)>40:raise cad.CadError('1..8 starts and <=40 turns per start')
        if hand not in ('right','left'):raise cad.CadError('hand right/left required')
        vector(origin);d=direction(axis);finite(start_angle)
        lead=pitch*starts
        shape=Thread(apex_radius=apex_radius,apex_width=apex_width,root_radius=root_radius,root_width=root_width,pitch=lead,length=length,interference=0,hand=hand,end_finishes=('square','square')).wrapped
        # The library returns separate turn segments. Fuse them before storing:
        # individual half-turn caps cause pathological near-zero GK integrals.
        from . import ops
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
        segments=cad.solids(shape)
        if len(segments)>1:shape=cad.unify(ops._boolean(BRepAlgoAPI_Fuse,segments[0],segments[1],'join helical turns',extra_tools=segments[2:],fuzzy=1e-6,finish=False))
        copies=[transform(shape,[0,0,0],[0,0,0],[0,0,1],start_angle+360*i/starts,[1,1,1]) for i in range(starts)]
        local=cad.compound(copies);tr=gp_Trsf();tr.SetDisplacement(gp_Ax3(),gp_Ax3(gp_Pnt(*origin),gp_Dir(*d)))
        result=BRepBuilderAPI_Transform(local,tr,True).Shape()
        return {**self._store_body(result),'axial_pitch_mm':pitch,'lead_mm_per_turn':lead,'starts':starts,'start_angle_degrees':start_angle,'hand':hand,'origin':list(origin),'axis':d.tolist(),
                'scope':'explicit trapezoidal helical ridges, square-trimmed axial interval; boolean join/cut with a core separately; not a certified ISO/UNC fit profile'}
