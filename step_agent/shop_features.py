"""Parametric machining and enclosure features on a horizontal datum. Dimensions are mm."""
from math import cos, sin, pi, isclose
from . import cad
from .body_ops import vector, boolean

FEATURES = {}


def feature(group, description):
    def register(method):
        FEATURES[method.__name__] = (group, description, method)
        return method
    return register


def require(condition, message):
    if not condition:
        raise cad.CadError(message)


class LocalFeature:
    def __init__(self, session, body, at):
        self.s = session
        self.stock = body
        self.at = vector(at)

    def solid(self, kind, xyz, size):
        return self.s.create_body(kind, self.at + xyz, size, [0,0,1])['body']

    def box(self,x,y,z,w,l,h):
        return self.solid('box',[x-w/2,y-l/2,z],[w,l,h])

    def cyl(self,x,y,z,d,h):
        return self.solid('cylinder',[x,y,z],[d/2,0,h])

    def combine(self,a,b,mode):
        return self.s.boolean_bodies(a,b,mode)['body']

    def union(self, *bodies):
        head,*rest=bodies
        for other in rest: head=self.combine(head,other,'join')
        return head

    def ring(self,outer,inner,z,h):
        require(outer>inner>0,'Outer diameter must exceed the inner diameter')
        return self.combine(self.cyl(0,0,z,outer,h),self.cyl(0,0,z,inner,h),'cut')

    def slot(self,x,y,length,width,z,h):
        require(length>width>0,'Overall slot length must exceed width')
        pitch=length-width
        return self.union(self.box(x,y,z,pitch,width,h),self.cyl(x-pitch/2,y,z,width,h),
                          self.cyl(x+pitch/2,y,z,width,h))

    def require_fill(self,handle,material):
        region=self.s._body(handle)
        common=boolean(self.s._body(self.stock),region,'intersect')
        volume=cad.volume(region)
        actual=sum(cad.volume(s) for s in cad.solids(common))
        require(abs(actual-(volume if material else 0)) <= max(1e-9,volume*.0002),
                'Existing bore or shaft measurements do not match the specified diameter at this datum')

    def check_round(self,diameter,z,height,shaft):
        self.require_fill(self.cyl(0,0,z,diameter,height),shaft)
        self.require_fill(self.ring(diameter*1.02,diameter,z,height),not shaft)

    def finish(self,tool,mode):
        old=cad.volume(self.s._body(self.stock))
        delta=cad.volume(self.s._body(tool))
        result=self.s.boolean_bodies(self.stock,tool,mode)
        change=(result['volume_mm3']-old)*(1 if mode=='join' else -1)
        require(result['solids']==1 and delta>1e-7 and change>0 and
                isclose(change,delta,abs_tol=min(.001,delta*.001),rel_tol=.0005),
                'Feature must fit entirely on the datum with full material engagement')
        return result


class ShopFeatures:
    @feature('hole_finishing','Counterbored blind fixing hole, flat head seat. Diameter, total depth, seat diameter and seat depth.')
    def counterbore_hole(self,body,at,diameter,depth,seat_diameter,seat_depth):
        f=LocalFeature(self,body,at)
        require(seat_diameter>diameter and depth>seat_depth>0,'Invalid counterbore dimensions')
        return f.finish(f.union(f.cyl(0,0,-depth,diameter,depth),f.cyl(0,0,-seat_depth,seat_diameter,seat_depth)),'cut')

    @feature('hole_finishing','Countersunk fixing hole. Linear cone from mouth_diameter to diameter over sink_depth, depth is total.')
    def countersink_hole(self,body,at,diameter,depth,mouth_diameter,sink_depth):
        f=LocalFeature(self,body,at)
        require(mouth_diameter>diameter and depth>sink_depth>0,'Invalid countersink dimensions')
        cone=f.solid('cone',[0,0,-sink_depth],[diameter/2,mouth_diameter/2,sink_depth])
        return f.finish(f.union(cone,f.cyl(0,0,-depth,diameter,depth-sink_depth)),'cut')

    @feature('hole_finishing','Concentric circular sealing groove or O-ring seat with flat floor.')
    def seal_groove(self,body,at,outer_diameter,inner_diameter,depth):
        f=LocalFeature(self,body,at)
        return f.finish(f.ring(outer_diameter,inner_diameter,-depth,depth),'cut')

    @feature('hole_finishing','Cut an equally spaced circular bolt-hole pattern. First center on +X, pitch_diameter is the bolt circle.')
    def bolt_circle(self,body,at,count,pitch_diameter,diameter,depth):
        f=LocalFeature(self,body,at)
        require(3<=count<=32 and pitch_diameter*sin(pi/count)>diameter,'Overlapping or invalid pattern')
        holes=[f.cyl(pitch_diameter/2*cos(2*pi*i/count),pitch_diameter/2*sin(2*pi*i/count),-depth,diameter,depth) for i in range(count)]
        return f.finish(f.union(*holes),'cut')

    @feature('hole_finishing','Four holes on rectangular bolt pattern, ±pitch_x/2 and ±pitch_y/2 from datum.')
    def four_bolt_pattern(self,body,at,pitch_x,pitch_y,diameter,depth):
        f=LocalFeature(self,body,at)
        require(min(pitch_x,pitch_y)>diameter,'Pattern pitch too small')
        return f.finish(f.union(*(f.cyl(x*pitch_x/2,y*pitch_y/2,-depth,diameter,depth)
                                 for x in (-1,1) for y in (-1,1))),'cut')

    @feature('milled_features','Mill a round-ended adjustment slot along X. Length is the total outside length.')
    def adjustment_slot(self,body,at,length,width,depth):
        f=LocalFeature(self,body,at)
        return f.finish(f.slot(0,0,length,width,-depth,depth),'cut')

    @feature('milled_features','Mill a stepped T-slot along X, rectangular cross section. Lower width exceeds mouth width.')
    def tee_slot(self,body,at,length,mouth_width,base_width,depth,base_height):
        f=LocalFeature(self,body,at)
        require(base_width>mouth_width and depth>base_height>0,'Invalid T-slot cross section')
        return f.finish(f.union(f.box(0,0,-depth,length,base_width,base_height),
                                f.box(0,0,-depth+base_height,length,mouth_width,depth-base_height)),'cut')

    @feature('milled_features','Stepped rectangular electronics recess: centered lower pocket with a wider cover ledge on all four edges.')
    def cover_recess(self,body,at,length,width,depth,ledge_width,ledge_depth):
        f=LocalFeature(self,body,at)
        require(depth>ledge_depth>0 and ledge_width>0,'Invalid ledge dimensions')
        return f.finish(f.union(f.box(0,0,-depth,length,width,depth),
                                f.box(0,0,-ledge_depth,length+2*ledge_width,width+2*ledge_width,ledge_depth)),'cut')

    @feature('milled_features','Rectangular milled pocket with four rounded internal corners; length and width are overall dimensions.')
    def rounded_pocket(self,body,at,length,width,radius,depth):
        f=LocalFeature(self,body,at)
        require(min(length,width)>2*radius>0,'Invalid corner radius')
        pieces=[f.box(0,0,-depth,length-2*radius,width,depth),f.box(0,0,-depth,length,width-2*radius,depth)]
        for sx in (-1,1):
            for sy in (-1,1):
                pieces.append(f.cyl(sx*(length/2-radius),sy*(width/2-radius),-depth,2*radius,depth))
        return f.finish(f.union(*pieces),'cut')

    @feature('milled_features','Mill a circular pocket with a centered deeper rectangular keyway along X, completely inside the pocket footprint.')
    def keyed_pocket(self,body,at,diameter,length,width,depth,key_depth):
        f=LocalFeature(self,body,at)
        require(length**2+width**2<diameter**2 and key_depth>0,'Key must fit within circular recess')
        return f.finish(f.union(f.cyl(0,0,-depth,diameter,depth),f.box(0,0,-depth-key_depth,length,width,key_depth)),'cut')

    @feature('housing_features','Parallel round-ended ventilation slots along X, evenly spaced along Y; specify total slot length and row pitch.')
    def vent_slots(self,body,at,count,length,width,pitch,depth):
        f=LocalFeature(self,body,at)
        require(2<=count<=24 and pitch>width,'Vent slots must be separate')
        return f.finish(f.union(*(f.slot(0,(i-(count-1)/2)*pitch,length,width,-depth,depth) for i in range(count))),'cut')

    @feature('housing_features','Add a bank of parallel rectangular cooling fins running along X and pitched in Y.')
    def cooling_fins(self,body,at,count,length,thickness,pitch,height):
        f=LocalFeature(self,body,at)
        require(2<=count<=32 and pitch>thickness,'Fins must be separate')
        return f.finish(f.union(*(f.box(0,(i-(count-1)/2)*pitch,0,length,thickness,height) for i in range(count))),'join')

    @feature('housing_features','Add centered crossing orthogonal stiffening ribs; length along X, width along Y.')
    def cross_ribs(self,body,at,length,width,thickness,height):
        f=LocalFeature(self,body,at)
        require(min(length,width)>thickness,'Ribs too wide')
        return f.finish(f.union(f.box(0,0,0,length,thickness,height),f.box(0,0,0,thickness,width,height)),'join')

    @feature('housing_features','Raise a rectangular perimeter lip for a cover. Length/width outside, thickness inward, center stays open.')
    def cover_lip(self,body,at,length,width,thickness,height):
        f=LocalFeature(self,body,at)
        require(min(length,width)>2*thickness>0,'Lip too thick')
        return f.finish(f.combine(f.box(0,0,0,length,width,height),
                                  f.box(0,0,0,length-2*thickness,width-2*thickness,height),'cut'),'join')

    @feature('locating_features','Add a concentric hollow locating spigot/boss above a datum; bottom stock remains intact.')
    def locating_spigot(self,body,at,outer_diameter,inner_diameter,height):
        f=LocalFeature(self,body,at)
        return f.finish(f.ring(outer_diameter,inner_diameter,0,height),'join')

    @feature('locating_features','Add a two-diameter solid locating pin with shoulder. tip_height measured above the shoulder.')
    def shoulder_pin(self,body,at,base_diameter,tip_diameter,base_height,tip_height):
        f=LocalFeature(self,body,at)
        require(base_diameter>tip_diameter,'Shoulder must be wider than tip')
        return f.finish(f.union(f.cyl(0,0,0,base_diameter,base_height),
                                f.cyl(0,0,base_height,tip_diameter,tip_height)),'join')

    @feature('locating_features','Add twin parallel rectangular guide rails along X, separated by a specified clear gap.')
    def guide_rails(self,body,at,length,gap,thickness,height):
        f=LocalFeature(self,body,at)
        require(gap>0,'Rail gap must be positive')
        return f.finish(f.union(*(f.box(0,s*(gap+thickness)/2,0,length,thickness,height) for s in (-1,1))),'join')

    @feature('locating_features','Add a rectangular mounting foot with four preformed holes through the foot only; base stock remains intact.')
    def mounting_foot(self,body,at,length,width,height,pitch_x,pitch_y,diameter):
        f=LocalFeature(self,body,at)
        require(min(pitch_x,pitch_y)>diameter and pitch_x+diameter<length and pitch_y+diameter<width,'Holes outside foot')
        pad=f.box(0,0,0,length,width,height)
        for sx in (-1,1):
            for sy in (-1,1):
                pad=f.combine(pad,f.cyl(sx*pitch_x/2,sy*pitch_y/2,0,diameter,height),'cut')
        return f.finish(pad,'join')

    @feature('retrofit_features','Enlarge an existing cylindrical bore by removing only its annulus over the specified depth.')
    def ream_bore(self,body,at,old_diameter,new_diameter,depth):
        f=LocalFeature(self,body,at)
        f.check_round(old_diameter,-depth,depth,False)
        return f.finish(f.ring(new_diameter,old_diameter,-depth,depth),'cut')

    @feature('retrofit_features','Line an existing bore with a concentric sleeve fused to its wall to reduce the clear diameter. Length extends down from the entry.')
    def line_bore(self,body,at,old_diameter,new_diameter,depth):
        f=LocalFeature(self,body,at)
        f.check_round(old_diameter,-depth,depth,False)
        return f.finish(f.ring(old_diameter,new_diameter,-depth,depth),'join')

    @feature('retrofit_features','Machine a stepped seat at an existing pilot bore entry; preserve its narrower lower portion.')
    def bore_entry_seat(self,body,at,pilot_diameter,seat_diameter,seat_depth):
        f=LocalFeature(self,body,at)
        f.check_round(pilot_diameter,-seat_depth,seat_depth,False)
        return f.finish(f.ring(seat_diameter,pilot_diameter,-seat_depth,seat_depth),'cut')

    @feature('retrofit_features','Lengthen a solid cylindrical boss at its free end with the same diameter. at is the center of its top end.')
    def lengthen_round_boss(self,body,at,diameter,extension):
        f=LocalFeature(self,body,at)
        f.check_round(diameter,-min(extension,diameter)*.1,min(extension,diameter)*.1,True)
        return f.finish(f.cyl(0,0,0,diameter,extension),'join')

    @feature('retrofit_features','Shorten an existing solid cylindrical boss from its free end. at is the top center and removal goes downward.')
    def shorten_round_boss(self,body,at,diameter,removal):
        f=LocalFeature(self,body,at)
        f.check_round(diameter,-removal,removal,True)
        return f.finish(f.cyl(0,0,-removal,diameter,removal),'cut')

    @feature('retrofit_features','Cut an external retaining-ring groove on a Z-axis shaft/boss. at is axis at upper groove edge, width extends downwards.')
    def shaft_retaining_groove(self,body,at,shaft_diameter,root_diameter,groove_width):
        f=LocalFeature(self,body,at)
        f.check_round(shaft_diameter,-groove_width,groove_width,True)
        return f.finish(f.ring(shaft_diameter,root_diameter,-groove_width,groove_width),'cut')

    @feature('retrofit_features','Mill a D-flat on the +X side of a Z-axis shaft end. Depth is radial infeed; axial_length goes down from top center.')
    def mill_shaft_flat(self,body,at,shaft_diameter,radial_depth,axial_length):
        f=LocalFeature(self,body,at)
        f.check_round(shaft_diameter,-axial_length,axial_length,True)
        require(0<radial_depth<shaft_diameter/2,'Flat must not cross the shaft center')
        shaft=f.cyl(0,0,-axial_length,shaft_diameter,axial_length)
        block=f.box(shaft_diameter/2-radial_depth/2,0,-axial_length,radial_depth,shaft_diameter,axial_length)
        return f.finish(f.combine(shaft,block,'intersect'),'cut')
