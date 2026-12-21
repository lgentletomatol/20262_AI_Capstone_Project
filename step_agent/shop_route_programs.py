"""Fixed shop-feature construction followed by a cylindrical cut or a rectangular boss."""
from jsonschema import Draft202012Validator
from step_agent.shop_features import FEATURES
from step_agent.gallery_routes import DEFS

NAMES=('counterbore_hole countersink_hole seal_groove bolt_circle four_bolt_pattern adjustment_slot tee_slot '
       'cover_recess rounded_pocket keyed_pocket vent_slots cooling_fins cross_ribs cover_lip locating_spigot '
       'shoulder_pin guide_rails mounting_foot ream_bore line_bore bore_entry_seat lengthen_round_boss '
       'shorten_round_boss shaft_retaining_groove mill_shaft_flat').split()
SHOP={'machine_'+n:n for n in NAMES}


class Stock:
    def __init__(self,session):
        self.create_body=session.create_body
        self.boolean_bodies=session.boolean_bodies
        self._body=session._body


def apply(session,route,args):
    if set(args)!={'feature','finish','origin','size'}:raise ValueError('Unexpected shop parameters')
    name=SHOP[route];feature=args['feature']
    if 'body' in feature:raise ValueError('Expected current stock')
    values=dict(body='current',**feature)
    Draft202012Validator(DEFS[name]['input_schema']).validate(values)
    kind,mode={'pilot_cut':('cylinder','cut'),'rectangular_boss':('box','join')}[args['finish']]
    detail=dict(kind=kind,origin=args['origin'],size=args['size'],axis=[0,0,1])
    Draft202012Validator(DEFS['create_body']['input_schema']).validate(detail)
    stock=FEATURES[name][2](Stock(session),**values)['body']
    cutter=session.create_body(**detail)['body']
    result=session.boolean_bodies(stock,cutter,mode)
    session.apply_body(result['body'])
