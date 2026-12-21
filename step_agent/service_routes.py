"""Single-file adapters for the route catalog used by round 8."""
import json
from pathlib import Path

from . import codex_routes, gallery_routes, shop_route_programs
from .batch_plan import execute_plan
from .session import EditSession
from .tools import ToolRunner

CARDS = json.loads(Path(__file__).with_name('route_cards.json').read_text())
ROUTES = {}


def register(name, fields, description):
    tool = 'route_' + name if name in gallery_routes.DEFS else name
    ROUTES[name] = dict(name=tool, description=description, input_schema=codex_routes.obj(fields))


for name, card in CARDS.items():
    fields = {}
    for op, bindings in zip(gallery_routes.PROGRAMS[name], card, strict=True):
        schema = gallery_routes.DEFS[op]['input_schema']['properties']
        for key, spec in bindings.items():
            if 'parameter' in spec:
                fields[spec['parameter']] = schema[key]
    register(name, fields, 'Edit current solid using this trained sequence: ' + ', '.join(gallery_routes.PROGRAMS[name]))

for name, op in shop_route_programs.SHOP.items():
    feature = dict(gallery_routes.DEFS[op]['input_schema']['properties'])
    del feature['body']
    detail = gallery_routes.DEFS['create_body']['input_schema']['properties']
    register(name, dict(feature=codex_routes.obj(feature, [k for k in gallery_routes.DEFS[op]['input_schema']['required'] if k != 'body']), finish={'enum':['pilot_cut','rectangular_boss']},
                        origin=detail['origin'], size=detail['size']),
             'Apply ' + op + ' to current stock, then add the specified finish.')

for name, fields in codex_routes.PARAMS.items():
    if name != 'registered_mounting_pair':
        register(name, fields, name.replace('_',' ') + ' on the current solid; dimensions in mm.')

NAMES = {d['name']: name for name,d in ROUTES.items()}


def run_route(runner, name, args):
    # Training cards address route-local D1, S1, etc. Preserve caller handles and
    # feature IDs, and commit only after the complete route succeeds.
    session = runner.session
    local = EditSession(session.source, verify_operations=session.verify_operations)
    local.model = session.model
    if name in shop_route_programs.SHOP:
        shop_route_programs.apply(local, name, args)
    else:
        if name in CARDS:
            steps, defs = gallery_routes.decode(name, args, CARDS)
        else:
            selection = {'jobs':[{'file_id':'A','route':name,'args':args}]}
            steps = codex_routes.compile_jobs(selection, {'A':{'bbox':local.model.bbox}})['A']
            defs = [gallery_routes.DEFS[n] for n in codex_routes.PATHS[name]]
        result = execute_plan({'steps':steps}, ToolRunner(local, runner.out_path), defs)
        if not result['ok']:
            raise ValueError(f"{name}/{result['failed_step']}: {result['error']}")
    return session._commit(name, lambda: local.model)
