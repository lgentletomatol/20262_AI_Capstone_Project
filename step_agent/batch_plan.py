"""One model-generated program, ordered primitive execution, final-only review.

No Python eval, generated code, guessed IDs, or model calls inside the executor.
Existing EditSession transactions still reject invalid / multi-solid results.
"""
from __future__ import annotations

import ast
import json
import math
import operator
import re
import time
from pathlib import Path

from .llm.base import ToolCall
from .llm.validate import Validator


class PlanError(ValueError):
    pass


def read_path(value, path):
    for key in path.split('.') if path else []:
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and key.isdigit() and int(key) < len(value):
            value = value[int(key)]
        else:
            raise PlanError(f'Missing result path: {path}')
    return value


def expression(text, results):
    """Numeric constants, result.field, + - * / only; no calls or Python eval."""
    if not isinstance(text, str) or len(text) > 1000:
        raise PlanError('Expression must be a short string')
    try:
        tree = ast.parse(text, mode='eval')
    except (SyntaxError, RecursionError) as e:
        raise PlanError('Invalid arithmetic expression') from e
    if sum(1 for _ in ast.walk(tree)) > 128:
        raise PlanError('Expression too complex')
    ops = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv}
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name):
            return read_path(results, node.id)
        if isinstance(node, ast.Attribute):
            return read_path(visit(node.value), node.attr)
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and type(node.slice.value) is int and node.slice.value >= 0:
            return read_path(visit(node.value), str(node.slice.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = number(visit(node.operand))
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](number(visit(node.left)), number(visit(node.right)))
        raise PlanError('Only numeric arithmetic and result fields are allowed')
    def number(value):
        if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e12:
            raise PlanError('Expected a finite numeric result within bounds')
        return value
    try:
        return number(visit(tree.body))
    except (ZeroDivisionError, OverflowError) as e:
        raise PlanError('Invalid numeric operation') from e


def match(candidate, selector):
    if selector.get('kind') and candidate.get('kind') != selector['kind']:
        return False
    for key, expected in selector.get('where', {}).items():
        try:
            actual = read_path(candidate, key)
        except PlanError:
            return False
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(expected) != len(actual):
                return False
            if not all(abs(a-b) <= selector.get('tolerance', 1e-4) for a,b in zip(actual, expected)):
                return False
        elif type(expected) in (float, int):
            if abs(actual-expected) > selector.get('tolerance', 1e-4):
                return False
        elif actual != expected:
            return False
    return not selector.get('kind') or candidate.get('kind') == selector['kind']


def choose(candidates, selector):
    if not isinstance(selector, dict) or set(selector) - {'kind','where','tolerance','expect_count','all','field'}:
        raise PlanError('Invalid feature selector')
    if selector.get('tolerance', 1e-4) < 0:
        raise PlanError('Negative tolerance')
    hits = [c for c in candidates if match(c, selector)]
    count = selector.get('expect_count', 1)
    if type(count) is not int or count < 1 or len(hits) != count:
        raise PlanError(f'Feature selection expected {count}, found {len(hits)}; refusing ambiguity')
    field = selector.get('field', 'id')
    values = [read_path(c, field) for c in hits]
    if selector.get('all', False):
        return values
    if len(values) != 1:
        raise PlanError('Multiple features require all=true')
    return values[0]


def resolve(value, results, session=None):
    if isinstance(value, list):
        return [resolve(x, results, session) for x in value]
    if not isinstance(value, dict):
        return value
    if '$ref' in value:
        if set(value) - {'$ref','select'}:
            raise PlanError('Invalid reference keys')
        target = read_path(results, value['$ref'])
        if 'select' in value:
            candidates = target.get('added', []) if isinstance(target, dict) else target
            if not isinstance(candidates, list):
                raise PlanError('Selector requires a feature list')
            return choose(candidates, value['select'])
        return target
    if '$expr' in value:
        if set(value) != {'$expr'}:
            raise PlanError('Invalid expression keys')
        return expression(value['$expr'], results)
    if '$select' in value:
        if set(value) != {'$select'} or session is None:
            raise PlanError('Invalid current feature selector')
        return choose([f.public() for f in session.model.features], value['$select'])
    if any(k.startswith('$') for k in value):
        raise PlanError('Unknown reference operator')
    return {k: resolve(v, results, session) for k,v in value.items()}


def dependencies(value):
    if isinstance(value, list):
        for v in value: yield from dependencies(v)
    elif isinstance(value, dict):
        if '$ref' in value:
            if not isinstance(value['$ref'], str): raise PlanError('Reference must be a path')
            yield value['$ref'].split('.')[0]
        elif '$expr' in value:
            try: tree = ast.parse(value['$expr'], mode='eval')
            except (SyntaxError, TypeError) as e: raise PlanError('Invalid expression') from e
            # Validate syntax now using placeholder fields, without evaluating it.
            allowed = (ast.Expression,ast.BinOp,ast.UnaryOp,ast.Add,ast.Sub,ast.Mult,ast.Div,
                       ast.USub,ast.UAdd,ast.Name,ast.Attribute,ast.Subscript,ast.Load,ast.Constant)
            if any(not isinstance(n,allowed) for n in ast.walk(tree)):
                raise PlanError('Unsupported expression syntax')
            for n in ast.walk(tree):
                if isinstance(n,ast.Name): yield n.id
        else:
            for v in value.values(): yield from dependencies(v)


def validate_reference_types(value, schema):
    if isinstance(value, dict):
        if '$ref' in value:
            ref = value['$ref']
            if isinstance(ref,str) and '.' not in ref and 'select' not in value and schema.get('type') in ('string','number','integer','array','boolean'):
                raise PlanError(f'{ref} is a result object; reference its .body, .sketch or measured field explicitly')
            return
        if '$expr' in value or '$select' in value: return
        for key,item in value.items():
            validate_reference_types(item,schema.get('properties',{}).get(key,{}))
    elif isinstance(value,list):
        for item in value: validate_reference_types(item,schema.get('items',{}))
    elif type(value) is float and not math.isfinite(value):
        raise PlanError('Non-finite literal is not allowed')


def template_schema(schema):
    """Allow runtime references at any value position, validate literals before editing."""
    from copy import deepcopy
    literal = deepcopy(schema)
    if 'properties' in literal:
        literal['properties'] = {k: template_schema(v) for k,v in literal['properties'].items()}
    if isinstance(literal.get('items'), dict):
        literal['items'] = template_schema(literal['items'])
    reference = {'type':'object','properties':{'$ref':{'type':'string'},'select':{'type':'object'}},
                 'required':['$ref'],'additionalProperties':False}
    expr = {'type':'object','properties':{'$expr':{'type':'string'}},'required':['$expr'],'additionalProperties':False}
    selector = {'type':'object','properties':{'$select':{'type':'object'}},'required':['$select'],'additionalProperties':False}
    return {'anyOf':[literal, reference, expr, selector]}


def validate_plan(plan, definitions):
    if not isinstance(plan, dict) or set(plan) - {'steps','summary'}:
        raise PlanError('Plan must contain steps and optional summary')
    steps = plan.get('steps')
    if not isinstance(steps, list) or not 1 <= len(steps) <= 64:
        raise PlanError('Expected 1..64 ordered steps')
    from jsonschema import Draft202012Validator
    raw_schemas = {d['name']:d['input_schema'] for d in definitions}
    schemas = {d['name']: Draft202012Validator(template_schema(d['input_schema'])) for d in definitions}
    names = set(schemas)
    seen = set()
    for s in steps:
        if not isinstance(s,dict) or set(s) != {'id','tool','args'}:
            raise PlanError('Each step requires exactly id, tool, args')
        if not isinstance(s['id'],str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}',s['id']) or s['id'] in seen:
            raise PlanError('Invalid or duplicate step ID')
        if s['tool'] not in names or not isinstance(s['args'],dict):
            raise PlanError(f'Unknown primitive {s["tool"]!r} or invalid args in step {s["id"]!r}; $select/$ref/$expr are argument expressions, never tools')
        validate_reference_types(s['args'],raw_schemas[s['tool']])
        problem = next(schemas[s['tool']].iter_errors(s['args']), None)
        if problem:
            raise PlanError(f'Invalid argument template in {s["id"]}: {problem.message}')
        if set(dependencies(s['args'])) - seen:
            raise PlanError('References must point to earlier steps')
        seen.add(s['id'])
    return plan


def execute_plan(plan, runner, definitions, out_dir=None, log=None):
    validate_plan(plan, definitions)
    validator = Validator(definitions)
    results, events, snapshots = {}, [], []
    out_dir = Path(out_dir) if out_dir else None
    started = time.monotonic()
    def persist():
        if out_dir:
            write_json(out_dir/'execution.json', {'events':events,'snapshots':snapshots,
                       'seconds':time.monotonic()-started})
    for s in plan['steps']:
        t = time.monotonic()
        event = {'id':s['id'],'tool':s['tool'],'planned_args':s['args']}
        previous = runner.session.model
        try:
            args = resolve(s['args'], results, runner.session)
            event['args'] = args
            problem = validator.problem(ToolCall(s['id'],s['tool'],args))
            if problem: raise PlanError(problem)
            content, error = runner.run(s['tool'],args)
            result = json.loads(next(b['text'] for b in content if b['type']=='text'))
            event.update(result=result, is_error=error)
            if error: raise PlanError(str(result))
            results[s['id']] = result
        except Exception as e:
            event.update(is_error=True,error=f'{type(e).__name__}: {e}',seconds=time.monotonic()-t)
            events.append(event);persist()
            if log: log('tool',event)
            return {'ok':False,'failed_step':s['id'],'error':str(e),'events':events,
                    'snapshots':snapshots,'seconds':time.monotonic()-started}
        event['seconds'] = time.monotonic()-t
        events.append(event)
        if out_dir and runner.session.model is not previous:
            from . import cad
            path=out_dir/f'edit_{len(snapshots)+1:03d}.step'
            cad.save_step(runner.session.model.shape,path)
            snapshots.append({'index':len(snapshots)+1,'tool':s['tool'],'args':args,
                              'step':str(path),'volume_mm3':runner.session.model.volume})
        persist()
        if log: log('tool',event)
    return {'ok':True,'events':events,'snapshots':snapshots,'seconds':time.monotonic()-started}


def write_json(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str))
    tmp.replace(path)


PLAN_TOOL = {'name':'submit_plan','description':'Submit the entire ordered primitive program for this edit in one call.',
 'input_schema':{'type':'object','properties':{'summary':{'type':'string'},'steps':{'type':'array','items':{
 'type':'object','properties':{'id':{'type':'string'},'tool':{'type':'string'},'args':{'type':'object'}},
 'required':['id','tool','args'],'additionalProperties':False}}},'required':['steps'],'additionalProperties':False}}

REPORT_TOOL = {'name':'final_verdict','description':'Report whether the final exported geometry satisfies the request, based only on supplied evidence.',
 'input_schema':{'type':'object','properties':{'verdict':{'type':'string','enum':['pass','fail','unknown']},
 'summary':{'type':'string'},'evidence':{'type':'array','items':{'type':'string'}},
 'limitations':{'type':'array','items':{'type':'string'}}},'required':['verdict','summary','evidence','limitations'],'additionalProperties':False}}

PLAN_SYSTEM = '''You are a CAD editing program planner. Use the supplied original geometry and request to return exactly one submit_plan call containing the complete edit program. Catalog entries are operations inside the plan. Do not stop after the first step. Units: mm, mm³, ml. All points are world coordinates.
The executor runs your entire program without another LLM call between steps. Existing IDs in the initial model are valid until removed. NEVER guess new H/T/F/S/D IDs. Use data references:
- {"$ref":"cut_upper.body"} reads a preceding step's body handle. Sketches use {"$ref":"sketch_step.sketch"}; use the documented result field.
- {"$ref":"drill","select":{"kind":"hole","expect_count":1}} selects the sole NEW hole in drill.added, returning its actual ID. Multiple candidates MUST be narrowed with where (dot paths on the public feature), or all=true with the exact expect_count.
- {"$select":{"kind":"face","where":{"surface":"plane","normal":[0,0,1],"centroid":[0,0,10]},"expect_count":1}} resolves a current feature by measured geometry; field can request centroid instead of id. Use only grounded conditions, never choose arbitrarily.
- {"$expr":"(capacity.capacity_ml - 100) * 1000 / slice.volume_mm3"} evaluates numeric + - * / with preceding result fields. Numeric list indices such as upper.bbox_min[2] are supported. No function calls, loops or arbitrary code. References and expressions can appear at any nesting depth in args, including vector components.
You may schedule measurement operations whose results are REQUIRED to compute later edits; they are not intermediate acceptance checks. Do NOT add render_views, get_model, export_step, compare_bodies, or other final checks to the program. Export, final measurements and review happen automatically after ALL edits. Do not include trailing checks. Reject ambiguous requests rather than invent dimensions.
The tool field must be a primitive name from the catalog. $select, $ref and $expr are expressions INSIDE args, never tool names or standalone steps.
Use temporary immutable body handles for clipping/transform/boolean; these only change the main shape on apply_body. After transform_body, you MUST apply_body its .body before hole/thread or current-feature selection can operate on the transformed geometry. Preserve required geometry. Geometry failures stop the program. All required arguments must be supplied exactly according to the primitive schemas.
Exact result contracts: clip_body, create_body, transform_body, boolean_bodies, extrude_body, revolve_body return OBJECTS {body: "D...", volume_mm3: number, bbox_min: [...], bbox_max: [...]}. measure_capacity returns the same fields PLUS capacity_ml. inspect_body returns measurement fields including volume_mm3. create_sketch returns {sketch: "S...", ...}. Therefore a body argument must use {"$ref":"step_name.body"}; {"$ref":"step_name"} is an entire OBJECT and is invalid as a string body handle. This applies to EVERY body input, including boolean_bodies.a/b and apply_body.body. Never omit .body.
Clip semantics: below keeps coordinate <= position; above keeps coordinate >= position. To retain a slice from lo to hi with lo < hi, FIRST keep below hi, THEN keep above lo (or above lo followed by below hi). Keeping above hi AND below lo is empty and will fail. The second clip takes the FIRST clip's .body. Use the final slice's .volume_mm3 directly for its measured volume; do not add redundant inspect_body steps.
Initial observations contain only the input STEP and its measured geometry; no target shape or teacher plan is available.
'''

REVIEW_SYSTEM = '''Review the FINAL saved CAD geometry against the original user request. Do not edit anything. Call final_verdict exactly once. Use supplied final model, measured checks, execution success and images. A failed independent requirement means fail; insufficient evidence means unknown. Never claim that visual appearance alone proves dimensions, capacity or wall thickness. Use JSON arrays of short plain strings for evidence and limitations; an empty list is []. Never embed a JSON document or a serialized list inside a string. Cite only values supplied in checks or measured model fields. If a reference-shape comparison is supplied, describe that comparison directly. Mention unsupported conditions in limitations. Respond in Korean.'''
