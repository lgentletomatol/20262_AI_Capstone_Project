"""LLM에 노출하는 도구 정의와 실행기.

형상 도구는 Fusion 기본 명령 단위다(Create Sketch, Extrude, Hole, Thread, Press Pull,
Fillet, Chamfer, Delete Face …). "나사 규격 바꾸기" 같은 의도 단위 도구는 두지 않고,
에이전트가 이 명령들을 조합한다. 자유 코드 실행 대신 이 목록만 쓰게 해야
연산마다 결과를 실측 검증할 수 있다.
"""
from __future__ import annotations

import base64
import json
import tempfile
from pathlib import Path

from .render import render
from .session import EditSession, ToolError
from .cad import CadError


def _tool(name: str, description: str, props: dict, optional=()) -> dict:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": props,
            "required": [key for key in props if key not in optional],
            "additionalProperties": False,
        },
    }


_STR = {"type": "string"}
_NUM = {"type": "number"}
_INT = {"type": "integer"}
_BOOL = {"type": "boolean"}
_IDS = {"type": "array", "items": _STR}
_PT = {"type": "array", "items": _NUM}                       # [x, y, z]
_INTS = {"type": "array", "items": _INT}
_EDGES = {"type": "array", "items": {"type": "array", "items": _STR}}


def _enum(*values: str) -> dict:
    return {"type": "string", "enum": list(values)}


_OPERATION = _enum("join", "cut", "intersect")

TOOLS = [
    # --- Inspect
    _tool("analyze_encoder", "Run the supplied pythonocc encoder on the current STEP snapshot, geometrically map original F0-based IDs to agent IDs. Groups are candidates; never treat encoder F IDs as agent F IDs. Refresh after edits.", {}),
    _tool("get_model",
          "현재 형상의 바운딩 박스, 부피, 인식된 피처(T 나사산, H 구멍, B 보스, P 포켓, R 필렛)와 "
          "면(F: 모든 평면, 그리고 피처에 속하지 않은 곡면)의 수치를 JSON으로 돌려준다. 단위 mm, 전역 좌표. "
          "ID는 연산 뒤에도 같은 형상을 가리키도록 유지된다. 다른 도구는 면과 모서리를 이 ID로 가리킨다.", {}),
    _tool("render_views",
          "ID 라벨을 붙인 4면도(iso, top, front, right) 이미지를 돌려준다. "
          "'왼쪽', '위쪽', '큰 구멍' 같은 위치·외형 표현을 ID로 연결할 때 쓴다. "
          "라벨은 솔리드를 뚫고 보이므로 가려진 피처도 표시된다.", {}),
    _tool("measure",
          "Inspect > Measure. a와 b 사이 최소 거리, 두 평면이면 각도와 평면 간 거리, 두 축(H/B/T)이면 "
          "축 각도와 축 간 거리. b를 빈 문자열로 주면 a의 치수만 돌려준다.",
          {"a": _STR, "b": _STR}),
    # --- Sketch
    _tool("create_sketch",
          "Create Sketch. plane은 'XY', 'XZ', 'YZ' 또는 평면 ID(F*). offset은 Offset Plane 거리"
          "(평면 법선 방향, 보통 0). 평면 ID면 법선은 그 면의 바깥 법선이다. 스케치 ID(S*)와 "
          "법선, u/v 축을 돌려준다. 이후 곡선 도구의 점은 전역 좌표로 주고 스케치 평면에 투영된다.",
          {"plane": _STR, "offset": _NUM}),
    _tool("sketch_circle", "Sketch > Center Diameter Circle.",
          {"sketch": _STR, "center": _PT, "diameter": _NUM}),
    _tool("sketch_rectangle",
          "Sketch > 2-Point Rectangle. 두 맞꼭짓점(전역 좌표). 변은 스케치 u/v 축과 나란하다.",
          {"sketch": _STR, "corner1": _PT, "corner2": _PT}),
    _tool("sketch_polygon",
          "Sketch > Polygon. inscribed=true면 꼭짓점이 반지름 원 위(Inscribed), false면 변이 원에 접한다"
          "(Circumscribed: 육각 맞변 s는 radius=s/2). angle은 u축에서 첫 꼭짓점까지 각도(도).",
          {"sketch": _STR, "center": _PT, "sides": _INT, "radius": _NUM,
           "inscribed": _BOOL, "angle": _NUM}),
    _tool("sketch_polyline",
          "Sketch > Line. 점들을 차례로 잇고 마지막 점을 첫 점에 이어 닫는다(회전용 단면 등).",
          {"sketch": _STR, "points": {"type": "array", "items": _PT}}),
    # --- Create
    _tool("extrude",
          "Create > Extrude. 곡선 도구가 돌려준 프로필 번호로 고른다(빈 배열이면 전부). 루프 안에 든 루프는 "
          "빠진 영역이 된다(링 프로필). operation: join(살 붙이기), cut(깎기), intersect(겹친 부분만 남김). "
          "direction: positive(스케치 법선 쪽), negative(반대), symmetric(양쪽으로 distance/2씩). "
          "extent: distance 또는 all(모델 끝까지, distance 무시). 면 위 스케치에서 몸체 안쪽으로 가려면 negative.",
          {"sketch": _STR, "profiles": _INTS, "operation": _OPERATION,
           "direction": _enum("positive", "negative", "symmetric"),
           "extent": _enum("distance", "all"), "distance": _NUM}),
    _tool("revolve",
          "Create > Revolve. 프로필을 axis_point를 지나는 axis_direction 축 둘레로 angle도(360이면 한 바퀴) "
          "회전한다. 프로필이 축을 가로지르면 안 된다. 모따기 원뿔, 홈, 카운터싱크 등에 쓴다.",
          {"sketch": _STR, "profiles": _INTS, "operation": _OPERATION,
           "axis_point": _PT, "axis_direction": _PT, "angle": _NUM}),
    _tool("hole",
          "Create > Hole (Simple, 평평한 바닥). 평면 F* 위 centers 점들(전역 좌표, 그 면 위)에서 면 안쪽으로 "
          "뚫는다. extent: distance(깊이 depth) 또는 all(관통, depth 무시).",
          {"face": _STR, "centers": {"type": "array", "items": _PT}, "diameter": _NUM,
           "extent": _enum("distance", "all"), "depth": _NUM}),
    _tool("thread",
          "Create > Thread (Modeled, ISO Metric profile). face가 구멍(H*)이면 암나사, 보스(B*)면 수나사. "
          "nominal_diameter는 호칭경(M3.5면 3.5), pitch 0이면 ISO 보통 피치. length 0이면 원통 전체, 아니면 "
          "구멍 입구(axis_out 쪽 끝)나 보스 윗면에서부터 그 길이. 원통 지름은 골지름~호칭경 사이여야 하고"
          "(암나사는 탭 드릴 지름 = 호칭경 - 피치가 무난), 결과 원통은 규격 치수로 맞춰진다. "
          "이미 나사산(T*)이 있는 원통은 먼저 메워서 평범한 구멍/축으로 만든 뒤 쓴다.",
          {"face": _STR, "nominal_diameter": _NUM, "pitch": _NUM,
           "hand": _enum("right", "left"), "length": _NUM}),
    # --- Modify
    _tool("press_pull",
          "Modify > Press Pull. 평면(F*)은 바깥 법선 방향으로 distance 이동(+ 살 붙임, - 깎음), "
          "구멍(H*)은 벽을 distance만큼 안쪽으로 옮긴다(지름이 2*distance 줄어듦, -면 구멍이 커짐). "
          "여러 면에 같은 거리를 차례로 적용한다. 접선 필렛이 붙은 평면은 단차가 생기므로 거부된다.",
          {"faces": _IDS, "distance": _NUM}),
    _tool("fillet",
          "Modify > Fillet (Constant radius). edges는 [면 ID, 면 ID] 쌍의 목록이고 각 쌍은 두 면(피처면 그 "
          "피처의 면들)이 만나는 모서리 전부를 뜻한다. 두 번째에 '*'를 주면 첫 면의 모든 모서리, 같은 ID를 "
          "두 번 주면 그 피처 안쪽 모서리.",
          {"edges": _EDGES, "radius": _NUM}),
    _tool("chamfer", "Modify > Chamfer (Equal distance). edges 형식은 fillet과 같다.",
          {"edges": _EDGES, "distance": _NUM}),
    _tool("delete_faces",
          "Modify > Delete Face. 면(F*)이나 피처(H/B/P/R/T)의 면을 지우고 주변 면을 연장해 메운다. "
          "구멍·나사산을 지우면 막히고, 필렛·모따기를 지우면 날카로운 모서리로 돌아간다. 주변 면 연장이 "
          "모호하면 결과가 기대와 다를 수 있으니 added/changed를 확인한다.",
          {"faces": _IDS}),
    # --- 세션
    _tool("undo", "마지막 형상 연산 하나를 되돌린다(스케치는 남는다).", {}),
    _tool("export_step",
          "현재 형상을 출력 STEP 파일로 저장하고 다시 읽어 부피가 같은지 확인한다. "
          "사용자가 저장을 요청했을 때만 쓴다.", {}),
]

TOOLS += [
    _tool("inspect_body", "Classify and measure current, D* solid, G* surface/curve or TM* triangle mesh. Reports representation and possible next tools. Surface/mesh volume is null; mesh closure is not a solid validity certificate. Units mm, mm², mm³.", {"body":_STR}),
    _tool("create_body", "Create independent OCCT primitive. box size=xyz; cylinder=[radius,0,height]; cone=[r1,r2,height]; sphere=[radius,0,0]. Does not edit current until apply_body.", {"kind":_enum("box","cylinder","cone","sphere"),"origin":_PT,"size":_PT,"axis":_PT}),
    _tool("shorten_bottle_body", "Remove length mm of straight Z-aligned bottle wall immediately below split_z. Upper part fixed, bottom translated up. Returns temporary .body.", {"body":_STR,"split_z":_NUM,"length":_NUM}),
    _tool("drill_mounting_pair", "Cut two equal Z-axis mounting bores on an X row centered at midpoint (starting z), spacing center to center, diameter and positive depth along +Z, all mm. Both cutter volumes must lie in material. Returns temporary .body.", {"body":_STR,"midpoint":_PT,"spacing":_NUM,"diameter":_NUM,"depth":_NUM}),
    _tool("extend_bottle_body", "Extend a constant-section Z-aligned bottle downward by length mm, keeping the upper body fixed. split_z and split_z-length must lie inside the same straight wall. Returns a temporary {body, volume_mm3, bbox_min, bbox_max}; apply_body to commit or pass .body to later primitives.", {"body":_STR,"split_z":_NUM,"length":_NUM}),
    _tool("clip_body", "Split body at coordinate plane. axis=0/1/2 (X/Y/Z); keep below or above position. Returns immutable D* snapshot; current unchanged.", {"body":_STR,"axis":_INT,"position":_NUM,"side":_enum("below","above")}),
    _tool("transform_body", "Move/rotate/scale body snapshot; positive xyz scale about axis_point, then rotation degrees, then translation. Identity scale=[1,1,1]. Returns D*. Preserve neck by clipping and moving only lower body.", {"body":_STR,"translation":_PT,"axis_point":_PT,"axis_direction":_PT,"angle":_NUM,"scale":_PT}),
    _tool("boolean_bodies", "Join/cut/intersect two body handles (or current). Returns D*; current unchanged.", {"a":_STR,"b":_STR,"operation":_OPERATION}),
    _tool("apply_body", "Commit a temporary D* as current model after single-solid validity checks. Undo restores previous model.", {"body":_STR}),
    _tool("measure_capacity", "Measure internal empty space, not material volume. axis=0/1/2, level=fill plane, seed=point inside liquid. Rejects cavities open to outside. ml=mm³/1000. Returns cavity body D* for further measurements.", {"body":_STR,"axis":_INT,"level":_NUM,"seed":_PT}),
    _tool("compare_bodies", "Compare preserved snapshots by matched face type/area/centroid and bidirectional boundary-to-face distances at 0.001mm. Reports sampled verification, not an exact boolean proof. Clip same region before and after.", {"a":_STR,"b":_STR}),
]

TOOLS += [
    _tool("extrude_body","Extrude one sketch profile to an independent body; signed distance along sketch normal. Returns D*.",{"sketch":_STR,"profile":_INT,"distance":_NUM}),
    _tool("revolve_body","Revolve one sketch profile into independent body D*.",{"sketch":_STR,"profile":_INT,"axis_point":_PT,"axis_direction":_PT,"angle":_NUM}),
    _tool("loft_body","Loft 2+ closed sections into solid D*. One profile per sketch; use separate inner loft and cut for hollow loft.",{"sketches":_IDS,"profiles":_INTS,"ruled":_BOOL}),
    _tool("sweep_body","Sweep sketch profile along open polyline path in world coordinates; path starts on section plane. Returns D*.",{"sketch":_STR,"profile":_INT,"path":{"type":"array","items":_PT}}),
    _tool("inspect_body_faces","Read all raw face indices of a body snapshot; indices differ from agent F IDs.",{"body":_STR}),
    _tool("shell_body","Shell solid by removing face indices from inspect_body_faces. Negative thickness=inward; positive=outward. Returns D*.",{"body":_STR,"remove_faces":_INTS,"thickness":_NUM}),
    _tool("mirror_body","Mirror a body about a plane defined by point and normal; returns D*.",{"body":_STR,"point":_PT,"normal":_PT}),
    _tool("pattern_body","Pattern 1..100 body instances; translation and rotation angle are per-instance increments. Returns compound D*; boolean union before single-solid apply_body.",{"body":_STR,"count":_INT,"translation":_PT,"axis_point":_PT,"axis_direction":_PT,"angle":_NUM}),
    _tool("section_body","Intersect body with coordinate plane and return sampled section curves for inspection; not capacity integration.",{"body":_STR,"axis":_INT,"position":_NUM}),
    _tool("interference","Measure common solid volume and minimum separation between bodies.",{"a":_STR,"b":_STR}),
]

TOOLS += [
    _tool('create_sketch_frame','Create sketch on arbitrary plane with origin, normal and projected x direction.',{'origin':_PT,'normal':_PT,'x_direction':_PT}),
    _tool('sketch_spline','Add a closed periodic interpolating spline to sketch. 3..200 world points, projected onto plane.',{'sketch':_STR,'points':{'type':'array','items':_PT}}),
    _tool('create_path','Create immutable G* wire: polyline, interpolated spline or three-point circular arc. Arc cannot be closed.',{'kind':_enum('polyline','spline','arc'),'points':{'type':'array','items':_PT},'closed':_BOOL}),
    _tool('helix_path','Create true cylindrical helical G* path, positive pitch/radius, <=100 turns; reports start/end. Use sweep_path to make coil.',{'origin':_PT,'axis':_PT,'radius':_NUM,'pitch':_NUM,'turns':_NUM,'hand':_enum('right','left')}),
    _tool('sweep_path','Sweep one closed sketch loop along a G* curve/helix to D*. Profile must be placed at path start; frenet=false uses corrected Frenet.',{'sketch':_STR,'profile':_INT,'path':_STR,'frenet':_BOOL}),
    _tool('clip_body_plane','Clip solid by arbitrary plane; negative retains dot(x-point,normal)<=0; positive retains >=0.',{'body':_STR,'point':_PT,'normal':_PT,'side':_enum('negative','positive')}),
    _tool('split_body_plane','Split solid into both sides of arbitrary plane, return D* for each side, verify volume conservation.',{'body':_STR,'point':_PT,'normal':_PT}),
    _tool('split_body_tool','Split body with solid D* or surface G*, return independent D* pieces; verify conserved volume.',{'body':_STR,'tool':_STR}),
    _tool('section_plane','Arbitrary plane section returns G* edge compound and sampled curves.',{'body':_STR,'point':_PT,'normal':_PT}),
    _tool('draft_body','Draft planar/cylindrical/conical faces about neutral plane. Raw indices from inspect_body_faces, angle in degrees. OCCT failures are rejected.',{'body':_STR,'faces':_INTS,'direction_vector':_PT,'angle':_NUM,'neutral_point':_PT,'neutral_normal':_PT}),
    _tool('replace_planar_face','Replace supporting plane and extend/trim neighbors of a convex all-planar solid. Rejects curved/nonconvex input. normal must face outward.',{'body':_STR,'face':_INT,'point':_PT,'normal':_PT}),
    _tool('move_planar_faces','Move/rotate selected supporting planes and rebuild convex all-planar solid. Rejects nonconvex and curved solids. No current edit until apply_body.',{'body':_STR,'faces':_INTS,'translation':_PT,'axis_point':_PT,'axis_direction':_PT,'angle':_NUM}),
    _tool('inspect_body_edges','Return raw edge indices, measured lengths and samples for immutable body.',{'body':_STR}),
    _tool('round_body_edges','Constant fillet radius or equal-distance chamfer on snapshot edge indices; returns D*.',{'body':_STR,'edges':_INTS,'kind':_enum('fillet','chamfer'),'size':_NUM}),
    _tool('extract_faces','Copy selected raw body faces into immutable surface G*.',{'body':_STR,'faces':_INTS}),
    _tool('patch_surface','Fill closed G* wire. planar=true for planar exact patch; false for OCCT C0 boundary filling.',{'boundary':_STR,'planar':_BOOL}),
    _tool('offset_geometry','Signed offset of surface G* or solid D*, with arc or intersection joins. Returns G* for surfaces or D* for solids.',{'geometry':_STR,'distance':_NUM,'join':_enum('arc','intersection')}),
    _tool('thicken_surface','Thicken open face/shell G* into solid D*. Signed thickness; invalid outputs rejected. OCCT offset self-intersection limits apply.',{'surface':_STR,'thickness':_NUM}),
    _tool('sew_surfaces','Sew surface G* handles. tolerance in (0,0.1] mm. make_solid requires exactly one closed orientable shell.',{'surfaces':_IDS,'tolerance':_NUM,'make_solid':_BOOL}),
    _tool('split_face','Split a selected snapshot face by on-face G* wire; volume preserved, returns D*.',{'body':_STR,'face':_INT,'path':_STR}),
    _tool('capacity_with_obstacles','Measure filled cavity minus explicit pump/insert solid handles; reports gross, displacement, net ml.',{'body':_STR,'axis':_INT,'level':_NUM,'seed':_PT,'obstacles':_IDS}),
    _tool('align_body','Rigidly align a source coordinate frame to target frame. Origin + z axis + x direction for each.',{'body':_STR,'source_origin':_PT,'source_z':_PT,'source_x':_PT,'target_origin':_PT,'target_z':_PT,'target_x':_PT}),
]

_PARAMETERS={'type':'array','items':{'type':'object','properties':{'name':_STR,'expression':_STR},'required':['name','expression'],'additionalProperties':False}}
_CONSTRAINTS={'type':'array','items':{'type':'object','properties':{'kind':_enum('fixed','horizontal','vertical','distance','coincident','parallel','perpendicular','equal_length','angle','midpoint','symmetric'),'indices':_INTS,'values':_PT},'required':['kind','indices','values'],'additionalProperties':False}}
TOOLS += [
    _tool('evaluate_parameters','Evaluate bounded numeric expression DAG without arbitrary code. References to names; + - * / **, sqrt, sin/cos/tan (radians), abs/min/max/pi. Reject cycles.',{'definitions':_PARAMETERS}),
    _tool('constrained_polygon','Solve 2D sketch points under geometric constraints and create a closed polygon. Fixed takes [point] and [x,y]; distance takes [a,b] and [mm]; angle takes [a,b,c,d] and signed degrees. Symmetric takes [pointA,pointB,axisStart,axisEnd], no values. Reports remaining DOF; rejects conflicting/degenerate results.',{'sketch':_STR,'points':{'type':'array','items':_PT},'constraints':_CONSTRAINTS}),
    _tool('define_recipe','Define and trial-run a declarative primitive recipe on an isolated model. Arguments reference $params.name or $step.field. result e.g. $cut.body. Saves base snapshot; current unchanged. No arbitrary code or recursive recipes.',{'name':_STR,'parameters':_PARAMETERS,'steps':{'type':'array','items':{'type':'object','properties':{'id':_STR,'tool':_STR,'arguments':{'type':'object'}},'required':['id','tool','arguments'],'additionalProperties':False}},'result':_STR}),
    _tool('rebuild_recipe','Recompute saved primitive recipe and dependent dimensions using named numeric parameter overrides. Returns D* and full tool usage trace; apply_body explicitly to commit.',{'name':_STR,'overrides':{'type':'array','items':{'type':'object','properties':{'name':_STR,'value':_NUM},'required':['name','value'],'additionalProperties':False}}}),
]

TOOLS += [
    _tool('measure_mass','Measure solid volume, surface area, center of mass and inertia with explicit density in g/cm3. No assumed material.',{'body':_STR,'density_g_cm3':_NUM}),
    _tool('sample_wall_thickness','Sample inward-normal thickness over face UV grids (2..15). Reports minimum sampled thickness, never certifies global minimum.',{'body':_STR,'grid':_INT}),
    _tool('analyze_draft','Sample surface draft angles and pull-direction ray blockage. Signed draft=asin(normal dot pull). Grid 2..15; no global undercut/support certificate. Optional sample_format: full (default) returns each point; face_summary returns per-face sample counts, angle ranges and coordinate ranges projected onto the unit pull direction. If ranges straddle a decision threshold, request full samples.',{'body':_STR,'pull_direction':_PT,'grid':_INT,'minimum_angle':_NUM,'sample_format':_enum('full','face_summary')},optional=('sample_format',)),
    _tool('check_motion','Check overlap/separation at 2..200 rigid motion samples, including endpoints. Translation and rotation interpolate from zero. Cannot certify continuous collision-free path.',{'body':_STR,'obstacles':_IDS,'translation':_PT,'axis_point':_PT,'axis_direction':_PT,'angle':_NUM,'steps':_INT}),
    _tool('tolerance_stack','Linear worst-case interval stack of explicit nominal values, asymmetric minus/plus tolerances, signed coefficients. No statistical independence assumption.',{'terms':{'type':'array','items':{'type':'object','properties':{'nominal':_NUM,'minus':_NUM,'plus':_NUM,'coefficient':_NUM},'required':['nominal','minus','plus','coefficient'],'additionalProperties':False}}}),
    _tool('create_assembly','Create immutable assembly A* from D* components in world coordinates. Unique names; parent name must precede child, empty string for root. No current edit.',{'components':{'type':'array','items':{'type':'object','properties':{'name':_STR,'body':_STR,'parent':_STR},'required':['name','body','parent'],'additionalProperties':False}}}),
    _tool('define_joint','Add a fixed, revolute (degrees) or slider (mm) tree joint to a component. Axis/point in original assembly world frame; follows parent motion. Limits must contain zero. Returns new A*. Closed-loop solving unsupported.',{'assembly':_STR,'component':_STR,'kind':_enum('fixed','revolute','slider'),'point':_PT,'axis':_PT,'minimum':_NUM,'maximum':_NUM}),
    _tool('set_joint','Set joint value within its limits and recompute descendants. Returns new A*; original assembly unchanged.',{'assembly':_STR,'component':_STR,'value':_NUM}),
    _tool('assembly_component','Extract one placed component from A* as independent immutable D*.',{'assembly':_STR,'component':_STR}),
    _tool('replace_component','Replace one assembly component using body in ORIGINAL assembly coordinates; preserve joints and other instances. Returns new A*.',{'assembly':_STR,'component':_STR,'body':_STR}),
    _tool('inspect_assembly','Measure pairwise overlap volumes and distances of placed components in A*.',{'assembly':_STR}),
    _tool('read_step_assembly','Read STEP XDE assembly hierarchy and instance placements, returning node tree and independent D* handles; committed model unchanged.',{'path':_STR}),
]

TOOLS += [
    _tool('offset_body_faces','Offset selected snapshot faces by signed normal distance; extends/intersects neighbors through OCCT offset kernel. Returns D*, rejects invalid results.',{'body':_STR,'faces':_INTS,'distance':_NUM}),
    _tool('remove_body_faces','Remove selected raw faces and heal neighboring surfaces using OCCT defeaturing. Returns D*; fails if no faces removed.',{'body':_STR,'faces':_INTS}),
    _tool('trim_surface','Trim surface G* by solid D*: keep inside or outside material. Returns G*.',{'surface':_STR,'tool':_STR,'keep':_enum('inside','outside')}),
    _tool('curves_to_sketch','Connect coplanar G* edges (e.g. section_plane) into closed sketch loops. Reject open/nonplanar curves.',{'geometry':_STR,'sketch':_STR}),
    _tool('pattern_path','Place 2..100 body copies at equal arc-length positions along G* path; includes open endpoints, avoids duplicate closed endpoint. Map origin to each position; optionally align forward vector with tangent.',{'body':_STR,'path':_STR,'count':_INT,'origin':_PT,'forward':_PT,'align_tangent':_BOOL}),
    _tool('export_geometry','Save D*/current or surface G* as STEP or STL beside configured output. Reopens STEP, or verifies binary STL topology and volume. linear deflection mm; angular deflection radians.',{'geometry':_STR,'format':_enum('step','stl'),'linear_deflection':_NUM,'angular_deflection':_NUM}),
]

TOOLS += [
    _tool('bspline_surface','Create non-rational clamped B-spline surface G* from 2..30 by 2..30 XYZ poles, degrees 1..8 less than pole counts. Uniform knot spacing. No T-spline/form topology.',{'poles':{'type':'array','items':{'type':'array','items':_PT}},'u_degree':_INT,'v_degree':_INT}),
    _tool('edit_surface_poles','Edit zero-based control poles of a bspline_surface snapshot, return new G*. Original remains unchanged.',{'surface':_STR,'edits':{'type':'array','items':{'type':'object','properties':{'u':_INT,'v':_INT,'point':_PT},'required':['u','v','point'],'additionalProperties':False}}}),
]

TOOLS += [
    _tool('bend_sheet','Create one cylindrical sheet bend with two tangent straight flanges; returns formed and flat D* plus bend allowance. Explicit K-factor; no automatic unfolding of arbitrary imported sheet or springback model. Bend in XY, width along Z.',{'thickness':_NUM,'width':_NUM,'inner_radius':_NUM,'angle':_NUM,'flange_before':_NUM,'flange_after':_NUM,'k_factor':_NUM}),
    _tool('cantilever_check','Analytical rectangular cantilever end-deflection check: length/width/thickness mm, Young modulus MPa, tip deflection mm. Requires L/t>=10 and abs(deflection)/L<=.1. Reports force, root strain/stress; no fatigue or snapfit certification.',{'length':_NUM,'width':_NUM,'thickness':_NUM,'young_modulus':_NUM,'tip_deflection':_NUM}),
    _tool('involute_gear','Create zero-shift sampled involute spur gear D*: module mm, teeth integer, pressure angle degrees, thickness/bore/backlash mm, 8..128 samples per flank. Rejects gears needing undercut model. Radial root transitions, no hob fillet or strength rating.',{'module':_NUM,'teeth':_INT,'pressure_angle':_NUM,'thickness':_NUM,'bore':_NUM,'backlash':_NUM,'samples':_INT}),
    _tool('helical_spring','Create constant-pitch round-wire cylindrical spring D* using true helix and OCCT sweep. Pitch > wire diameter; open unground ends. Verifies volume against centerline length.',{'mean_radius':_NUM,'wire_radius':_NUM,'pitch':_NUM,'turns':_NUM,'hand':_enum('right','left')}),
]

TOOLS += [
    _tool('tetrahedralize_body','Generate actual linear tetrahedral mesh M* from D*/current in isolated Gmsh process. size mm; max 15000 nodes/80000 tets; reject >2% volume drift. Refine and compare solutions for convergence.',{'body':_STR,'size':_NUM}),
    _tool('define_tetra_mesh','Register explicit finite 3D nodes and zero-based 4-node tetrahedra as M*. Reject degenerate/duplicate cells and unused nodes; does not prove arbitrary input cells do not overlap.',{'nodes':{'type':'array','items':_PT},'elements':{'type':'array','items':_INTS}}),
    _tool('select_mesh_nodes','Select node indices inside inclusive world XYZ box, mm. Use narrow boxes for geometric boundary conditions.',{'mesh':_STR,'minimum':_PT,'maximum':_PT}),
    _tool('linear_elasticity','Solve actual linear static isotropic tetrahedral elasticity. E in MPa, Poisson ratio <.49, prescribed displacement mm. Each load total_force_N is divided equally over its nodes. Reject singular constraints; return V* summary. No contact, plasticity, fatigue or automatic mesh convergence.',{'mesh':_STR,'young_modulus':_NUM,'poisson_ratio':_NUM,'constraints':{'type':'array','items':{'type':'object','properties':{'nodes':_INTS,'axes':_INTS,'values':_PT},'required':['nodes','axes','values'],'additionalProperties':False}},'loads':{'type':'array','items':{'type':'object','properties':{'nodes':_INTS,'total_force_N':_PT},'required':['nodes','total_force_N'],'additionalProperties':False}}}),
    _tool('steady_heat','Solve actual steady isotropic conduction on M*. Conductivity W/(m K), temperatures Celsius, heat loads total power W divided over nodes. Other boundaries insulated. Return V*. No convection/radiation/transient terms.',{'mesh':_STR,'conductivity':_NUM,'temperatures':{'type':'array','items':{'type':'object','properties':{'nodes':_INTS,'temperature_C':_NUM},'required':['nodes','temperature_C'],'additionalProperties':False}},'heat_loads':{'type':'array','items':{'type':'object','properties':{'nodes':_INTS,'total_power_W':_NUM},'required':['nodes','total_power_W'],'additionalProperties':False}}}),
    _tool('simulation_values','Inspect 1..200 selected node or element results of simulation V*: displacement/reaction or stress/strain, temperature or heat flux.',{'simulation':_STR,'location':_enum('nodes','elements'),'indices':_INTS}),
]

TOOLS += [
    _tool('read_stl_mesh','Read STL into immutable TM* triangle mesh, <=20000 triangles/32 MiB, coordinates interpreted as mm. Reports holes, nonmanifold edges and winding conflicts.',{'path':_STR}),
    _tool('repair_triangle_mesh','Weld vertices within explicit mm tolerance and remove duplicate/degenerate triangles. Returns new TM* with topology report; does not fill holes or fix winding automatically.',{'triangle_mesh':_STR,'weld_tolerance':_NUM}),
    _tool('mesh_to_faceted_body','Convert a closed oriented single-shell TM* mesh <=5000 triangles to sewn B-rep D*. Merge coplanar faces where possible; does not automatically infer curved surfaces.',{'triangle_mesh':_STR,'tolerance':_NUM}),
    _tool('fit_point_surface','Fit 4..20000 XYZ samples to plane, sphere or cylinder; cylinder axis supplied. Reject max residual above tolerance mm. Plane returns convex-hull G*, sphere/cylinder full D* primitive.',{'points':{'type':'array','items':_PT},'kind':_enum('plane','sphere','cylinder'),'axis':_PT,'tolerance':_NUM}),
    _tool('fit_mesh_patch','Fit selected TM* triangle vertices and centroids to plane/sphere/cylinder with max-residual tolerance. Does not infer patch segmentation or trimmed boundary.',{'triangle_mesh':_STR,'triangles':_INTS,'kind':_enum('plane','sphere','cylinder'),'axis':_PT,'tolerance':_NUM}),
    _tool('interpolate_surface_grid','Interpolate an ordered 4..30 by 4..30 grid of 3D samples into a B-spline surface G*. Verify sample-to-surface distance <=.001 mm.',{'points':{'type':'array','items':{'type':'array','items':_PT}}}),
]

TOOLS += [
    _tool('export_drawing','Export A3 SVG using actual OCCT orthographic hidden-line projection. Geometry D*/G*/current/A*. Explicit world-point projected linear dimensions, symmetric tolerances, notes and assembly BOM. Scale must fit sheet. No GD&T or automatic datum selection.',{'geometry':_STR,'views':{'type':'array','items':_enum('top','front','right','iso')},'dimensions':{'type':'array','items':{'type':'object','properties':{'view':_STR,'point1':_PT,'point2':_PT,'axis':_enum('x','y'),'tolerance':_NUM,'offset':_NUM},'required':['view','point1','point2','axis','tolerance','offset'],'additionalProperties':False}},'notes':_IDS,'title':_STR,'scale':_NUM}),
]

TOOLS += [
    _tool('define_milling_path','Define C* straight vertical-endmill path: world mm points, rapid/feed mode for each segment, feed mm/min. Only XY-horizontal or Z-vertical segments; <=300 moves. No G-code.',{'points':{'type':'array','items':_PT},'modes':{'type':'array','items':_enum('rapid','feed')},'feed':_NUM}),
    _tool('rectangular_pocket_path','Plan rectangular XY pocket boundary+raster passes, explicit stepdown/stepover and safe Z. min/max XY from XYZ inputs; Z entries ignored. Rounded internal corners of cutter radius. Requires center-cutting endmill. Validate by simulate_milling.',{'minimum':_PT,'maximum':_PT,'top':_NUM,'bottom':_NUM,'tool_radius':_NUM,'stepover':_NUM,'stepdown':_NUM,'safe_z':_NUM,'feed':_NUM}),
    _tool('simulate_milling','Exact continuous cylindrical cutter/holder sweeps on C* XY/Z straight segments. Check fixtures, holder/stock, rapid/stock, and optional target gouge; subtract feed sweeps, return D* only on success. target empty for no design check. Explicit world +Z tool; no machine kinematics, deflection or postprocessor.',{'stock':_STR,'target':_STR,'toolpath':_STR,'tool_radius':_NUM,'flute_length':_NUM,'holder_radius':_NUM,'holder_length':_NUM,'fixtures':_IDS}),
]

TOOLS += [
    _tool('radial_cam','Create sampled cycloidal radial cam D* for translating knife-edge follower. mm geometry, degrees rise/dwell/return, 120..2000 samples; sum angles <=360, remaining angle base dwell. Returns sampled pressure angle. No roller offset/contact strength/dynamics.',{'base_radius':_NUM,'lift':_NUM,'rise_angle':_NUM,'dwell_angle':_NUM,'return_angle':_NUM,'thickness':_NUM,'bore':_NUM,'samples':_INT}),
    _tool('export_assembly_views','Export PNG assembled/exploded views and incremental assembly panels with JSON instructions. Explicit component colors RGB 0..1, display finish, exploded world translation, order and one instruction per component. <=12 components. Does not certify assembly motion.',{'assembly':_STR,'styles':{'type':'array','items':{'type':'object','properties':{'component':_STR,'color':_PT,'finish':_enum('matte','gloss','metal'),'exploded_translation':_PT},'required':['component','color','finish','exploded_translation'],'additionalProperties':False}},'order':_IDS,'instructions':_IDS}),
]

TOOLS += [
    _tool('constrained_circles','Solve circles [u,v,radius] in sketch local coordinates with fixed UV construction lines. Constraints center/radius/concentric/equal_radius/tangent_external/tangent_internal/tangent_line. Each uses circle indices except tangent_line=[circle,line], values=[side +1 or -1]. Return residual, DOF; reject conflicts. Tangent/intersecting loops yield separate circle sketches, requested sketch unchanged. Local numerical solution.',{'sketch':_STR,'circles':{'type':'array','items':_PT},'lines':{'type':'array','items':{'type':'array','items':{'type':'array','items':_NUM}}},'constraints':{'type':'array','items':{'type':'object','properties':{'kind':_enum('center','radius','concentric','equal_radius','tangent_external','tangent_internal','tangent_line'),'indices':_INTS,'values':{'type':'array','items':_NUM}},'required':['kind','indices','values'],'additionalProperties':False}}}),
]

TOOLS += [
    _tool('helical_ridges','Generate 1..8-start trapezoidal helical ridges D*, explicit root/apex radii and axial widths. pitch is axial spacing, lead=pitch*starts. Square axial ends, arbitrary start origin/axis/angle/hand. Join/cut with core separately; no standard fit certification.',{'origin':_PT,'axis':_PT,'root_radius':_NUM,'apex_radius':_NUM,'root_width':_NUM,'apex_width':_NUM,'pitch':_NUM,'length':_NUM,'starts':_INT,'start_angle':_NUM,'hand':_enum('right','left')}),
]

TOOLS += [
    _tool("resize_internal_thread", "Combo (one step, commits): fill existing internal thread T*, optionally scale the WHOLE part uniformly about the world origin by outer_scale (1 keeps the outer shape), drill tap hole (nominal-pitch) from the open end over the full (scaled) thread span, and cut the new ISO thread over its full length. pitch=0 selects ISO coarse. Returns the new thread feature.", {"thread":_STR,"nominal_diameter":_NUM,"pitch":_NUM,"hand":_enum("right","left"),"outer_scale":_NUM}),
    _tool("set_straight_wall_capacity", "Combo (one step, commits): measure the cavity filled to fill_level along Z from seed, then remove or insert straight Z-aligned wall at split_z (upper part fixed, bottom moved rigidly) so the capacity becomes target_ml. Wall and bottom thickness, neck and top are preserved. split_z and the moved length must lie inside the straight wall section. Returns capacity before/after and the length.", {"target_ml":_NUM,"fill_level":_NUM,"seed":_PT,"split_z":_NUM}),
]

from .shop_features import FEATURES
from inspect import signature
for name, (_, description, method) in FEATURES.items():
    props = {k: _STR if k == 'body' else _PT if k == 'at' else _INT if k == 'count' else _NUM
             for k in signature(method).parameters if k != 'self'}
    TOOLS.append(_tool(name, description + ' at=[x,y,z] centers feature on horizontal datum; cuts go -Z, additions +Z. Returns temporary .body.', props))

from .tool_groups import GROUPS, DISCOVERY_DESCRIPTION
TOOLS += [_tool('request_tool_group',DISCOVERY_DESCRIPTION,{'group':_enum(*GROUPS)})]

TOOL_NAMES = {t["name"] for t in TOOLS}
# 세션 메서드로 그대로 넘기는 도구 (도구 입력 이름 = 메서드 인자 이름)
_SESSION_TOOLS = TOOL_NAMES - {"get_model", "render_views", "export_step", "export_geometry", "analyze_encoder", "export_drawing", "export_assembly_views", "request_tool_group"}


class ToolRunner:
    def __init__(self, session: EditSession, out_path: Path):
        self.session = session
        self.out_path = out_path

    def _artifact_path(self, suffix: str) -> Path:
        base=self.out_path.with_name(self.out_path.stem+suffix)
        path=base;version=2
        while path.exists():
            path=base.with_name(f'{base.stem}_{version}{base.suffix}');version+=1
        return path

    def run(self, name: str, args: dict) -> tuple[list[dict], bool]:
        """(tool_result content 블록들, is_error)"""
        s = self.session
        try:
            from .service_routes import NAMES, run_route
            if name in NAMES:
                result = run_route(self, NAMES[name], args)
                return [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}], False
            if name == "request_tool_group":
                from .tool_groups import discovery_result
                return _text(discovery_result(args["group"])),False
            if name == "analyze_encoder":
                from .encoder_bridge import attach
                from . import cad
                with tempfile.TemporaryDirectory(prefix="current-encoder-") as tmp:
                    path=Path(tmp)/"current.step";cad.save_step(s.model.shape,path)
                    _,context=attach(s,path,observation_only=True)
                s.encoder_model=s.model
                return _text(context),False
            if name == "get_model":
                return _text({**s.model.summary(), "sketches": list(s.sketches), "temporary_bodies": list(getattr(s,"bodies",{})), "temporary_geometry": list(getattr(s,"geometries",{})), "assemblies": list(getattr(s,"assemblies",{})), "recipes": list(getattr(s,"recipes",{})), "meshes": list(getattr(s,"meshes",{})), "triangle_meshes": list(getattr(s,"triangle_meshes",{})), "toolpaths": list(getattr(s,"toolpaths",{})), "simulations": list(getattr(s,"simulations",{})), "encoder_current": getattr(s,"encoder_model",None) is s.model}), False
            if name == "render_views":
                png = render(s.model)
                return [
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/png",
                        "data": base64.standard_b64encode(png).decode()}},
                    {"type": "text", "text": "4면도. 라벨 색: T 초록, H 빨강, B 파랑, P 보라, R 주황, F 회색(iso만)."},
                ], False
            if name == "export_assembly_views":
                from .presentation_ops import write_assembly_views
                return _text(write_assembly_views(s,**args,path=self._artifact_path("_assembly.png"))),False
            if name == "export_drawing":
                from .drawing_ops import write_drawing
                return _text(write_drawing(s,**args,path=self._artifact_path("_drawing.svg"))),False
            if name == "export_step":
                self.out_path.parent.mkdir(parents=True, exist_ok=True)
                return _text(s.export(self.out_path)), False
            if name == "export_geometry":
                from .export_ops import export_geometry
                handle=args['geometry'];shape=s._geometry(handle)
                if not (handle=='current' or (handle[0] in ('D','G') and handle[1:].isdigit())):
                    raise CadError('Invalid geometry handle')
                path=self._artifact_path('_'+handle+'.'+args['format'])
                return _text(export_geometry(shape,path,args['format'],args['linear_deflection'],args['angular_deflection'])),False
            if name in _SESSION_TOOLS:
                return _text(getattr(s, name)(**args)), False
            return _text({"error": f"알 수 없는 도구 {name}"}), True
        except (ToolError, CadError) as e:
            return _text({"ok": False, "error": str(e)}), True
        except (KeyError, TypeError, ValueError) as e:
            return _text({"ok": False, "error": f"입력 오류: {e!r}"}), True
        except Exception as e:
            return _text({"ok": False, "error": f"도구 실행 실패 ({type(e).__name__}): {e}"}), True


def _text(obj) -> list[dict]:
    return [{"type": "text", "text": json.dumps(obj, ensure_ascii=False)}]
