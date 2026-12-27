"""Korean rule requests -> varied English. Wording is chosen by a hash of the record id, so output is reproducible."""
import re,random,hashlib
from collections import Counter
NUM=r'-?\d+(?:\.\d+)?(?:e-?\d+)?'
VEC=rf'\[{NUM}(?:, {NUM})*\]'
SYM={'n':NUM,'v':VEC,'p':rf'\[{VEC}(?:, {VEC})*\]','f':r'[A-Z]\d+(?:, [A-Z]\d+)*','a':'[XYZ]','e':r'[-\w./]+','m':r'M\d+(?:\.\d+)?'}
RNG=random.Random(0);ALL={}
INNER=re.compile(r'\{([^{}]*)\}')
CACHE={}
def spin(t):
    # uniform over complete sentences, so no single wording dominates
    if t not in CACHE:CACHE[t]=sorted(expand(t))
    return RNG.choice(CACHE[t])
def expand(t):
    m=INNER.search(t)
    if not m:return {t}
    return set().union(*(expand(t[:m.start()]+o+t[m.end():]) for o in m[1].split('|')))
def rule(ko,en):
    r=re.compile(''.join(f'({SYM[q[1]]})' if re.fullmatch(r'<\w>',q) else re.escape(q) for q in re.split(r'(<[nvpfaem]>)',ko)))
    ALL[ko]=en
    def f(s):
        m=r.fullmatch(s)
        return m and re.sub(r'\$(\d+)',lambda q:m[int(q[1])],spin(en))
    return f
def many(rows):
    fs=[rule(a,b) for a,b in rows]
    def f(s):
        for g in fs:
            x=g(s)
            if x:return x
    return f
FOLLOW=[
 ('<a>=<n> mm 평면에 대해 대칭 이동해줘.','{mirror|reflect} {it|the result|the remaining body} {across|about} the {plane $1=$2 mm|$1=$2 mm plane}.'),
 ('<v> mm를 중심으로 <n>배 균일 스케일 후 같은 점을 지나는 +<a>축 기준으로 <n>도 회전해줘.','{scale {it|the result} uniformly by {a factor of $2|$2x} about {the point |}$1 mm|apply a uniform scale of $2 to {it|the result} about {the point |}$1 mm} and {rotate it by $4 degrees about|turn it $4 degrees around} the +$3 axis through {the same|that} point.'),
 ('전역 원점과 X, Z축을 각각 <v> mm와 <v>, <v> 방향에 맞춰 배치해줘.','{{place|position|reposition} {it|the result} so that the global origin {maps|moves} to $1 mm and the global X and Z axes {align with|point along} {the directions |}$2 and $3, respectively|align {it|the result} so that the global origin lands at $1 mm, with the global X axis along $2 and the global Z axis along $3}.')]
follow=many(FOLLOW)
# after a chamfer/fillet, name the part explicitly instead of an ambiguous "it"
whole_follow=many([(k,v.replace('{it|the result|the remaining body}','the {whole part|entire part|result}').replace('{it|the result}','the {whole part|entire part|result}')) for k,v in FOLLOW])
edge=many([
 ('<f> 면의 모든 모서리에 등거리 <n> mm 모따기를 적용해줘.','{{Apply|Add} {an equal-distance $2 mm chamfer|a $2 mm equal-distance chamfer} to {all|all the|every one of the} edges of face $1|Chamfer {all|all the} edges of face $1 {by $2 mm (equal distance)|with an equal distance of $2 mm}|Bevel {all|all the} edges of face $1 with {an equal-distance $2 mm chamfer|a $2 mm equal-distance chamfer}}.'),
 ('<f> 면의 모든 모서리에 반지름 <n> mm 필렛을 적용해줘.','{{Apply|Add} {a $2 mm radius fillet|a fillet with a radius of $2 mm|a constant-radius $2 mm fillet} to {all|all the} edges of face $1|{Fillet|Round} {all|all the} edges of face $1 with a {$2 mm radius|radius of $2 mm}|Round off {all|all the} edges {of|around} face $1 using a $2 mm {fillet|radius}}.')])
KEEP='{ and keep|, keeping| and retain|, retaining} only '
cut=many([
 ('<a>=<n> mm에서 잘라 좌표가 작은 쪽만','{Cut|Trim|Slice} the {part|body|model} at $1=$2 mm'+KEEP+'the {side|portion} with {smaller|lower} $1 coordinates'),
 ('<a>=<n> mm에서 잘라 좌표가 큰 쪽만','{Cut|Trim|Slice} the {part|body|model} at $1=$2 mm'+KEEP+'the {side|portion} with {larger|higher} $1 coordinates')]+
 [(f'점 <v> mm를 지나고 법선이 <v>인 평면으로 {k} 법선 {d} 부분만',e+' the plane {through|passing through} {the point |}$1 mm with {normal $2|a normal of $2}'+KEEP+s)
  for k,e in [('양쪽을 분리해','{Split the {part|body|model} into two {sides|pieces}|Separate the {part|body|model} into two {sides|pieces}|Divide the {part|body|model} into two {sides|pieces}} {with|along}'),('잘라','{Cut|Trim|Slice} the {part|body|model} {with|along}')]
  for d,s in [('반대방향','the {portion|side} {on the negative side of the normal|opposite to the normal direction}'),('정방향','the {portion|side} {on the positive side of the normal|in the normal direction}')]])
JOIN='{, and then |, then |. Then |. After that, |. Next, }'
JOIN2='{ Then | After that, | Next, | Afterwards, }'
shape=many([
 ('중심 (<n>, <n>)에 X 폭 <n>, Y 폭 <n> 직사각형','{a rectangle|a rectangular region} centered at ($1, $2) {with X width $3 and Y width $4|with a width of $3 in X and $4 in Y|measuring $3 in X by $4 in Y}'),
 ('중심 (<n>, <n>)에 지름 <n> 원형','{a circle|a circular region} centered at ($1, $2) with {diameter $3|a diameter of $3}|a circle of diameter $3 centered at ($1, $2)'.join('{}'))])
RECT='centered at ($1, $2), {$3 mm in X by $4 mm in Y|measuring $3 mm in X and $4 mm in Y|with an X size of $3 mm and a Y size of $4 mm}'
CIRC='centered at ($1, $2), {$3 mm in diameter|with a diameter of $3 mm}'
feature=many([(f'중심 (<n>, <n>)에 {k} {op}',e) for k,op,e in [
 ('X 방향 <n>mm, Y 방향 <n>mm 직사각형','관통 절삭','{cut|machine|make} a rectangular {through-opening|through-cut|through-slot} '+RECT),
 ('X 방향 <n>mm, Y 방향 <n>mm 직사각형','깊이 <n>mm 포켓 절삭','{cut|machine|mill} a rectangular {pocket|recess} '+RECT+', {$5 mm deep|to a depth of $5 mm}'),
 ('X 방향 <n>mm, Y 방향 <n>mm 직사각형','높이 <n>mm 돌출부 추가','{add|create|extrude} a rectangular {boss|protrusion|raised pad} '+RECT+', {$5 mm high|with a height of $5 mm}'),
 ('지름 <n>mm 원형','관통 절삭','{cut|drill|machine} a circular {through-hole|hole all the way through} '+CIRC),
 ('지름 <n>mm 원형','깊이 <n>mm 포켓 절삭','{cut|machine|mill} a circular {pocket|recess} '+CIRC+', {$4 mm deep|to a depth of $4 mm}'),
 ('지름 <n>mm 원형','높이 <n>mm 돌출부 추가','{add|create|extrude} a {circular|cylindrical} {boss|protrusion} '+CIRC+', {$4 mm high|with a height of $4 mm}')]])
HEADS={'기존 윗면 기준으로 다음 가공을 해줘. 좌표는 전역 XY(mm)이고 중앙 구멍은 유지해. ':'{Perform|Carry out} the following {machining|operations} relative to the {existing|current} top face. Coordinates are {global XY in mm|in global XY (mm)}, and the central hole must {be kept|remain}. ',
 '아래 형상을 원래 상면에 가공해줘. 중앙 홀은 보존하고 전역 XY 좌표와 mm 단위를 사용해. ':'{Machine|Create|Make} the following features on the original top face. {Preserve|Keep} the {central|center} hole and use global XY coordinates in mm. '}
hole=many([('전역 좌표 <a>=<n>, <a>=<n>에서 <a>축에 평행하게 지름 <n>mm의 관통 구멍을 뚫어줘.','{{Drill|Cut|Make|Create} a {$6 mm diameter through-hole|through-hole with a diameter of $6 mm} parallel to the $5 axis at {global coordinates|the global position} $1=$2, $3=$4|At global coordinates $1=$2, $3=$4, {drill|cut} a {$6 mm diameter through-hole|through-hole with a diameter of $6 mm} parallel to the $5 axis}.')])
after=many([('이후 완성된 부품 전체를 원점을 지나는 +<a>축 기준 오른손 방향으로 <n>도 회전해줘.','{rotate|turn} the {entire|whole} {finished|resulting} part {by |}$2 degrees {about|around} the +$1 axis through the origin{, following the right-hand rule| (right-hand rule)}.'),
 ('이후 전체를 <a>축으로 <n>mm 평행이동해줘.','{translate|move|shift} the {entire|whole} part {by $2 mm along the $1 axis|along the $1 axis by $2 mm}.')])
KEEPOTHER='{Keep|Leave} the other edges unchanged.'
whole=many([
 ('다음 XYZ 점군을 Z축 방향 원통으로 피팅하고, 그 원통을 이용해 상자에 관통 구멍을 뚫어줘. 최대 피팅 잔차는 <n>mm 이하여야 해. 점군: <p>','Fit {the following XYZ point cloud to a cylinder|a cylinder to the following XYZ point cloud} along the Z axis, and use {that|the fitted} cylinder to cut a {through-hole in|hole all the way through} the box. The maximum fitting residual must {not exceed|be at most} $1 mm. {Point cloud|Points}: $2'),
 ('상자 대신 기존 윗면 위치 Z=<n>mm에 X=<n>~<n>, Y=<n>~<n>mm 직사각형 경계를 만들고, 평면 패치를 채운 뒤 +Z 방향으로 <n>mm 두께를 부여한 평판으로 바꿔줘.','Replace the box with a flat plate: {create|draw} a rectangular boundary {spanning|from} X=$2 to $3 and Y=$4 to $5 mm at the existing top face {position|level} Z=$1 mm, fill it with a planar patch, and {thicken it by $6 mm in the +Z direction|give it a thickness of $6 mm in +Z}.'),
 ('상자의 X=<n>, Y=<n>에 있는 수직 모서리 하나만 반경 <n>mm로 둥글게 필렛해줘. 다른 모서리는 유지해줘.','{Fillet|Round} only the {single |}vertical edge of the box at X=$1, Y=$2 with a {radius of $3 mm|$3 mm radius}. '+KEEPOTHER),
 ('상자의 바닥 Z=<n>을 중립면으로 유지하고 수직 옆면 네 개에 안쪽으로 <n>도 드래프트를 줘. Z가 커질수록 단면이 작아지게 해줘.','{Keep|Use} the bottom of the box at Z=$1 as the neutral plane and {apply an inward draft of $2 degrees to the four vertical side faces|draft the four vertical side faces inward by $2 degrees}. The cross-section {must|should} {shrink|get smaller} as Z increases.'),
 ('원통의 아래 원 지름 <n>mm와 Z=<n> 위치는 유지하고, 위쪽 원 지름을 <n>mm로 줄여 두 원 사이를 직선 로프트로 이어줘. 높이는 <n>mm를 유지해줘.','Keep the bottom circle of the cylinder at {diameter|a diameter of} $1 mm and {position |}Z=$2, reduce the top circle {diameter to $3 mm|to a diameter of $3 mm}, and {connect|join} the two circles with a {ruled (straight)|straight} loft. {Keep|Maintain} the height at $4 mm.'),
 ('가공 여유로 모든 외부 면을 <n>mm씩 바깥으로 오프셋해줘. 코너는 둥글게 하지 말고 평면 교차로 유지해줘.','{Offset all {external|outer} faces outward by $1 mm {each |}as a machining allowance|{As|For} a machining allowance, offset all {external|outer} faces outward by $1 mm}. Do not round the corners; keep them as {plane|planar} intersections.'),
 ('이 블록 대신 XY 직사각형 <n>×<n>mm의 B-spline 평면을 만들고 제어점을 모두 Z=<n>mm로 올려줘. +Z로 <n>mm 두께를 부여해 별도 판으로 교체해줘.','{Instead|In place} of this block, create a B-spline plane over an XY rectangle of $1×$2 mm and {raise|move} all of its control points {up |}to Z=$3 mm. {Thicken it by $4 mm|Give it a thickness of $4 mm} in +Z and replace the block with this separate plate.'),
 ('이 원기둥을 중심선 반지름 <n>mm, 단면 반지름 <n>mm인 <n>도 원호 막대로 교체해줘. XY평면에서 (<n>,<n>,<n>)부터 (<n>,<n>,<n>)까지 원형 단면을 스윕해줘.','Replace this cylinder with a $3-degree arc {bar|rod} {with|that has} a centerline radius of $1 mm and a {cross-section|section} radius of $2 mm. Sweep the circular {cross-section|profile} in the XY plane from ($4,$5,$6) to ($7,$8,$9).'),
 *[(f'이 {k}의 Z=<n>mm 단면 윤곽을 스케치로 참조해서 +Z로 <n>mm 돌출한 별도 평판을 만들어줘. 최종 모델은 그 평판으로 교체해줘.','{Use|Take} the cross-section outline of this '+e+' at Z=$1 mm as a sketch reference and create a separate {flat |}plate {extruded $2 mm in +Z|by extruding it $2 mm in +Z}. {Replace the final model with that plate|The final model must be replaced by that plate}.') for k,e in [('원본','original part'),('블록','block')]],
 ('이 원통을 외경 <n>mm, 내경 <n>mm, 높이 <n>mm 링으로 바꿔줘. 직사각형 단면을 Z축으로 <n>도 회전해서 생성해줘.','{Turn|Convert|Change} this cylinder into a ring with an outer diameter of $1 mm, an inner diameter of $2 mm, and a height of $3 mm. {Generate|Create|Build} it by revolving a rectangular {cross-section|profile} $4 degrees about the Z axis.'),
 ('이 두께<n>mm 판의 X=<n>~<n>, Y=<n>~<n>에 수직 벽을 Z=<n>~<n>mm로 추가해 L브래킷을 만들어줘. 바닥판 (<e>,<e>), (<e>,<e>)에 지름<n>mm 관통 구멍, 수직 벽에는 Y=<n>~<n>, Z=<n>~<n>mm 사각 배선 개구를 X방향으로 뚫어줘.','{Turn|Convert} this $1 mm thick plate into an L-bracket by adding a vertical wall at X=$2 to $3, Y=$4 to $5, {spanning|from} Z=$6 to $7 mm. {Drill|Cut} $12 mm diameter through-holes in the base plate at ($8,$9) and ($10,$11), and cut a rectangular {wiring|cable} opening through the vertical wall in the X direction at Y=$13 to $14, Z=$15 to $16 mm.'),
 ('판 윗면 (<e>,<e>)에 지름<n>mm·깊이<n>mm 자석 자리를 파고, (<e>,<e>)에 반지름<n>mm·높이<n>mm 보스를 추가해줘. 보스 중심 Y를 기준으로 양옆 Y=<n>~<n> 및 Y=<n>~<n> 구간에 X=<n>~<e>, 높이<n>mm의 직사각형 리브를 추가해줘. 자석 구멍 밑바닥과 기존 판 외곽을 유지해줘.','On the top face of the plate, {cut|machine} a magnet {recess|pocket} $3 mm in diameter and $4 mm deep at ($1,$2), and add a boss with a radius of $7 mm and a height of $8 mm at ($5,$6). On both sides, measured relative to the boss center Y, add rectangular ribs over Y=$9 to $10 and Y=$11 to $12, {spanning|from} X=$13 to $14, $15 mm high. {Keep|Preserve} the floor of the magnet hole and the existing plate outline.'),
 ('상단 중앙에 외경 <n>mm, 내경 <n>mm, 높이 <n>mm인 동심 원형 보스를 추가해줘. 스케치에서 동심 구속을 사용해줘.','{Add|Create} a concentric {circular|ring-shaped} boss with an outer diameter of $1 mm, an inner diameter of $2 mm, and a height of $3 mm at the center of the top{ face|}. Use a concentric constraint in the sketch.'),
 ('상단에 X=<n>~<n>, Y=<n>~<n>mm 직사각형 리브를 높이 <n>mm로 추가해줘. 평행·수직 치수 구속으로 단면을 만들어줘.','{Add|Create} a rectangular rib on the top {spanning|from} X=$1 to $2 and Y=$3 to $4 mm, {with a height of $5 mm|$5 mm high}. {Build|Define} the cross-section with parallel, perpendicular, and dimensional constraints.'),
 ('상자의 상단 평면만 Z축으로 <n>mm 이동해 높이를 늘려줘. 나머지 외곽 크기는 유지해줘.','{Increase the height by moving only the top plane of the box $1 mm along the Z axis|Move only the top plane of the box $1 mm along the Z axis to {increase its height|make it taller}}. {Keep|Leave} the {remaining|other} outer dimensions unchanged.'),
 ('이 상자의 윗면을 추출해서 위쪽으로 <n>mm 두께를 부여한 별도 평판을 만들어줘. 결과 모델은 이 평판으로 교체해줘.','Extract the top face of this box and {create|make} a separate {flat |}plate by {thickening it upward by $1 mm|giving it a thickness of $1 mm upward}. {Replace the resulting model with this plate|The resulting model must be replaced by this plate}.'),
 ('지름 <n>mm 관통 구멍을 (<n>,<n>), (<n>,<n>), (<n>,<n>), (<n>,<n>)mm에 대칭 배치해줘.','{Place|Drill|Create|Add} {$1 mm diameter through-holes|through-holes with a diameter of $1 mm} {symmetrically|in a symmetric layout} at ($2,$3), ($4,$5), ($6,$7), and ($8,$9) mm.'),
 ('원판 윗면에 중심축과 동심인 밀봉 홈을 만들어줘. 홈 안쪽 반지름은 <n>mm, 바깥 반지름은 <n>mm, 깊이는<n>mm야. 자유 두께<n>mm 가스켓이<n>mm로 눌릴 때 압축률도 식으로 계산해줘. 실제 밀봉 성능 인증이라고 말하지 마.','{Create|Cut} a sealing groove on the top face of the disk, concentric with the central axis. The groove has an inner radius of $1 mm, an outer radius of $2 mm, and a depth of $3 mm. Also {calculate|compute}, with an expression, the compression ratio when a gasket with a free thickness of $4 mm is compressed to $5 mm. Do not {claim|state} that this certifies actual sealing performance.'),
 ('외경과 높이는 유지하고 내부 나사를 <m>, 피치 <n>mm 오른나사로 변경해줘.','{Keep|Maintain} the outer diameter and height, and {change|convert} the internal thread to {a right-hand $1 thread with a pitch of $2 mm|a right-hand $1 thread with a $2 mm pitch}.'),
 ('외형을 유지하고 내부 나사를 <m> 보통 피치 오른나사로 변경해줘.','{Keep|Maintain} the outer shape and {change|convert} the internal thread to {a right-hand $1 coarse-pitch thread|a right-hand $1 thread with coarse pitch}.')])
units=many([
 ('X=<n> 이상을 덮는 박스 도구로 분할하고 왼쪽(X가 작은 쪽)만 남겨줘. 남긴 부분의 Z=<n> 단면도 확인해줘.','{Split|Divide} the part with a box tool covering X=$1 and above, and {keep|retain} only the left side (smaller X). Also {check|inspect} the cross-section of the remaining portion at Z=$2.'),
 ('XY 평면에서 바닥 중심에 반경 <n>인 원에 내접하며 첫 꼭짓점이 +X에 있는 정<n>각형을 그려 +Z로 <n>만큼 돌출 절삭해줘. +Z 이형 방향으로 최소 구배각 <n>도 기준 <n>×<n> 격자에서 면별 구배도 분석해줘.','On the XY plane, {draw|sketch} a regular $2-sided polygon centered at the bottom center, inscribed in a circle of radius $1 with its first vertex on +X, and {extrude-cut it by $3 in +Z|cut-extrude it $3 in +Z}. Also analyze the draft of each face on a $5×$6 grid against a minimum draft angle of $4 degrees, {using|with} +Z as the pull direction.'),
 ('XY 평면에서 점 <p>를 순서대로 보간한 닫힌 스플라인을 그려 +Z로 <n>만큼 돌출 절삭해줘.','On the XY plane, {draw|sketch} a closed spline {interpolating|passing through} the points $1 in order, and {extrude-cut it by $2 in +Z|cut-extrude it $2 in +Z}.'),
 ('먼저 <f>과 <f> 사이의 두께를 측정하고 윗면을 안쪽으로 <n> 오프셋해줘.','First{,|} measure the thickness between {faces |}$1 and $2, {and then|then} offset the top face inward by $3.'),
 ('바닥 중심의 반경 <n> 원을 +Z로 <n> 스윕해서 관통 절삭한 뒤 <n>×<n> 격자로 벽 두께를 샘플링해줘.','Sweep a circle of radius $1 at the bottom center by $2 in {+Z|the +Z direction} to {make a through-cut|cut all the way through}, and then sample the wall thickness on a $3×$4 grid.'),
 ('바닥 중앙의 수직축을 둘러싸는 내경 <n>, 외경 <n>, 깊이 <n>인 환형 홈을 직사각형 단면 회전 절삭으로 만들어줘.','{Create|Cut} an annular groove around the vertical axis at the bottom center, with an inner diameter of $1, an outer diameter of $2, and a depth of $3, by {revolve-cutting a rectangular {cross-section|profile}|a revolved cut of a rectangular {cross-section|profile}}.'),
 ('상단을 바깥으로 <n> 오프셋한 뒤 여섯 면을 세 면씩 두 그룹으로 추출해 공차 <n>로 봉합하고 닫힌 솔리드인지 검사해줘.','Offset the top outward by $1, then extract the six faces as two groups of three, {sew|stitch} them {together |}with a tolerance of $2, and {check|verify} that the result is a closed solid.'),
 ('상단의 네 모서리를 포함한 균일 <n>×<n> 좌표 격자를 보간해 곡면을 만들고, 테두리에서 <n> 안쪽 직사각형만 남긴 뒤 +Z로 <n> 두껍게 해서 본체에 붙여줘.','Create a surface by interpolating a uniform $1×$2 coordinate grid that includes the four top corners, {keep|retain} only the rectangle inset by $3 from the {border|boundary}, thicken it by $4 in +Z, and {join|fuse} it to the main body.'),
 ('원통형 관통 구멍의 내벽을 제거하고 주변 면을 복원해 구멍을 메워줘. 밀도 <n> g/cm³ 기준으로 수정 후 질량도 구해줘.','Remove the inner wall of the cylindrical through-hole and restore the {surrounding|adjacent} faces to {fill|close} the hole. Also {compute|calculate} the mass after the edit, using a density of $1 g/cm³.'),
 ('윗면을 Z=<n> 평면으로 교체하고 새 윗면의 테두리에서 <n> 안쪽으로 들어간 사각형을 따라 면만 분할해줘.','Replace the top face with the plane Z=$1, and {split|divide} only the face along a rectangle inset {by |}$2 from the {border|boundary} of the new top face.'),
 ('윗면을 열고 안쪽 두께 <n>인 용기를 만들어줘. Z=<n>까지 채운 용량과 <v>에서 시작하는 <n>×<n>×<n> 삽입물을 넣은 순용량을 모두 측정해줘. 삽입물은 계산용이야.','Open the top face and {make|create} a container with an inward wall thickness of $1. Measure both the capacity when filled to Z=$2 and the net capacity with a $4×$5×$6 insert starting at $3. The insert is {for calculation only|used only for the calculation}.'),
 *[(f'정사각 기둥의 Z축 중심 반경 <n> 나선 위에 Z=<n>, +X에서 시작해 +Z 방향으로 피치 <n>, 두 바퀴 {k}나선을 따라 양 끝 포함 등간격으로 전역축에 평행한 한 변 <n>인 정육면체 중심을 <n>개 배치해줘. 간섭 부피를 확인하고 정육면체들을 빼서 홈을 만들어줘.','On the square column, place the centers of $5 cubes with side length $4, aligned with the global axes, at equal intervals including both ends along a two-turn '+e+'-hand helix of radius $1 centered on the Z axis. The helix starts at Z=$2 on the +X side and {advances|rises} in +Z with a pitch of $3. {Check|Measure} the interference volume, and {subtract the cubes to form grooves|cut the cubes away to form grooves}.') for k,e in [('오른','right'),('왼','left')]]])
MM='{Units are mm|All dimensions are in mm|Use mm for all dimensions|Dimensions are given in mm}. '
SLOT={ # every option keeps the "remove and heal" meaning of delete_faces
'H':'{{Remove|Delete|Eliminate} {n} and {close the opening|fill it in|fill the opening with material}|{Fill|Fill in|Close|Plug} {n}{ completely|} {so that the surrounding faces become continuous|and extend the surrounding faces across it}}.',
'R':'{{Remove|Delete|Eliminate} {n} and {restore the sharp edge|extend the adjacent faces until they meet|extend the neighboring faces to a sharp edge}|Replace {n} with a sharp edge by extending the adjacent faces}.',
'B':'{{Remove|Delete|Eliminate} {n} and extend the {surrounding|adjacent} faces to close the gap|{Remove|Delete|Eliminate} {n} from the {part|body}, extending the {surrounding|adjacent|neighboring} faces to cover the area it leaves}.',
'P':'{{Fill|Fill in|Close} {n}{ completely|} {so that the surrounding faces become continuous|by extending the surrounding faces}|{Remove|Delete|Eliminate} {n} and extend the {surrounding|adjacent} faces to fill the recess}.',
'*':'{{Remove|Delete|Eliminate} {n} and extend the {surrounding|adjacent|neighboring} faces to {fill|close} the gap|{Remove|Delete|Eliminate} {n}, then heal the gap by extending the {surrounding|adjacent|neighboring} faces}.'}
SLOT={k:v.replace('{n}','@') for k,v in SLOT.items()}
NAME={'H':('hole','holes'),'B':('boss','bosses'),'P':('pocket','pockets'),'R':('fillet','fillets'),'F':('face','faces')}
def join(xs):return xs[0] if len(xs)==1 else ' and '.join(xs) if len(xs)==2 else ', '.join(xs[:-1])+', and '+xs[-1]
def name(ids):
    out=[]
    for i in ids:
        if out and out[-1][0]==i[0]:out[-1][1].append(i)
        else:out.append((i[0],[i]))
    return join([NAME[k][len(v)>1]+' '+(join(v) if len(out)==1 else ' and '.join(v) if len(v)<3 else ', '.join(v)) for k,v in out])
PP='{{Move|Offset|Press-pull} face $1 {IO} by $2 mm|{Press-pull|Move} face $1 $2 mm {IO}|{MAT} $2 mm of material {ONOFF} face $1 with a press-pull|Apply a press-pull of $S mm to face $1|Press-pull face $1 by $S mm}.'
PH='{{Press-pull|Offset} the wall of hole $1 by $S mm to enlarge the hole|Enlarge hole $1 by {applying a press-pull of $S mm to its wall|offsetting its wall by $S mm}|Apply a press-pull of $S mm to hole $1{, enlarging it|}|Widen hole $1 {with|using} a $S mm press-pull on its wall}.'
def body_edit(s,kinds):
    m=re.fullmatch(rf'({SYM["f"]}) 면[에을] ({NUM}) mm 프레스풀을 적용해줘\.',s)
    if m:
        assert ',' not in m[1] and float(m[2])!=0
        neg=m[2][0]=='-'
        if m[1][0]=='H':assert neg;t=PH
        else:
            assert m[1][0]=='F'
            t=PP.replace('{IO}','inward' if neg else 'outward').replace('{MAT}','Remove' if neg else 'Add').replace('{ONOFF}','from' if neg else 'to')
        r=spin(t);signed='$S' in r
        r=r.replace('$1',m[1]).replace('$2',m[2].lstrip('-')).replace('$S',m[2])
        if not signed:assert neg==bool(re.search(r'\binward\b|^Remove',r)) and neg!=bool(re.search(r'\boutward\b|^Add',r)),r
        return r,s if signed else s.replace(' '+m[2]+' mm',' '+m[2].lstrip('-')+' mm')
    m=re.fullmatch(rf'({SYM["f"]}) 면을 삭제하고 주변 면을 연장해 빈 부분을 메워줘\.',s)
    if m:
        ids=m[1].split(', ')
        for i in ids:assert kinds[i]==NAME[i[0]][0],(i,kinds.get(i))
        return spin(SLOT[ids[0][0] if len(ids)==1 and ids[0][0]!='F' else '*']).replace('@',name(ids)),s
    m=re.fullmatch(rf'({SYM["f"]}) 면의 ({SYM["p"]}) 위치에 지름 ({NUM})mm 관통 구멍을 가공해줘\.',s)
    if m:
        assert m[2].count('[')==2
        return spin('{Drill|Cut|Machine|Create} a {$3 mm diameter through-hole|through-hole with a diameter of $3 mm} {in|through} face $1 at {position |the point |}$2.').replace('$1',m[1]).replace('$2',m[2][1:-1]).replace('$3',m[3]),s
    return None,s
def compose(s):
    for ko,en in HEADS.items():
        if s.startswith(ko):
            parts=[feature(x) for x in s[len(ko):].split(' / ')]
            assert None not in parts,s
            return spin(en)+' / '.join(p[0].upper()+p[1:] for p in parts)
    if s.startswith('단위는 mm야. '):
        r=units(s[len('단위는 mm야. '):]);return r and spin(MM)+r
    m=re.fullmatch(r'전역 XY 좌표 기준으로 (.+) 영역을 Z 방향으로 관통 절삭해줘\. 단위는 mm야\.',s)
    if m:
        parts=[shape(x) for x in re.split(r', (?=중심 )',m[1])];assert None not in parts,s
        reg='region' if len(parts)==1 else 'regions'
        a=' and '.join(parts)
        return spin('{In global XY coordinates, |Using global XY coordinates, }cut {all the way |}through the part {along the Z direction|in the Z direction} over the following '+reg+': ')+a+'. '+spin(MM).strip()
    if ' 이후 ' in s:
        a,b=s.split(' 이후 ',1);a,b=hole(a),after('이후 '+b);assert a and b,s;return a+spin(JOIN2)+b
    if ' 쪽만 남기고 ' in s or ' 부분만 남기고 ' in s:
        a,b=s.split(' 남기고 ',1);a,b=cut(a),follow(b);assert a and b,s;return a+spin(JOIN)+b
    for j in (' 이어서 ',' 그 다음 '):
        if j in s:
            a,b=s.split(j,1);a,b=edge(a),whole_follow(b);assert a and b,s;return a+spin(JOIN2)+b
    return edge(s) or whole(s)
def facts(s):return Counter(re.findall(rf'(?<![A-Za-z])[A-Z]\d+(?:\.\d+)?|{NUM}',s))
AX=lambda s:Counter(re.findall(r'(?<![A-Za-z\d])[+-]?[XYZ](?==)',s))
def phrase(s,uid,kinds):
    RNG.seed(int(hashlib.sha256(('phrase-v2|'+uid).encode()).hexdigest(),16))
    r,ref=body_edit(s,kinds)
    r=r or compose(s)
    if not r:raise ValueError('no rule: '+s)
    assert not re.search(r'[가-힣ㄱ-ㅎㅏ-ㅣ${}|@]|  |\.\.',r),r
    assert facts(ref)==facts(r),(s,r,facts(ref)-facts(r),facts(r)-facts(ref))
    assert AX(ref)==AX(r),(s,r)
    return r
