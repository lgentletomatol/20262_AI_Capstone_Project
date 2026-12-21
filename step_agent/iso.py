"""ISO 미터 나사 규격 (ISO 261 선택 계열, ISO 68-1 기본 프로파일)."""
from __future__ import annotations

# 호칭경: (보통 피치, 가는 피치들)
PITCHES: dict[float, tuple[float, tuple[float, ...]]] = {
    1.6: (0.35, (0.2,)), 2: (0.4, (0.25,)), 2.5: (0.45, (0.35,)), 3: (0.5, (0.35,)),
    3.5: (0.6, (0.35,)), 4: (0.7, (0.5,)), 5: (0.8, (0.5,)), 6: (1.0, (0.75,)),
    8: (1.25, (1.0, 0.75)), 10: (1.5, (1.25, 1.0, 0.75)), 12: (1.75, (1.5, 1.25, 1.0)),
    14: (2.0, (1.5, 1.25)), 16: (2.0, (1.5, 1.0)), 18: (2.5, (2.0, 1.5)),
    20: (2.5, (2.0, 1.5)), 22: (2.5, (2.0, 1.5)), 24: (3.0, (2.0, 1.5)),
    27: (3.0, (2.0,)), 30: (3.5, (2.0,)), 36: (4.0, (3.0,)),
}


# ISO 4032 육각 너트(스타일 1): 호칭경 -> (맞변 s, 두께 m 최대). 형상 연산은 쓰지 않고 프롬프트 표에만 쓴다
NUT_ISO4032: dict[float, tuple[float, float]] = {
    1.6: (3.2, 1.3), 2: (4, 1.6), 2.5: (5, 2), 3: (5.5, 2.4), 3.5: (6, 2.8), 4: (7, 3.2), 5: (8, 4.7),
    6: (10, 5.2), 8: (13, 6.8), 10: (16, 8.4), 12: (18, 10.8), 14: (21, 12.8), 16: (24, 14.8),
    18: (27, 15.8), 20: (30, 18), 22: (34, 19.4), 24: (36, 21.5), 27: (41, 23.8), 30: (46, 25.6), 36: (55, 31),
}


def coarse_pitch(d: float) -> float:
    if d not in PITCHES:
        raise KeyError(f"M{d:g}는 ISO 표준 호칭경이 아닙니다 ({', '.join(f'M{k:g}' for k in PITCHES)})")
    return PITCHES[d][0]


def pitch_type(d: float, p: float) -> str:
    if d not in PITCHES:
        return "special"
    coarse, fine = PITCHES[d]
    if abs(p - coarse) < 1e-3:
        return "coarse"
    return "fine" if any(abs(p - f) < 1e-3 for f in fine) else "special"


def designation(d: float, p: float) -> str:
    """M8 (보통), M8x1 (가는/특수)."""
    return f"M{d:g}" if pitch_type(d, p) == "coarse" else f"M{d:g}x{p:g}"


def minor_internal(d: float, p: float) -> float:
    """암나사 골지름 D1 = D - 1.0825P (기본 프로파일)."""
    return d - 1.082532 * p


def minor_external(d: float, p: float) -> float:
    """수나사 골지름 d3 = d - 1.22687P."""
    return d - 1.226869 * p


def nearest_nominal(estimate: float) -> float:
    return min(PITCHES, key=lambda k: abs(k - estimate))
