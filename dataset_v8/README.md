# CAD 일괄 계획 학습 데이터 v8

Qwen에 수정 요청, 초기 형상 정보, 인코더 관측값, 수정 전 4면 이미지 한 장을 주고 하나의 `submit_plan` 호출을 학습시키는 데이터입니다. Thinking OFF 템플릿을 사용합니다. 기존 `resume_27b`의 1,900스텝 저장본과 학습 순서는 그대로 유지합니다. v8에는 학습 가중치가 없습니다.

## 다운로드와 검증

Git LFS가 설치된 환경에서 저장소 루트에서 실행합니다. Python 3.10 이상 표준 라이브러리로 복원할 수 있습니다.

```bash
git lfs pull --include="dataset_v8/payload/*"
cd dataset_v8
python3 restore.py
```

`work/` 안에 단계별 목록과 `records/<id>/record.json`, `before_4views.png`를 만듭니다. 목록의 경로는 `work/` 기준입니다. 기존 폴더를 덮어쓰지 않습니다. 파일을 풀지 않고 압축본을 검사하려면 `python3 restore.py --check-only`를 실행합니다.

| 구간 | 계획 수 | 단일 | 복합 | 직접 사용한 함수 |
|---|---:|---:|---:|---:|
| Stage 1 | 12,000 | 8,980 | 3,020 | 68 |
| Stage 2 | 8,000 | 3,020 | 4,980 | 54 |
| 합계 | 20,000 | 12,000 | 8,000 | 87 |
| Stage 3 반복 | 10,000 | 6,000 | 4,000 | 87 |

단일·복합은 상위 함수를 전개하기 전 `plan.steps` 길이로 셉니다. `apply_body`를 빼면 두 단계 이상인 계획은 6,414건입니다. Stage 3은 `extension.ids` 순서로 앞 두 단계에서 6,000건과 4,000건을 재사용합니다. 각 행의 `catalog`에 해당하는 단계의 시스템 프롬프트와 도구 정의를 사용합니다.

## 출처와 범위

- BrepEDIT240K 공식 Train 기반 14,000건 중 10,180건은 기존 형상 쌍이며 3,820건은 Train 입력에 새 편집을 적용했습니다.
- Fusion 360 Gallery 공식 Train 형상에 합성 편집을 적용한 4,000건과 자체 합성 2,000건을 포함합니다.
- 원본 및 정답 STEP과 서버 경로를 제외했습니다. 학습 입력에는 `prompt`, `model_before`, `encoder_before`와 PNG를 사용합니다. `plan`은 정답이며 `primitive_plan`과 채점 정보는 분석용입니다.
- [도구별 집계](tool_balance.csv), [이전 버전 비교](ratio.csv), [원본 데이터 검증 통계](stats.json), [신규 288건 재실행 결과](replay_check.json)를 제공합니다. 공식 분할과 제외 목록을 이용한 중복 검사는 원본 생성 환경에서 수행했습니다.
- `pack.py`는 원본 실험 환경에서 검증된 v8_full 디렉터리를 내보내는 스크립트입니다. 다운로드 후 복원에는 필요하지 않습니다.
