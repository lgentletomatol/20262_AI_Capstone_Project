# CAD 일괄 계획 학습 데이터 v8 영어판

[dataset_v8](../dataset_v8/)과 같은 20,000건의 수정 요청문과 도구 설명을 영어로 바꾼 데이터입니다. 정답 계획, 초기 형상 정보, 인코더 관측값, 4면 이미지, 순서는 v8과 같습니다. 학습 가중치는 포함하지 않습니다.

## 다운로드와 복원

이미지는 v8과 같아 중복 저장하지 않았습니다. 이 폴더에는 영어 텍스트(약 19MB)만 있고, 복원할 때 `dataset_v8/payload`의 이미지(약 2.3GB)를 합칩니다. Git LFS와 Python 3.10 이상이 필요하며, 저장소 루트에서 실행합니다.

```bash
git lfs pull --include="dataset_v8/payload/*,dataset_v8_en/payload/*" --exclude=""
cd dataset_v8_en
python3 restore.py
```

`work/`에 아래 파일이 생깁니다. 목록의 경로는 `work/` 기준입니다. 파일을 풀지 않고 검사만 하려면 `python3 restore.py --check-only`를 실행합니다.

| 파일 | 내용 |
|---|---|
| `stage1.manifest.jsonl` | 기본 함수 68개를 쓰는 12,000건 |
| `stage2.manifest.jsonl` | 상위 함수 19개를 더한 8,000건 |
| `extension.manifest.jsonl` | 두 단계에서 고른 반복 학습용 10,000건 |
| `validation30.manifest.jsonl` | 학습 데이터와 겹치지 않는 고정 검증 30건 |
| `records/<id>/`, `validation/<id>/` | `record.json`과 `before_4views.png` |

목록의 `tokens`와 `response`는 Qwen3.8-27B, Thinking OFF 템플릿 기준 전체 토큰 수와 정답 토큰 수입니다. Stage 1에는 `stage1_system.txt`와 `stage1_tools.json`, Stage 2에는 `stage2_system.txt`와 `stage2_tools.json`을 사용합니다.

## 영어 문장

| 한국어 원문 | 영어 |
|---|---|
| H1 면을 삭제하고 주변 면을 연장해 빈 부분을 메워줘. | Eliminate hole H1 and fill the opening with material. |
| F1 면을 -0.54 mm 프레스풀을 적용해줘. | Offset face F1 inward by 0.54 mm. |

- 한국어 요청은 규칙으로 생성한 문장이어서, 번역 모델 없이 [변환 규칙](phrase.py)으로 바꿨습니다. 같은 `id`에는 항상 같은 문장이 나옵니다.
- 숫자와 ID를 뺀 문장 틀은 6,567종입니다. 구멍, 보스, 포켓, 필렛은 실제 형상 종류에 맞는 이름으로 부릅니다.
- 20,000건 모두 숫자의 크기가 원문과 같고 요청문 외의 원본 필드가 바뀌지 않았는지 확인했습니다. BrepEDIT 기반 데이터의 프레스풀, 면 삭제, 절단·분할 요청은 대상 ID와 방향도 정답 계획과 대조했습니다.
- 건수가 적은 합성 과제 2종은 핵심 문장이 4가지뿐입니다.
- 한국어 요청은 들어 있지 않습니다. 한국어 입력에 대한 성능은 따로 평가해야 합니다.

데이터 출처와 구성은 [v8 설명](../dataset_v8/README.md)을 참고하세요. `pack.py`는 원본 실험 환경에서 이 폴더를 내보낼 때 쓰는 스크립트이며 복원에는 필요하지 않습니다.
