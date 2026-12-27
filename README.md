# 자연어 기반 STEP 형상 편집

Fusion에서 선택한 바디나 웹에서 업로드한 STEP을 자연어로 수정하는 AI 캡스톤 프로젝트입니다. Qwen이 CAD 함수를 조합해 하나의 실행 계획을 만들고, OpenCascade가 계획의 각 연산을 수행합니다. 별도의 검증 호출이 수정 결과를 확인하고 필요하면 계획을 다시 생성합니다.

**[최종 파이프라인 노트북](Fusion_애드온_최종_파이프라인_14735.ipynb) · [14,735스텝 LoRA](models/adapter) · [Fusion 애드온](fusion/STEPAgent) · [50건 평가 결과](evaluation/results_50.csv)**

[개선 학습 데이터셋 v8](dataset_v8/)은 기본 함수 68개와 상위 함수 19개를 모두 사용하는 20,000건의 별도 학습 세트입니다. 요청문과 도구 설명을 영어로 바꾼 [v8 영어판](dataset_v8_en/)도 있습니다. [v9](dataset_v9/)는 작업 종류를 크게 늘린 영어 데이터 20,000건입니다.

## 다른 서버에서 학습 이어가기

[27B 학습 재개 패키지](resume_27b/)에 **1,900스텝 저장본, 학습 20,000건, 고정 검증 30건**과 실행 코드가 있습니다. 이 실험은 15,000스텝을 목표로 하며 아래 Fusion 추론 버전과 별개입니다. 추론만 필요한 경우 아래 명령으로 어댑터만 받으세요.

## 편집 과정

```mermaid
flowchart LR
 A[STEP와 수정 요청] --> B[형상 분석과 4면 렌더링]
 B --> C[Qwen 계획 생성]
 C --> D[submit_plan]
 D --> E[OpenCascade 실행]
 E --> F[형상 실측과 Qwen 검증]
 F -->|승인| G[결과 STEP]
 F -->|재계획 최대 2회| C
```

| 항목 | 공개 버전 |
|---|---|
| 베이스 모델 | Qwen3.8-27B-FP8, 별도 다운로드 |
| 어댑터 | LoRA 14,735스텝, rank 8, alpha 16 |
| 도구 | 기본 56개와 상위 함수 72개 |
| 계획 | Thinking 활성화, effort medium |
| 검증 | Thinking 비활성화, 최종 판단은 Qwen |

## 빠른 시작

[Git LFS](https://git-lfs.com/)를 설치한 환경에서 저장소를 복제합니다. 가중치 파일을 받으려면 Git LFS가 필요합니다.

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/lgentletomatol/20262_AI_Capstone_Project.git
cd 20262_AI_Capstone_Project
git lfs pull --include="models/adapter/*" --exclude=""
python3 scripts/check_release.py
```

노트북의 기본값은 `RUN_LIVE=False`입니다. 이 상태에서는 GPU 없이 저장된 실험 결과와 도구 목록을 확인할 수 있습니다. 실제 편집에는 아래 세 환경이 필요합니다. 모든 명령은 저장소 루트에서 실행합니다.

### 1. 형상 분석 및 CAD 환경

```bash
conda env create -f 인코더/environment.yml
export ENCODER_PYTHON="$(conda run -n step-encoder python -c 'import sys;print(sys.executable)')"
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m evaluation.grade examples/reference.step examples/reference.step
```

CAD 환경의 Python과 pythonocc 기반 인코더의 Python은 따로 실행됩니다. 새 터미널에서는 위의 환경 변수와 가상환경을 다시 설정하세요. [예제 부품](examples/generate.py)은 40 × 25 × 6 mm 판재와 가운데 지름 6 mm 관통 구멍으로 구성했습니다.

### 2. 모델 서버

별도 GPU 환경에서 Qwen3.8, LoRA와 MTP를 지원하는 vLLM을 준비합니다. 기존 서버에서 사용한 버전은 0.32.0+cu129입니다. [실행 스크립트](scripts/serve.sh)는 8008 포트에서 `cad-tools` 어댑터를 제공합니다. 로컬 모델을 사용한다면 `BASE_MODEL`에 다운로드한 모델 디렉터리를 지정하세요.

```bash
bash scripts/serve.sh
```

### 3. Fusion 또는 웹으로 편집

CAD 환경에서 다음 명령을 실행한 뒤 [웹 데모](http://127.0.0.1:8108/web/)를 엽니다.

```bash
python -m step_agent.service --host 127.0.0.1 --port 8108
```

1. [입력 STEP](examples/input.step)을 업로드합니다.
2. “가운데 관통 구멍을 메우고 나머지 치수는 유지해 줘”라고 요청합니다.
3. 결과를 내려받아 `python -m evaluation.grade examples/reference.step after.step`으로 비교합니다.

Fusion에서는 [STEPAgent](fusion/STEPAgent) 폴더를 Scripts and Add-Ins에 등록하고 실행합니다. 기본 주소는 `http://127.0.0.1:8108`입니다. 웹 데모는 같은 컴퓨터의 로컬 테스트용입니다. 외부 접속에는 별도 보안 연결과 인증이 필요합니다. Fusion에서 `--require-token`을 사용하면 서버가 생성한 `deploy/agent_service.env`의 토큰을 애드온 설정에 입력합니다. 키와 사용자 CAD 파일은 커밋하지 마세요.

## 평가와 재현 범위

기존 실험에서 50개 과제 중 유효 STEP 50개, 독립 형상 검사 통과 43개(86%), 평균 실행 시간 59.029초를 기록했습니다. 검증 모델의 자기 판정과 별개로 [독립 채점 코드](evaluation/grade.py)가 정답 형상과 비교합니다. 실행 시간은 장비와 서버 조건에 따라 달라집니다. 실제 제작 전에는 출력 형상과 치수를 직접 확인하세요.

- [서비스 설정](step_agent/service.py), [일괄 계획](step_agent/batch_plan.py), [실행 및 검증](step_agent/batch_pipeline.py), [도구](step_agent/tools.py)
- [형상 분석](인코더/Encoder.py)은 STEP의 실측값과 형상 그룹을 사용합니다. 사용하지 않는 외부 임베딩 가중치는 포함하지 않았습니다.
- [학습 코드](training/)에는 합성 예제 생성, 형상 검증, 응답 단위 학습과 추가 학습 코드가 있습니다. 7,736스텝 이후 8개 라운드에서 6,999회 업데이트했습니다. 학습 원본, 캐시, 중간 체크포인트 및 외부 데이터셋은 포함하지 않아 전체 재학습에는 별도 데이터 준비가 필요합니다.
- [어댑터 설명](models/adapter/README.md)과 [외부 구성 요소 고지](인코더/licenses/)를 참고하세요. 별도 학습 실험의 저장본은 resume_27b 폴더에 있습니다.
