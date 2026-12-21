# Qwen3.8-27B CAD SFT 학습 이어가기

**1,900스텝 저장본 → 1,901스텝부터 재개 → 목표 15,000스텝.** 이 폴더에는 학습 중인 87개 도구 실험의 고정 시점 데이터와 코드가 있습니다. 저장소 상위의 14,735스텝 Fusion 추론 어댑터는 사용하지 않습니다. 원래 학습 서버에서 이후에 변경된 가중치는 자동으로 동기화되지 않습니다.

## 새 서버에서 실행

Linux, Python 3.12와 venv 또는 uv, Git LFS, NVIDIA 드라이버와 CUDA용 PyTorch를 실행할 수 있는 환경이 필요합니다. 원래 장비는 RTX A6000 48 GiB 한 장입니다. 로드할 때 27B 가중치를 CPU에서 BF16으로 풀어 NF4로 양자화하므로 시스템 RAM 96 GiB 이상을 권장합니다. 모델과 환경을 처음 설치한다면 여유 디스크를 70 GiB 이상 준비하세요.

아래 명령은 이 폴더만 체크아웃하고 필요한 Git LFS 파일을 받습니다. 장시간 실행하는 경우 tmux 등으로 터미널 세션을 유지하세요.

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --filter=blob:none --sparse https://github.com/lgentletomatol/20262_AI_Capstone_Project.git
cd 20262_AI_Capstone_Project
GIT_LFS_SKIP_SMUDGE=1 git sparse-checkout set resume_27b
cd resume_27b
bash resume.sh
```

이미 저장소가 있으면 변경 사항을 보존한 상태에서 최신 main을 받아 `resume_27b` 안에서 실행하세요. 스크립트는 처음에만 데이터를 풀고, 별도 Python 환경과 고정 버전 패키지를 준비합니다. [베이스 모델 정보](base.json)에 지정된 Hugging Face 리비전에서 약 29 GiB를 내려받고 SHA-256을 확인합니다. 이미 같은 모델이 있으면 모델 디렉터리를 지정하면 됩니다.

```bash
BASE_MODEL=/path/to/Qwen3.8-27B-FP8 bash resume.sh
```

- `bash resume.sh --data-only`는 모델 다운로드 없이 데이터, 저장본 및 옵티마이저 상태를 검사합니다.
- `bash resume.sh --check`는 베이스 모델과 다음 배치까지 검사합니다. 가중치를 업데이트하지 않습니다.
- `TRAIN_PYTHON=/path/to/python`은 호환 패키지가 설치된 Python을 사용하고 가상환경 설치를 건너뜁니다.
- `CUDA_VISIBLE_DEVICES=0`으로 사용할 GPU를 지정할 수 있습니다. `CAD_SPEED_DISABLE=1`은 CPU 오프로딩을 사용합니다. 작은 VRAM에서의 동작을 보장하지 않습니다.
- 다른 GPU에서는 연산 결과와 처리 속도가 달라질 수 있습니다. NVIDIA 드라이버, PyTorch CUDA와 Triton 호환성을 확인하세요.

## 파일과 학습 흐름

| 압축 파일 | 내용 |
|---|---|
| payload/stage1.tar.gz | 기본·보조 도구 68개를 쓰는 12,000건 |
| payload/stage2.tar.gz | 상위 함수 19개를 추가한 8,000건과 고정 검증 30건 |
| payload/state.tar.gz | 1,900스텝 어댑터, AdamW 및 CPU/CUDA 난수 상태, 검증 최고점 1,300스텝 저장본, 학습 순서, 기록과 설정 |

모두 **암호화하지 않은 공개 데이터**입니다. 각 예제는 수정 요청, 모델 초기 상태, 인코더 관측값, 정답 계획과 수정 전 4면 PNG로 구성됩니다. 학습에 사용하지 않는 원본 STEP과 정답 STEP, 서버 절대 경로는 제외했습니다. 실행 경로를 상대 경로로 변경한 뒤 데이터 목록의 해시를 새로 계산했습니다. 샘플 순서, 이미지, 정답, 학습 가중치와 옵티마이저는 유지했습니다.

1. 1,901~6,000스텝에서 Stage 1의 남은 학습을 진행합니다.
2. 6,001~10,000스텝에서 Stage 2 학습을 진행합니다.
3. 10,001~15,000스텝에서는 Stage 1의 6,000건과 Stage 2의 4,000건을 고정 순서로 재사용합니다. 각각 원래 도구 목록을 제공합니다.

학습률 1e-5, 마이크로배치 1, 누적 2, LoRA rank 8, alpha 16입니다. 입력 템플릿은 Thinking 활성화, effort medium이며 정답의 추론 본문은 비어 있습니다. 2,000스텝부터 1,000스텝마다 고정 원시 계획 30건의 검증 손실을 측정합니다.

## 진행 확인과 재시작

```bash
tail -f work/train27.log
cat work/train27/progress.json
cat work/train27/latest.json
cat work/train27/validation30/best.json
```

학습 상태는 50스텝마다 저장됩니다. 중단되면 같은 폴더에서 `bash resume.sh`를 다시 실행하세요. 이전에 풀어 둔 work 폴더를 다시 덮어쓰지 않습니다. 실행 중 GPU 메모리 부족이 발생하면 해당 배치를 CPU 오프로딩으로 한 번 재시도합니다. 원 서버의 감시 데몬과 별도 서버 간 동기화는 포함하지 않습니다. 원 서버와 새 서버가 동시에 돌면 각각 독립적으로 학습합니다.
