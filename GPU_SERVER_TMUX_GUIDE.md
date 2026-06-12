# GPU Linux 서버 tmux 실행 가이드

이 문서는 프로젝트가 서버의 `~/uav-ablation`에 있고, VisDrone 원본 또는 변환 데이터가 서버 스토리지에 있다고 가정합니다.

## 1. 실행 위치 확인

학교 서버에 Slurm, PBS 같은 스케줄러가 있으면 로그인 노드에서 학습하지 마십시오. GPU compute node를 할당받은 다음 그 노드 안에서 tmux를 시작해야 합니다.

Slurm 예시:

```bash
salloc --gres=gpu:4 --cpus-per-task=32 --mem=128G --time=48:00:00
srun --pty bash
hostname
nvidia-smi
```

위 명령의 옵션과 파티션 이름은 학교 정책에 맞게 변경합니다. 스케줄러가 없는 공유 서버라면 `nvidia-smi`로 비어 있는 GPU와 서버 사용 규칙을 먼저 확인합니다.

주의: interactive allocation이 종료되면 그 안에서 생성한 tmux도 보통 종료됩니다. 장시간 실험은 학교가 권장하는 batch job 방식이 더 적합할 수 있습니다.

## 2. 프로젝트 전송

Git 저장소를 사용하는 경우:

```bash
git clone <repository-url> ~/uav-ablation
cd ~/uav-ablation
```

로컬 폴더를 직접 전송하는 경우 로컬 PC에서:

```bash
scp -r ./0612 <user>@<server>:~/uav-ablation
```

서버에서:

```bash
cd ~/uav-ablation
chmod +x scripts/*.sh
```

## 3. CUDA/PyTorch 환경 준비

이 프로젝트는 Python 3.10 이상과 CUDA 지원 PyTorch가 필요합니다. 먼저 학교에서 제공하는 module 또는 conda 환경을 사용합니다.

Module 환경 예시:

```bash
module avail
module load cuda
module load python
python3 -c "import torch; print(torch.__version__, torch.version.cuda)"
```

CUDA PyTorch가 이미 보이는 환경이라면:

```bash
./scripts/setup.sh
source .venv/bin/activate
```

Conda 환경을 직접 사용하는 경우에는 학교 CUDA driver와 호환되는 PyTorch를 먼저 설치한 뒤 프로젝트만 설치합니다.

```bash
conda activate <gpu-environment>
python -m pip install -e .
```

매번 서버에 접속한 뒤 학습 전에 환경을 활성화해야 합니다.

```bash
cd ~/uav-ablation
source .venv/bin/activate
```

## 4. Pretrained Weight 준비

기본 설정은 `yolov8s.pt`를 사용합니다. compute node가 인터넷에 연결되지 않으면 미리 프로젝트 루트에 weight를 둡니다.

```text
~/uav-ablation/yolov8s.pt
```

로컬 PC에서 전송하는 예:

```bash
scp yolov8s.pt <user>@<server>:~/uav-ablation/yolov8s.pt
```

파일이 로컬에 있으면 실행기가 해당 파일을 사용하고, 없으면 Ultralytics가 다운로드를 시도합니다.

## 5. VisDrone 데이터 준비

원본 구조 예:

```text
/data/VisDrone/
  VisDrone2019-DET-train/
    images/
    annotations/
  VisDrone2019-DET-val/
    images/
    annotations/
```

YOLO 형식으로 변환:

```bash
python -m uav_ablation.prepare_visdrone \
  --source /data/VisDrone \
  --output /data/VisDrone-YOLO
```

기본 방식은 이미지 symlink를 생성하므로 저장 공간을 거의 추가로 사용하지 않습니다. symlink가 허용되지 않는 스토리지에서는 `--copy-images`를 추가합니다.

```bash
python -m uav_ablation.prepare_visdrone \
  --source /data/VisDrone \
  --output /data/VisDrone-YOLO \
  --copy-images
```

현재 shell과 tmux window에 데이터 경로를 전달합니다.

```bash
export VISDRONE_ROOT=/data/VisDrone-YOLO
```

영구 설정이 필요하면 서버의 `~/.bashrc`에 추가합니다.

```bash
echo 'export VISDRONE_ROOT=/data/VisDrone-YOLO' >> ~/.bashrc
source ~/.bashrc
```

변환 결과:

```text
/data/VisDrone-YOLO/
  images/train/
  images/val/
  labels/train/
  labels/val/
```

## 6. 서버 사전 점검

GPU node와 Python 환경이 준비된 상태에서 실행합니다.

```bash
cd ~/uav-ablation
source .venv/bin/activate
export VISDRONE_ROOT=/data/VisDrone-YOLO
./scripts/server_check.sh
```

다음 항목을 확인합니다.

- `cuda_available: True`
- 사용할 GPU 개수와 이름
- `VISDRONE_ROOT`
- `yolov8s.pt` 존재 여부
- GPU별 free memory

## 7. 단일 GPU Smoke Test

본 실험 전에 proposed model 한 개를 1 epoch만 실행합니다.

```bash
CUDA_VISIBLE_DEVICES=0 python -m uav_ablation.train \
  --name a07_proposed \
  --device 0 \
  --epochs 1 \
  --imgsz 640 \
  --batch 2 \
  --workers 2 \
  --run-suffix smoke \
  --no-benchmark \
  --no-resume
```

확인:

```bash
cat runs/visdrone_ablation/a07_proposed_smoke/status.json
```

`"state": "completed"`가 나오면 모델, 데이터, custom loss, validation 경로가 정상입니다.

Smoke test 결과는 본 실험과 별도 디렉터리에 저장되므로 삭제하지 않아도 본 실험에 영향을 주지 않습니다.

## 8. GPU 메모리에 맞는 Batch 확인

기본값은 960 입력, batch 8입니다. 먼저 GPU 한 장에서 proposed model을 확인합니다.

```bash
nvidia-smi

CUDA_VISIBLE_DEVICES=0 python -m uav_ablation.train \
  --name a07_proposed \
  --device 0 \
  --epochs 1 \
  --imgsz 960 \
  --batch 8 \
  --workers 4 \
  --run-suffix batchcheck \
  --no-benchmark \
  --no-resume
```

CUDA OOM이면 batch를 `4`, 다시 실패하면 `2`로 낮춥니다. 확정한 batch는 모든 ablation에 동일하게 사용합니다.

## 9. tmux 기본 조작

새 세션:

```bash
tmux new -s test
```

세션 분리:

```text
Ctrl+b, 그 다음 d
```

세션 목록:

```bash
tmux ls
```

다시 접속:

```bash
tmux attach -t <session-name>
```

Window 이동:

```text
Ctrl+b, 그 다음 n     다음 window
Ctrl+b, 그 다음 p     이전 window
Ctrl+b, 그 다음 w     window 목록
```

스크롤:

```text
Ctrl+b, 그 다음 [
```

스크롤 모드 종료는 `q`입니다.

## 10. Core Ablation 실행

사용 가능한 physical GPU가 `0,1,2,3`일 때:

```bash
cd ~/uav-ablation
source .venv/bin/activate
export VISDRONE_ROOT=/data/VisDrone-YOLO

./scripts/tmux_ablation.sh \
  --gpus 0,1,2,3 \
  --group core \
  --session uav-core \
  --batch 8 \
  --workers 8
```

스크립트는 GPU마다 tmux window를 하나 생성합니다.

```text
uav-core:gpu-0
uav-core:gpu-1
uav-core:gpu-2
uav-core:gpu-3
```

각 GPU에는 실험이 round-robin으로 배정되고, 한 GPU 안에서는 순차 실행됩니다. 동일 GPU에서 여러 학습이 동시에 실행되지 않습니다.

세션 확인:

```bash
tmux attach -t uav-core
```

SSH 연결을 종료해도 tmux와 학습은 유지됩니다.

## 11. 실험 그룹

```text
core
  A00 P3 baseline
  A01 P2 baseline
  A02 P2 + Weighted Add
  A03 P2 + DSConv
  A04 Weighted Add + DSConv
  A07 Proposed

loss
  A04 CIoU
  A05 NWD-only
  A06 Fixed NWD-CIoU
  A07 Adaptive NWD-CIoU

full
  기본 구조 및 loss ablation 전체

sensitivity
  tau, k, NWD constant ratio 분석
```

Loss ablation 실행:

```bash
./scripts/tmux_ablation.sh \
  --gpus 0,1,2,3 \
  --group loss \
  --session uav-loss \
  --batch 8 \
  --workers 8
```

Sensitivity 실행:

```bash
./scripts/tmux_ablation.sh \
  --gpus 0,1,2,3 \
  --group sensitivity \
  --session uav-sensitivity \
  --batch 8 \
  --workers 8
```

`full`에는 core와 loss 사이에 중복되는 실험이 제거된 상태로 정의되어 있습니다. 이미 완료된 동일 이름의 실험은 자동으로 건너뜁니다.

## 12. Hyperparameter Tuning

공통 학습 recipe:

```bash
./scripts/tmux_ablation.sh \
  --manifest configs/tuning.yaml \
  --group recipe \
  --gpus 0,1,2,3 \
  --session uav-recipe \
  --batch 8
```

결과 순위:

```bash
python -m uav_ablation.rank \
  --project runs/visdrone_tuning \
  --metric map
```

Loss parameter:

```bash
./scripts/tmux_ablation.sh \
  --manifest configs/tuning.yaml \
  --group loss_tune \
  --gpus 0,1,2,3 \
  --session uav-loss-tune \
  --batch 8
```

상세 탐색 원칙은 `HYPERPARAMETER_TUNING.md`를 참고합니다.

## 13. 상태와 GPU 사용량 확인

tmux 밖에서:

```bash
nvidia-smi
watch -n 2 nvidia-smi
```

실험 상태:

```bash
source .venv/bin/activate
./scripts/status.sh
```

특정 실험:

```bash
cat runs/visdrone_ablation/a07_proposed/status.json
cat runs/visdrone_ablation/a07_proposed/metrics.json
```

상태 값:

- `running`: 학습 또는 평가 중
- `completed`: validation과 benchmark까지 완료
- `failed`: 오류 발생, traceback이 `status.json`에 저장됨

Ultralytics 학습 로그:

```bash
tail -f runs/visdrone_ablation/a07_proposed/results.csv
```

## 14. 중단 후 재개

SSH가 끊어진 경우:

```bash
ssh <user>@<server>
tmux ls
tmux attach -t uav-core
```

tmux 세션까지 종료되었지만 `last.pt`가 남아 있으면 같은 명령을 다시 실행합니다.

```bash
source .venv/bin/activate
export VISDRONE_ROOT=/data/VisDrone-YOLO

./scripts/tmux_ablation.sh \
  --gpus 0,1,2,3 \
  --group core \
  --session uav-core-resume \
  --batch 8 \
  --workers 8
```

동작:

- `completed`: 건너뜀
- `weights/last.pt` 존재: resume
- checkpoint 없음: 처음부터 실행

처음부터 다시 실행해야 할 때만 다음 옵션을 사용합니다.

```bash
--force --no-resume
```

기존 결과 디렉터리를 그대로 사용하는 `--force --no-resume`은 파일 혼동 가능성이 있으므로, 가능하면 `--run-suffix rerun1`을 함께 사용합니다.

## 15. 3-seed 최종 실험

동일한 설정을 seed 42, 43, 44로 실행합니다.

```bash
./scripts/tmux_ablation.sh \
  --gpus 0,1,2,3 --group core \
  --seed 42 --run-suffix seed42 \
  --session uav-seed42

./scripts/tmux_ablation.sh \
  --gpus 0,1,2,3 --group core \
  --seed 43 --run-suffix seed43 \
  --session uav-seed43

./scripts/tmux_ablation.sh \
  --gpus 0,1,2,3 --group core \
  --seed 44 --run-suffix seed44 \
  --session uav-seed44
```

GPU가 4개뿐이면 세 명령을 동시에 실행하지 말고 하나가 끝난 뒤 다음 seed를 실행합니다.

## 16. 결과 집계

```bash
python -m uav_ablation.collect \
  --project runs/visdrone_ablation
```

생성 파일:

```text
runs/visdrone_ablation/summary.csv
```

개별 실험:

```text
runs/visdrone_ablation/<experiment>/
  experiment.json
  status.json
  metrics.json
  results.csv
  weights/best.pt
  weights/last.pt
  validation/
```

논문 표에는 `metrics.json`과 `summary.csv`의 값을 사용합니다.

## 17. 자주 발생하는 문제

### CUDA가 False

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

- CPU-only PyTorch가 설치되었는지 확인
- GPU compute node에서 실행 중인지 확인
- 스케줄러가 GPU를 할당했는지 확인
- `CUDA_VISIBLE_DEVICES`를 확인

### CUDA OOM

- batch `8 -> 4 -> 2` 순서로 감소
- 다른 사용자 프로세스가 GPU memory를 점유했는지 확인
- 입력 크기 960은 논문 조건이므로 가능하면 먼저 batch를 낮춤

### Data path 오류

```bash
echo "$VISDRONE_ROOT"
ls "$VISDRONE_ROOT/images/train" | head
ls "$VISDRONE_ROOT/labels/train" | head
```

tmux를 만든 뒤 현재 shell에서만 `export`하면 기존 tmux 환경에는 반영되지 않습니다. `VISDRONE_ROOT`를 설정한 다음 tmux 실행 스크립트를 시작해야 합니다.

### Pretrained weight 다운로드 실패

`yolov8s.pt`를 프로젝트 루트에 직접 전송합니다.

### tmux session 이름 충돌

```bash
tmux ls
tmux kill-session -t <old-session>
```

실행 중인 세션을 종료하면 학습도 종료되므로 상태를 확인한 후 수행합니다.

### Latency 측정

latency benchmark가 실행되는 동안 같은 GPU에서 다른 학습이나 inference를 실행하지 마십시오. 논문 최종 latency는 가능하면 별도 세션에서 GPU 한 장씩 다시 측정합니다.

