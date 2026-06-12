# UAV Small-Object Detection Ablation

GPU Linux 서버와 tmux 실행 절차는 `GPU_SERVER_TMUX_GUIDE.md`를 참고합니다.

VisDrone에서 다음 항목을 분리 검증하기 위한 Ultralytics YOLOv8s 실험 코드입니다.

- P3 baseline과 P2 detection path
- P2/P3 경로의 normalized Weighted Add
- bottom-up P2/P3 transition의 selective depthwise separable convolution
- CIoU, NWD-only, fixed NWD-CIoU, size-adaptive NWD-CIoU
- validation 성능, Params, GPU memory, network/predictor p50·p95 latency

Ultralytics는 `8.4.66`으로 고정되어 있습니다. 모델 YAML 파서의 기존 channel bookkeeping slot에 사용자 정의 모듈을 등록하므로 설치된 패키지 소스를 수정하지 않습니다.

**1. 서버 환경 준비**

서버의 CUDA 호환 PyTorch를 먼저 활성화한 뒤 실행합니다.

```bash
chmod +x scripts/*.sh
./scripts/setup.sh
source .venv/bin/activate
```

**2. VisDrone 변환**

원본 디렉터리가 `VisDrone2019-DET-train`, `VisDrone2019-DET-val`을 포함한다고 가정합니다. category 1~10만 사용하고 ignore/others 영역은 학습 label에서 제외합니다.

```bash
python -m uav_ablation.prepare_visdrone \
  --source /datasets/VisDrone \
  --output /datasets/VisDrone-YOLO

export VISDRONE_ROOT=/datasets/VisDrone-YOLO
```

기본값은 image symlink입니다. 별도 복사본이 필요하면 `--copy-images`를 추가합니다.

**3. tmux에서 전체 실행**

4개 GPU에 `core` ablation을 round-robin으로 배분합니다. 각 GPU는 할당된 실험을 순차 실행하므로 GPU memory 충돌이 없습니다.

```bash
./scripts/tmux_ablation.sh --gpus 0,1,2,3 --group core
tmux attach -t <출력된-session-name>
```

실험 그룹:

| 그룹 | 내용 |
|---|---|
| `core` | P3, P2, Weighted Add, DSConv, 결합 neck, proposed |
| `loss` | CIoU, NWD-only, fixed, adaptive |
| `full` | 기본 ablation 전체 |
| `sensitivity` | `tau`, `k` 민감도 |

서버 확인용 1 epoch smoke test:

```bash
./scripts/tmux_ablation.sh \
  --gpus 0,1 \
  --group core \
  --epochs 1 \
  --imgsz 640 \
  --batch 2 \
  --no-benchmark
```

중단 후 같은 명령을 다시 실행하면 완료된 실험은 건너뛰고, 미완료 실험은 `weights/last.pt`에서 재개합니다. 처음부터 다시 돌릴 때만 `--force --no-resume`을 사용합니다.

**4. 단일 실험**

```bash
python -m uav_ablation.train --name a07_proposed --device 0
```

설정 확인만 할 때:

```bash
python -m uav_ablation.train --name a07_proposed --dry-run
```

**5. 결과 집계**

```bash
python -m uav_ablation.collect
./scripts/status.sh
```

결과는 `runs/visdrone_ablation/<experiment>/`에 저장되고 전체 표는 `summary.csv`로 생성됩니다. `metrics.json`의 `network` latency는 model forward만, `predictor` latency는 tensor preprocessing, forward, NMS/postprocess를 포함합니다. 모든 latency는 batch 1, warm-up 이후 p50/p95로 기록됩니다.

**주요 설정**

- 실험 matrix: `configs/experiments.yaml`
- hyperparameter tuning: `configs/tuning.yaml`, `HYPERPARAMETER_TUNING.md`
- 데이터셋: `configs/datasets/visdrone.yaml`
- 모델 구조: `configs/models/`
- adaptive loss 기본값: `tau=0.025`, `k=8`, `C=12.8`

논문 수치 확정 시에는 동일 GPU에서 다른 프로세스를 정리하고, 고정 power/clock 정책 여부와 전처리·NMS 포함 범위를 함께 보고해야 합니다.
