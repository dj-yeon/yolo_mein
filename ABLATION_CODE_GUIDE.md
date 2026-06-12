# Ablation별 코드 설명

## 1. 공통 실행 구조

모든 실험은 `configs/experiments.yaml`의 공통 학습 조건을 사용합니다.

- epoch: 200
- input size: 960
- batch size: 8
- optimizer: SGD
- initial learning rate: 0.01
- weight decay: 0.0005
- seed: 42

실험별로 달라지는 값은 `model`과 `loss` 항목뿐입니다. `uav_ablation/train.py`는 선택된 실험 설정을 읽고, 사용자 정의 모듈과 loss를 등록한 다음 동일한 학습 및 평가 절차를 실행합니다.

```python
loss_config = register_ultralytics_extensions(experiment.get("loss"))
model = YOLO(model_path, task="detect")
model.train(..., **train_args)
```

따라서 구조 ablation에서는 loss를 CIoU로 고정하고, loss ablation에서는 모델 구조를 `yolov8s_p2_wadd_dsconv.yaml`로 고정합니다.

아래에 기재한 Params는 YAML 구조 점검 시 기본 `nc=80`으로 생성한 값입니다. VisDrone 학습에서는 데이터셋 설정에 따라 `nc=10`으로 detection head가 재구성됩니다. 논문 표에는 구조 점검 값을 사용하지 말고 각 학습 결과의 `metrics.json`에 기록된 Params와 GFLOPs를 사용해야 합니다.

## 2. 모델 YAML 읽는 방법

Ultralytics 모델 YAML의 각 행은 다음 형식입니다.

```text
[from, repeats, module, arguments]
```

예를 들어 다음 코드는 직전 feature를 2배 upsampling합니다.

```yaml
- [-1, 1, nn.Upsample, [null, 2, nearest]]
```

다음 코드는 직전 출력과 backbone 4번 layer의 출력을 channel 방향으로 연결합니다.

```yaml
- [[-1, 4], 1, Concat, [1]]
```

`scale: s`이므로 `scales.s = [0.33, 0.50, 1024]`가 적용되어 YAML에 작성된 반복 수와 channel이 YOLOv8s 크기로 조정됩니다.

## 3. A00: P3 Baseline

설정:

```yaml
model: configs/models/yolov8s_p3.yaml
loss:
  mode: ciou
```

Detection head:

```yaml
- [[15, 18, 21], 1, Detect, [nc]]
```

P3, P4, P5 feature만 사용하며 stride는 각각 8, 16, 32입니다. 입력 크기가 960이면 detection feature map 크기는 대략 120x120, 60x60, 30x30입니다.

목적:

- 일반적인 YOLOv8 P3 구조의 기준 성능 측정
- P2 경로 추가의 정확도 및 연산량 변화를 비교하기 위한 기준점

측정된 모델 구조:

- Params: 11,166,560
- Detection stride: [8, 16, 32]

## 4. A01: P2 Baseline

설정:

```yaml
model: configs/models/yolov8s_p2.yaml
loss:
  mode: ciou
```

P3 feature를 한 번 더 upsampling하고 backbone의 P2 feature와 결합합니다.

```yaml
- [-1, 1, nn.Upsample, [null, 2, nearest]]
- [[-1, 2], 1, Concat, [1]]
- [-1, 3, C2f, [128]]
```

Detection head:

```yaml
- [[18, 21, 24, 27], 1, Detect, [nc]]
```

P2, P3, P4, P5의 네 개 feature를 사용하며 stride는 4, 8, 16, 32입니다. 960 입력에서 P2 feature map은 약 240x240이므로 작은 객체가 P3보다 더 많은 grid cell에 표현됩니다.

목적:

- P2 추가가 작은 객체 AP를 향상시키는지 검증
- P2 추가에 따른 FLOPs, memory, latency 증가량 측정

측정된 모델 구조:

- Params: 10,884,336
- Detection stride: [4, 8, 16, 32]

Params가 P3 baseline보다 작더라도 P2의 높은 spatial resolution 때문에 FLOPs와 latency는 증가할 수 있습니다. Params만으로 경량성을 판단하면 안 됩니다.

## 5. A02: P2 + Weighted Add

설정:

```yaml
model: configs/models/yolov8s_p2_wadd.yaml
loss:
  mode: ciou
```

P2/P3 고해상도 구간의 일부 `Concat`을 학습 가능한 Weighted Add로 교체합니다.

```yaml
- [-1, 1, Conv, [256, 1, 1]]
- [[-1, 4], 1, CBFuse, [2, 0.0001]]

- [-1, 1, Conv, [128, 1, 1]]
- [[-1, 2], 1, CBFuse, [2, 0.0001]]
```

Weighted Add는 입력 tensor의 shape가 같아야 하므로, 직전 1x1 Conv가 channel 수를 backbone feature와 맞춥니다.

실제 구현:

```python
positive = torch.relu(self.weights)
normalized = positive / (positive.sum() + self.epsilon)
output = sum(weight * feature for weight, feature in zip(normalized, features))
```

수식:

```text
F_out = sum(ReLU(w_i) * F_i) / (epsilon + sum(ReLU(w_i)))
```

모든 가중치는 1로 초기화되므로 학습 초기에는 두 feature가 거의 동일한 비중을 가집니다. 학습 과정에서 각 입력 feature의 중요도를 조절합니다.

`CBFuse`는 실제 사용 모듈이 아닙니다. Ultralytics YAML parser의 channel 계산 기능을 재사용하기 위한 이름이며, 실행 전에 다음과 같이 `WeightedAdd`로 교체됩니다.

```python
tasks.CBFuse = WeightedAdd
```

목적:

- 단순 Concat 대신 선택적 feature fusion의 효과 검증
- channel 증가를 억제하면서 P2/P3 정보를 결합할 수 있는지 확인

측정된 Params: 11,094,006

1x1 channel alignment가 추가되므로 Weighted Add가 반드시 Params까지 감소시키는 것은 아닙니다. 이 ablation의 핵심 평가는 Params보다 FLOPs, memory, latency와 AP의 trade-off입니다.

## 6. A03: P2 + Selective DSConv

설정:

```yaml
model: configs/models/yolov8s_p2_dsconv.yaml
loss:
  mode: ciou
```

P2에서 P3, P3에서 P4로 이동하는 고해상도 bottom-up downsampling 연산만 DSConv로 교체합니다.

```yaml
- [-1, 1, GhostConv, [128, 3, 2]]
...
- [-1, 1, GhostConv, [256, 3, 2]]
```

YAML의 `GhostConv`는 parser 호환용 이름입니다. 실제 실행 모듈은 다음 등록에 의해 `DSConv`입니다.

```python
tasks.GhostConv = DSConv
```

DSConv 구현:

```python
self.depthwise = Conv(c1, c1, 3, stride, g=c1)
self.pointwise = Conv(c1, c2, 1, 1)
```

연산 과정:

1. Depthwise Conv: 각 입력 channel을 독립적으로 3x3 convolution
2. Pointwise Conv: 1x1 convolution으로 channel 정보를 결합

이론적 연산량:

```text
Standard Conv = H * W * K^2 * C_in * C_out
DSConv = H * W * (K^2 * C_in + C_in * C_out)
```

P4/P5 저해상도 구간에는 Standard Conv를 유지합니다. 모든 convolution을 DSConv로 바꾸지 않고 연산 부담이 큰 P2/P3 구간에만 적용하는 것이 selective 설계의 핵심입니다.

목적:

- 고해상도 경로의 연산량 감소
- 전체 DSConv 치환으로 인한 표현력 저하 방지

측정된 Params: 10,722,608

## 7. A04: P2 + Weighted Add + DSConv

설정:

```yaml
model: configs/models/yolov8s_p2_wadd_dsconv.yaml
loss:
  mode: ciou
```

Weighted Add와 selective DSConv를 동시에 사용하지만 bbox loss는 기존 CIoU+DFL을 유지합니다.

주요 구조:

```yaml
- [[-1, 4], 1, CBFuse, [2, 0.0001]]
- [[-1, 2], 1, CBFuse, [2, 0.0001]]
- [-1, 1, GhostConv, [256, 3, 2]]
- [[-1, 16], 1, CBFuse, [2, 0.0001]]
- [-1, 1, GhostConv, [512, 3, 2]]
```

목적:

- 두 경량 neck 구성의 결합 효과 측정
- loss 변경 없이 구조만으로 발생하는 성능 변화를 분리
- A07과 비교하여 adaptive loss의 순수 기여도 측정

측정된 모델 구조:

- Params: 10,768,438
- Detection stride: [4, 8, 16, 32]

## 8. 공통 Box Loss 구현

CIoU, NWD, fixed loss, adaptive loss는 동일한 `AdaptiveBboxLoss` 안에서 `alpha`만 변경합니다.

```python
if mode == "nwd":
    alpha = 1
elif mode == "fixed":
    alpha = fixed_alpha
elif mode == "ciou":
    alpha = 0
else:
    alpha = adaptive_weight(target_size)
```

최종 box loss:

```python
mixed = alpha * nwd_loss + (1.0 - alpha) * ciou_loss
loss_box = weighted_mean(mixed)
```

Task-aligned assignment가 계산한 `target_scores`를 가중치로 사용하므로 기존 Ultralytics의 positive sample weighting 방식은 유지됩니다.

DFL도 모든 loss ablation에서 동일하게 유지됩니다.

```python
target_ltrb = bbox2dist(anchor_points, target_bboxes, reg_max - 1)
loss_dfl = DFLoss(pred_dist, target_ltrb)
```

따라서 loss ablation에서 변경되는 것은 box overlap/distance 항뿐이며 classification loss, assignment, DFL은 동일합니다.

## 9. A05: NWD-only

설정:

```yaml
loss:
  mode: nwd
  nwd_constant_ratio: 0.02
```

`mode=nwd`이면 `alpha=1`이므로 box loss는 NWD만 사용합니다.

```text
L_box = L_NWD
```

NWD 계산:

```text
W = sqrt(||c_p-c_t||^2 + ||(wh_p-wh_t)/2||^2)
L_NWD = 1 - exp(-W/C)
```

`C`는 입력 해상도에 따라 다음과 같이 설정됩니다.

```text
C = 0.02 * sqrt(HW)
```

960 입력에서는 19.2, 640 입력에서는 12.8입니다.

목적:

- IoU를 완전히 제거했을 때 작은 객체 localization 특성 확인
- CIoU와 NWD의 상호 보완 필요성 검증

## 10. A06: Fixed NWD-CIoU

설정:

```yaml
loss:
  mode: fixed
  fixed_alpha: 0.5
  nwd_constant_ratio: 0.02
```

모든 객체에 동일한 가중치를 적용합니다.

```text
L_box = 0.5 * L_NWD + 0.5 * L_CIoU
```

목적:

- 단순 혼합만으로 성능이 향상되는지 확인
- A07과 비교하여 객체 크기에 따른 adaptive weighting의 필요성 검증

## 11. A07: Proposed Adaptive Loss

설정:

```yaml
loss:
  mode: adaptive
  tau: 0.025
  k: 8.0
  nwd_constant_ratio: 0.02
```

Target bbox의 정규화 크기:

```python
s = sqrt(target_width * target_height / image_area)
```

Adaptive weight:

```python
alpha = sigmoid(k * (log(tau) - log(s + epsilon)))
```

동일한 식을 다음과 같이 표현할 수 있습니다.

```text
alpha(s) = 1 / (1 + (s/tau)^k)
```

최종 loss:

```text
L_box = alpha(s) * L_NWD + (1-alpha(s)) * L_CIoU
```

- 작은 객체: `s < tau`, alpha가 커져 NWD 비중 증가
- 큰 객체: `s > tau`, alpha가 작아져 CIoU 비중 증가
- `tau`: NWD와 CIoU 비중이 전환되는 객체 크기
- `k`: 전환의 급격함

`tau=0.025`는 정사각형 객체를 가정하면 960 입력에서 약 24x24 px, 640 입력에서 약 16x16 px에 해당합니다.

Target bbox 크기를 사용하는 이유는 예측 bbox 크기에 따라 loss 가중치가 변하면 모델이 가중치를 낮추기 위해 bbox 크기를 왜곡할 수 있기 때문입니다. Ground truth 크기를 사용하면 가중치가 안정적으로 결정됩니다.

목적:

- 작은 객체에는 위치 변화에 연속적인 NWD 신호 제공
- 중대형 객체에는 overlap과 aspect ratio를 고려하는 CIoU 유지
- fixed loss 대비 size-adaptive weighting의 효과 검증

## 12. Sensitivity Ablation

모든 sensitivity 실험은 A07의 구조와 학습 조건을 유지하고 한 파라미터만 변경합니다.

### Tau

```text
0.015, 0.025, 0.035
```

`tau`가 커질수록 더 많은 객체가 작은 객체로 취급되어 NWD 비중이 증가합니다.

### k

```text
2, 4, 8, 12
```

`k=2`는 완만한 전환, `k=8~12`는 임계값에 가까운 급격한 전환입니다.

### NWD constant ratio

```text
0.01, 0.02, 0.03
```

ratio가 작으면 같은 위치 오차에 대한 NWD loss가 빠르게 증가하고, ratio가 크면 변화가 완만해집니다.

## 13. 논문용 Ablation 표 구성

구조 ablation:

| Experiment | P2 | Weighted Add | Selective DSConv | Adaptive Loss |
|---|---:|---:|---:|---:|
| A00 | No | No | No | No |
| A01 | Yes | No | No | No |
| A02 | Yes | Yes | No | No |
| A03 | Yes | No | Yes | No |
| A04 | Yes | Yes | Yes | No |
| A07 | Yes | Yes | Yes | Yes |

Loss ablation:

| Experiment | CIoU | NWD | Weight |
|---|---:|---:|---|
| A04 | Yes | No | alpha=0 |
| A05 | No | Yes | alpha=1 |
| A06 | Yes | Yes | alpha=0.5 |
| A07 | Yes | Yes | alpha=alpha(s) |

보고할 지표:

- AP50-95, AP50, AP75
- AP tiny/small/medium
- Params, GFLOPs
- peak GPU memory
- p50/p95 latency
- seed 3회의 평균과 표준편차
