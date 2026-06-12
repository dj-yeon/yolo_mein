# Hyperparameter Tuning Protocol

## 원칙

구조 ablation과 학습 recipe 탐색을 동시에 수행하면 각 구조가 서로 다른 조건에서 비교되어 기여도 해석이 불가능해집니다. 아래 순서를 고정합니다.

1. P2 baseline 하나에서 공통 학습 recipe를 선택합니다.
2. 선택한 recipe를 모든 구조 ablation에 동일하게 적용합니다.
3. 제안 모델에서만 `tau`, `k`, NWD constant ratio를 탐색합니다.
4. 최종 설정을 200 epoch로 재학습하고 seed 3개로 반복합니다.
5. test set은 최종 설정 확정 전까지 사용하지 않습니다.

## 1단계: 공통 Recipe Screening

`configs/tuning.yaml`의 `recipe` 그룹은 100 epoch, seed 42에서 다음 항목만 비교합니다.

- SGD learning rate: `0.005`, `0.01`, `0.02`
- weight decay: `0.00025`, `0.0005`, `0.001`
- geometric augmentation: light, reference, strong
- optimizer: SGD와 AdamW

```bash
./scripts/tmux_ablation.sh \
  --manifest configs/tuning.yaml \
  --group recipe \
  --gpus 0,1,2,3 \
  --session uav-recipe

python -m uav_ablation.rank --project runs/visdrone_tuning --metric map
```

가장 높은 한 run을 즉시 확정하지 않습니다. 상위 2개가 AP 차이 `0.3` percentage point 이내라면 더 단순하거나 안정적인 설정을 선택하고, 두 후보를 200 epoch 및 seed 3개로 확인합니다.

GPU memory가 허용하는 가장 큰 batch를 먼저 고정하십시오. batch를 변경하면 effective optimization과 BatchNorm 통계가 달라지므로 탐색 중간에 바꾸지 않습니다.

1차 screening 뒤에는 각 축에서 선택된 값을 조합한 2~4개 후보를 `configs/tuning.yaml`에 복제해 `recipe_joint` 같은 새 그룹으로 100 epoch 재검증합니다. 예를 들어 `lr0=0.005`, `weight_decay=0.001`, light augmentation이 각각 우수했다면 세 값을 함께 적용한 run이 필요합니다. 개별 효과의 단순 합이 보장되지 않기 때문입니다.

## 2단계: Loss Parameter Screening

1단계에서 선택한 `optimizer`, `lr0`, `weight_decay`, augmentation 값을 다음 두 파일에 동일하게 반영합니다.

- `configs/tuning.yaml`의 `defaults.train`
- `configs/experiments.yaml`의 `defaults.train`

그 후 loss 후보를 실행합니다.

```bash
./scripts/tmux_ablation.sh \
  --manifest configs/tuning.yaml \
  --group loss_tune \
  --gpus 0,1,2,3 \
  --session uav-loss-tune

python -m uav_ablation.rank --project runs/visdrone_tuning --metric map
```

탐색 범위:

| Parameter | Candidates | 의미 |
|---|---:|---|
| `tau` | `0.015, 0.025, 0.035` | NWD 비중이 커지는 객체 크기 경계 |
| `k` | `2, 4, 8, 12` | 경계 주변 가중치 변화의 급격함 |
| `nwd_constant_ratio` | `0.01, 0.02, 0.03` | NWD 거리 감도의 입력 크기 대비 비율 |

`tau=0.025`는 정사각형 객체 기준 960 입력에서 약 24 px, 640 입력에서 약 16 px에 대응합니다. `nwd_constant_ratio=0.02`는 NWD 상수 `C=0.02*sqrt(HW)`이므로 960에서는 19.2, 640에서는 12.8입니다. 입력 해상도가 달라도 같은 상대적 거리 민감도를 유지합니다.

가중치는 `alpha=1/(1+(s/tau)^k)`와 같습니다. `k=2`는 완만하고 `k=8~12`는 사실상 임계값에 가까우므로, 논문에서 연속 적응의 장점을 주장하려면 `k` 민감도 결과를 반드시 제시해야 합니다.

## 선택 기준

주 지표는 validation AP50-95로 두되, 논문의 핵심 주장이 작은 객체이므로 최종 선택에서는 다음 우선순위를 사용합니다.

1. AP small 또는 논문에서 정의한 tiny/small AP
2. AP75
3. 전체 AP50-95
4. p95 latency

현재 기본 rank 명령은 Ultralytics validation AP50-95를 사용합니다. 작은 객체 전용 evaluator를 추가하기 전에는 전체 AP 차이가 매우 작은 후보를 과도하게 해석하지 마십시오.

## 최종 재현성 실험

- screening: seed `42`, 100 epoch
- confirmation: seed `42, 43, 44`, 200 epoch
- 보고값: 평균과 표준편차
- 모든 ablation: 동일 optimizer, augmentation, input size, epoch, seed 목록
- latency: 학습 결과 선택과 분리하여 동일 GPU, batch 1, warm-up 이후 측정

하이퍼파라미터를 test set에서 선택하거나 각 ablation에 별도 최적값을 주면 비교의 공정성이 깨집니다. 별도 최적화를 수행했다면 모든 비교 모델에 같은 탐색 예산을 제공해야 합니다.

동일 그룹의 3-seed 확인은 결과 디렉터리가 겹치지 않도록 suffix를 사용합니다.

```bash
./scripts/tmux_ablation.sh --gpus 0,1,2,3 --group core --seed 42 --run-suffix seed42
./scripts/tmux_ablation.sh --gpus 0,1,2,3 --group core --seed 43 --run-suffix seed43
./scripts/tmux_ablation.sh --gpus 0,1,2,3 --group core --seed 44 --run-suffix seed44
```
