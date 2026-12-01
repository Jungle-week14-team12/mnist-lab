# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

> 이 문서의 모든 수치와 그래프는 우리 팀 `main`의 `src/` 코드로 직접 실행해 측정했습니다.
> MNIST baseline 결과(loss, 정확도)는 `mnist_lab.ipynb`에 저장된 실행 결과와 같습니다.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 302 | 12 | 신예나, 조 은 | 팀원마다 개인 브랜치에서 직접 구현하고, PR로 서로의 코드를 리뷰한 뒤 `main`에 머지. `main`에는 전체 테스트를 통과한 코드만 남김 |

## 1. 전체 학습 흐름

MNIST baseline 실행 기준 (B = 128, H = 128)

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 (128, 10) / db2 (10,) / dx (128, 128)
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 (784, 128) / db1 (128,) / dx (128, 784)
-> optimizer update           W1, b1, W2, b2를 제자리에서 갱신
```

### 1.1 한 미니배치에서 값이 오가는 길

```mermaid
flowchart TD
    X["x_batch (128, 784)"] --> A1["Affine1<br/>self.x 저장"]
    A1 -->|"(128, 128)"| R["ReLU<br/>self.mask 저장"]
    R -->|"(128, 128)"| A2["Affine2<br/>self.x 저장"]
    A2 -->|"logits (128, 10)"| L["SoftmaxWithLoss<br/>y_prob, y_true 저장"]
    L --> LOSS(["loss (scalar)"])

    LOSS -.->|"dlogits (128, 10)"| A2b["Affine2.backward<br/>dW2, db2"]
    A2b -.->|"dx (128, 128)"| Rb["ReLU.backward<br/>mask 위치를 0으로"]
    Rb -.->|"(128, 128)"| A1b["Affine1.backward<br/>dW1, db1"]

    A1b ==> OPT["SGD.update<br/>W1, b1, W2, b2 -= lr * grad"]
    A2b ==> OPT
```

- 실선은 Forward, 점선은 Backward, 굵은 선은 Update임.
- SGD는 Affine 층과 같은 배열을 제자리에서 갱신하므로, 다음 batch의 Forward는 바뀐 가중치로 계산됨.
- Forward에서 각 층이 저장한 값(`self.x`, `self.mask`, `y_prob`)은 Backward에서 다시 사용됨.

### 1.2 첫 미니배치에서 실제로 측정한 backward

학습 전 모델(seed 0)에 `train()`의 첫 batch를 넣고 층을 하나씩 거꾸로 호출해 측정함.

| 단계 | shape | 측정값 |
| --- | --- | --- |
| loss | scalar | 2.3808 (ln 10 = 2.3026 근처) |
| `dlogits` = SoftmaxWithLoss.backward | (128, 10) | 평균 \|g\| 1.40e-03, 전체 합 4.8e-18 (≈ 0) |
| Affine2.backward → `dx` | (128, 128) | 평균 \|g\| 7.62e-04, ‖dW2‖ 0.445, ‖db2‖ 0.097 |
| ReLU.backward 통과 후 | (128, 128) | 평균 \|g\| 3.68e-04 (**51.2%** 위치가 mask로 0) |
| Affine1.backward → `dx` | (128, 784) | 평균 \|g\| 2.94e-04, ‖dW1‖ 1.221, ‖db1‖ 0.125 |

- `dlogits`의 전체 합이 0인 이유: 각 행에서 확률의 합도 1이고 One-hot의 합도 1이므로 행마다 1 − 1 = 0이 됨.
- ReLU를 지나면서 평균 크기가 약 절반으로 줄어듦. Forward 때 0 이하였던 51.2% 위치에서 Gradient가 끊기기 때문임.
- `dW2`와 `dW1`은 Backward 중간에 만들어지고, 바로 다음 단계인 Update에서 사용됨.

### 1.3 `Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유
: 각 단계가 바로 앞 단계에서 계산한 결과를 사용하기 때문
1. Forward → Loss
- 예측값이 없으면 Loss를 계산할 수 없음.
2. Loss → Backward
- Loss가 계산되어야 오차를 줄이기 위해 각 파라미터를 어느 방향으로 얼마나 바꿔야 할지 계산할 수 있음.
- Backward는 Forward에서 저장한 입력값과 중간 계산 결과도 사용하므로, 해당 Forward 결과가 유지되어야 함.
3. Backward → Update
- Backward가 끝나야 현재 batch에 대한 Gradient가 계산됨.
- Update는 이 Gradient를 이용해 파라미터를 변경하는 단계임.
- Gradient가 계산되기 전에 Update하면 현재 batch가 아닌 이전 batch의 Gradient를 사용하게 됨.

⇒ 한 batch에서 계산한 예측값과 Loss를 바탕으로 Gradient를 구하고, 그 Gradient로 파라미터를 갱신해야 하기 때문

## 2. 핵심 구현

### 2.1 Affine

- **`x @ W + b`에서 각 배열의 Shape**
  - `x`: `(B, 입력 차원)`으로, 행은 Batch 안의 이미지 수, 열은 입력 차원임.
  - `W`: `(입력 차원, 출력 차원)`으로, 입력을 다음 층(은닉층 또는 출력층)에서 원하는 차원으로 변환함.
  - `b`: `(출력 차원,)`인 1차원 배열임. Broadcasting으로 B개 행 모두에 똑같이 더해짐.
  - Affine 1: `x (B, 784) @ W1 (784, H) + b1 (H,) → (B, H)`
  - Affine 2: `x (B, H) @ W2 (H, 10) + b2 (10,) → (B, 10)`
  - Baseline에서는 `B=128`, `H=128`이라 숫자가 같지만, B는 이미지 수이고 H는 은닉 뉴런 수임.

- **`dW = x.T @ dout`이 되는 이유**
  - Forward에서 입력값 `x`와 가중치 `W`를 곱해 `y`를 만들었으므로, W를 조금 바꿨을 때 y가 변하는 정도는 곱해졌던 x임.
  - 여기에 뒤에서 넘어온 `dout(∂L/∂y)`을 곱하면 W에 대한 Loss의 기울기가 됨(체인룰).
  - Batch의 모든 이미지에 대한 기울기를 더해야 하므로 x를 전치해 계산함.
  - `x.T (784, B) @ dout (B, H) → (784, H)`
  - 안쪽 차원인 B가 합쳐지면서 W와 같은 Shape이 나옴.

- **`db`를 Batch 방향으로 합산하는 이유**
  - Forward에서 b는 Broadcasting으로 Batch의 모든 행(B개)에 똑같이 더해짐.
  - 즉, b 하나가 B번 사용된 것이므로 b를 조금 바꾸면 B개 출력이 모두 바뀜.
  - 따라서 각 행에서 전달된 Gradient를 `axis=0` 방향으로 모두 더해야 b 하나에 대한 Gradient가 됨.
  - 결과는 `(B, H) → (H,)`로, b와 같은 Shape이 됨.

- **Forward 입력을 저장해야 하는 이유**
  - Backward에서 `self.dW = np.dot(self.x.T, dout)`을 계산하려면 Forward 때 W와 곱해졌던 입력 x의 실제 값이 필요함.
  - W를 조금 바꿨을 때 출력이 변하는 정도가 곱해졌던 x이기 때문임.
  - 그런데 Backward는 `dout`만 인자로 받고 x는 다시 받지 않음.
  - 따라서 Forward에서 `self.x`에 저장해 두었다가 Backward에서 꺼내 사용함.

### 2.2 ReLU

- **Forward에서 저장한 Mask**
  - 입력 x에서 0 이하인 위치를 `True`로 표시한 Boolean 배열임. x와 같은 Shape을 가짐.
  - Forward에서는 x를 복사한 뒤 Mask가 `True`인 칸을 0으로 만들어 반환함.
  - Backward에서 같은 위치를 다시 사용하기 위해 `self.mask`에 저장해 둠.

- **Backward에서 Gradient가 0이 되는 위치와 이유**
  - Forward 때 입력 x가 0 이하였던 위치(Mask가 `True`인 칸)에서 Gradient가 0이 됨.
  - 해당 칸들은 출력이 항상 0으로 고정되어 입력을 조금 바꿔도 출력이 변하지 않음.
  - 즉, 기울기(∂y/∂x)가 0이므로 뒤에서 온 `dout`이 해당 칸을 통과할 수 없음.
  - 반대로 `x > 0`인 칸은 `y = x`이므로 기울기가 1이고, `dout`이 그대로 통과함.
  - 따라서 Forward에서 저장한 Mask를 재사용해 `dout`을 복사한 뒤 같은 위치만 0으로 만듦.

### 2.3 SoftmaxWithLoss

- **Logits와 확률의 차이**
  - Logits는 마지막 Affine이 출력한 클래스별 점수임. 음수도 될 수 있고 한 행의 합이 1이 아님.
  - 확률은 Logits에 exp를 취해 모두 양수로 만든 뒤, 행의 합으로 나눈 값(Softmax)임.
  - 각 값은 0~1 사이이며 한 행(이미지 하나)의 합은 1임.

- **Max-shift를 적용한 이유**
  - exp는 입력이 조금만 커져도 값이 급격히 커짐. Logits가 크면 exp에서 Overflow(`inf`)가 발생하고 `nan`으로 이어질 수 있음.
  - 각 행에서 최댓값을 빼면 가장 큰 값이 0이 되므로 exp 결과는 모두 1 이하가 됨.
  - 최댓값에 해당하는 칸은 `exp(0) = 1`이므로 분모가 최소 1이 되어 0이 될 일도 없음.
  - 분자와 분모에 똑같이 `exp(-max)`가 곱해져 약분되므로 Softmax 결과는 수학적으로 동일함.

- **모든 Logits가 같을 때 Loss가 `ln(10)`인 이유**
  - Logits가 모두 같으면 Max-shift 후 모든 칸이 0이 되고, exp를 취하면 모두 1이 됨.
  - 따라서 Softmax 확률은 10개 클래스가 똑같이 나눠 가지므로 각 칸이 `1/10`이 됨.
  - 정답 클래스의 확률도 `1/10`이므로 한 이미지의 Loss는 다음과 같음.
    - `-log(1/10) = log(10) ≈ 2.3026`
  - Batch의 모든 이미지가 같은 값이므로 평균을 내도 `ln(10)`임.
  - 즉, `ln(10)`은 모델이 아무 정보 없이 10개 중 하나를 찍는 상태의 Loss임.
  - 따라서 학습 전 MNIST 초기 Loss가 2.3 근처(대략 2.0~2.8)라면 출력층 Forward가 정상이라는 근거가 됨.

- **Gradient가 `(확률 - 정답 One-hot) / batch_size`가 되는 의미**
  - 예측 확률과 정답의 차이가 그대로 Gradient가 됨.
  - 정답이 아닌 클래스는 확률만큼 양수이므로 해당 점수를 낮추는 방향으로 학습됨.
  - 정답 클래스는 `(확률 - 1)`로 음수이므로 해당 점수를 높이는 방향으로 학습됨.
  - 예측이 정답과 같으면 Gradient가 0이 되어 더 이상 바꿀 것이 없음.
  - Forward에서 Loss를 Batch 평균으로 계산했으므로 Gradient도 `batch_size`로 나눔.

### 2.4 SGD와 학습 루프

- **Gradient 반대 방향으로 이동하는 이유**
  - Gradient는 파라미터를 조금 키웠을 때 Loss가 증가하는 방향과 그 변화량을 나타냄.
  - 따라서 Gradient의 반대 방향으로 움직이면 Loss가 작아짐.
  - `W -= lr * dW`처럼 Learning Rate만큼 반대 방향으로 조금씩 이동함.

- **파라미터를 제자리에서 갱신해야 하는 이유**
  - `TwoLayerNet`의 `params` dict와 Affine 레이어의 W, b는 같은 배열 객체를 공유함.
  - `-=`로 제자리 갱신하면 해당 배열의 값 자체가 바뀌므로 레이어도 갱신된 가중치를 사용해 다음 Forward를 계산함.
  - 반대로 `params[key] = params[key] - lr * grads[key]`처럼 새 배열을 대입하면 `params`만 새 배열을 가리키게 됨.
  - 레이어는 기존 배열을 계속 참조하므로 학습이 되지 않고 Loss도 줄지 않음.

- 한 미니배치에서 실행한 네 단계:
  1. Forward: `logits = model.forward(x_batch, train = True)`
      - x_batch (128, 784)가 Affine1 → ReLU → Affine2를 거쳐 logits (128, 10)가 된다.
  2. Loss: `loss = criterion.forward(logits, y_batch)`
      - logits를 softmax 확률로 바꾸고 정답과 비교해 batch 평균 loss(스칼라)를 구한다.
  3. Backward: `model.backward(criterion.backward())`
      - dlogits (128, 10)에서 시작해 층을 거꾸로 지나며 dW1, db1, dW2, db2를 `model.grads`에 모은다.
  4. Update: `optimizer.update(model.params, model.grads)`
      - 각 파라미터를 gradient 반대 방향으로 제자리 갱신한다. 한 batch에 **한 번만** 호출한다.

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | Day 1 13 passed, Day 1~2 누적 26 passed, Day 3 10 passed | 값과 shape |
| 초기 loss | `ln(10)`과 비교 | 2.4359 (노트북, 앞 128개), 2.3808 (첫 학습 batch). ln 10 = 2.3026. 확률 합 1.0 | 출력층 forward |
| gradient check | 최대 상대 오차 | 0.00e+00 (허용 1e-6). 모든 검사 위치에서 절대 차이가 atol 1e-8 이하라 0으로 기록됨 | backward 수학적 일치 |
| gradient check 확장 | hidden 16, 파라미터별 40개씩 160개 위치 | 수치 미분과 backward의 최대 절대 차이 3.3e-11 | 4개 파라미터 모두 일치 |
| 학습 Smoke | 인공 데이터, Adam lr 0.001, 5 epochs | 1.650 -> 0.007, 모든 파라미터 변화 True | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` | 36 passed | 전체 불변조건 |


## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| 학습 / 테스트 이미지 수 | 60,000 / 10,000 |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 (epoch당 469 step, 총 4,690 step) |
| 파라미터 수 | 101,770 (= 784×128 + 128 + 128×10 + 10) |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 |
| 관찰한 정확도 (test 10,000장) | 학습 전 9.87% → 학습 후 97.05% |
| 실행 시간 | 10.5초 , 로컬 CPU 부하에 따라 달라짐 |

### 4.1 loss 변화


![MNIST baseline loss 곡선](images/loss_curve.png)

```text
epoch   1/10  loss 0.4561  (1.2s)
epoch   2/10  loss 0.2478  (2.2s)
epoch   3/10  loss 0.1990  (3.2s)
epoch   4/10  loss 0.1681  (4.4s)
epoch   5/10  loss 0.1464  (5.5s)
epoch   6/10  loss 0.1300  (6.4s)
epoch   7/10  loss 0.1169  (7.5s)
epoch   8/10  loss 0.1067  (8.5s)
epoch   9/10  loss 0.0979  (9.4s)
epoch  10/10  loss 0.0903  (10.5s)
loss: 0.4561 -> 0.0903
observed accuracy: 97.05%
parameters: 101,770
```

- 1 → 2 Epoch에서 Loss가 가장 크게 떨어지고(`0.4561 → 0.2478`), 이후에는 완만하게 감소해 10 Epoch에서 `0.0903`이 됨.
- 첫 Epoch 평균 Loss(`0.4561`)가 초기 Loss보다 훨씬 낮은 이유는 Epoch Loss가 해당 Epoch 동안 469번 갱신하며 낮아진 Batch Loss들의 **평균**이기 때문임. Batch 단위로 기록하면 첫 Batch Loss는 `2.3808`, 마지막 Batch Loss는 `0.0433`임.

### 4.2 Gradient와 Update는 학습 중 어떻게 변했나

학습에 사용한 `train()`과 `SGD.update`를 그대로 호출하면서, `update`가 실행될 때마다 Gradient 크기와 가중치 갱신 크기만 기록함.

| 측정값 | 첫 Step | 마지막 Step |
|:---|---:|---:|
| ‖dW1‖ | 1.221 | 0.289 |
| ‖dW2‖ | 0.445 | 0.122 |
| ‖lr·dW1‖ / ‖W1‖ | 0.0076 | 0.0016 |
| ‖lr·dW2‖ / ‖W2‖ | 0.0099 | 0.0013 |

- **Gradient 크기 변화**
  - Loss가 줄수록 Backward에서 계산되는 Gradient도 작아짐.
  - 예측이 정답에 가까워지면 출력층 Gradient인 `p - onehot`이 0에 가까워짐.
  - 이 작은 값이 Chain Rule을 따라 아래층으로 전달되기 때문임.

- **가중치 갱신 크기와 누적 변화**
  - SGD는 한 Step에서 가중치를 약 0.1~1%만 움직임.
  - 이러한 작은 이동이 4,690번 누적되면서 학습이 끝났을 때 W1은 초기값 대비 `‖ΔW1‖ / ‖W1_init‖ = 56.8%`만큼 바뀜.

- **전체 학습 과정**
  - Loss에서 시작한 Gradient가 각 층을 거꾸로 지나며 `dW`를 계산함.
  - SGD는 계산된 `dW`를 이용해 같은 배열의 가중치를 제자리에서 조금씩 갱신함.
  - 이 과정이 반복되면서 Loss가 감소함.

### 4.3 학습 전후 예측

```text
target        : [7 2 1 0 4 1 4 9 5 9]
before train  : [3 2 2 3 2 2 2 2 1 0]
after train   : [7 2 1 0 4 1 4 9 6 9]
```

- **예측 결과 비교**
  - Test 데이터 앞 10개를 기준으로 학습 전에는 1개만 맞혔음. 대부분 2로 예측함.
  - 학습 후에는 9개를 맞혔으며, 남은 1개는 Test #8(정답 5)을 6으로 예측한 경우임.

- **오답 분석**
  - 해당 샘플에서 모델은 6에 `0.754`, 정답인 5에 `0.194`의 확률을 부여함.

## 5. 오류와 해결 과정

| # | 증상 | 처음 세운 가설·시도 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- | --- |
| 1 | `SoftmaxWithLoss.backward`가 실행되면 `NameError`가 날 코드 (리뷰에서 발견) | `self.y_true - 1/batch_size` 한 줄로 "정답에서 1 빼고 B로 나누기"를 표현하려 함 | logits `[[2,0,0],[0,0,0]]`, y `[0,2]` | `batch_size`가 메서드 안에 정의되지 않음. 결과를 대입하지 않았고 return이 없음. 확률이 아닌 레이블 배열에서 뺌 | `batch_size = len(self.y_true)`, 결과 대입 후 return |
| 2 | `(y_prob - y_true) / B`가 (2, 3) − (2,)에서 shape 에러를 낼 코드 (리뷰에서 발견) | 정답을 빼면 `p − onehot`이 된다고 생각함 | 같은 입력 | `y_true`는 one-hot (B, 10)이 아니라 레이블 (B,)임. broadcasting이 열 방향으로 맞춰져, B가 10이면 에러 없이 틀린 값이 나옴 | 복사본의 `[np.arange(B), y_true]` 위치에서만 1을 뺌. 손계산 dx `[[-0.1065, 0.0533, 0.0533], [0.1667, 0.1667, -0.3333]]`와 일치, Backward 테스트 통과 |
| 3 | `ReLU.backward`가 받은 `dout`을 그 자리에서 수정 (테스트는 통과) | 책 코드처럼 `dout[mask] = 0` 후 반환 | 리뷰 중 발견 | 호출한 쪽 배열이 바뀜. forward의 "입력 수정 금지" 규칙과 어긋남 | `dx = dout.copy()` 뒤 수정. ReLU Backward 테스트 통과 |
| 4 | `train()`이 shape 에러 `(B,10) @ (784,128)`를 낼 코드 (리뷰에서 발견) | gradient check 코드처럼 `criterion.forward(model.forward(...))` 형태를 사용 | logits (B, 10)이 첫 Affine (784, 128)에 들어가는 shape 추적 | Loss 단계에서 logits를 `model.forward`에 한 번 더 넣음. shape가 맞았다면 `self.x`와 mask가 덮어써져 조용히 틀렸을 것 | `criterion.forward(logits, y_batch)`로 수정. Smoke 테스트 통과 |
| 5 | 머지 후 재측정한 첫 epoch loss가 **0.3664**로, 노트북 값 0.4561과 다름. 전체 테스트는 36 passed | REPORT 그래프용 측정값이 노트북과 달라, 같은 코드가 실행되는지 의심하고 노트북 커밋과 `main`의 `src/` 차이를 비교 | 같은 seed로 1 epoch만 실행 | 브랜치 머지 과정에서 `train()`에 `optimizer.update`가 한 batch당 **두 번** 들어감. 실제로는 lr 0.2로 학습한 셈. smoke 테스트는 loss 감소만 확인해 잡지 못함 | 중복 줄 제거. 재측정 결과 0.4561 → 0.0903, 97.05%로 노트북과 일치 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재: 『밑바닥부터 시작하는 딥러닝』 | 손실 함수와 수치 미분, 계산 그래프, 곱셈·분기 노드의 역전파, Affine·Softmax-with-Loss 계층 | 책에서 읽은 개념을 바탕으로 함수들 구현 | 단위 테스트, gradient check |
| AI (Claude, 학습 보조 수준) | 코드 작성 없이 개념 질문, 구현에 어떤 NumPy 함수를 쓸지 질문, 힌트, 오류 분석 | softmax·loss·dx 손계산, 구현할 계산(수식)을 먼저 정리한 뒤 필요한 함수를 질문 | 손계산 값과 코드 결과 비교, pytest, gradient check |


## 7. 회고

#### 7.1 이번 과제를 대하는 방식

- 이번 과제의 목표는 좋은 모델을 만드는 것이 아니라, 한두 사이클을 돌려보며 각 파트가 어떻게 동작하는지 개념을 익히는 것이었다.

#### 7.2 강의 개념을 코드로 확인한 것

- **학습의 본질**
  - 강의에서 학습은 랜덤으로 시작한 W, b를 loss가 0에 가까워지도록 계속 조정하는 과정이라고 했다.
  - `train()`의 Forward → Loss → Backward → Update 네 단계를 직접 연결하면서, 이 순서가 "예측해 보고 → 얼마나 틀렸는지 재고 → 어느 쪽으로 고칠지 구하고 → 고친다"는 것임을 확인했다.

- **활성화 함수(비선형)가 필요한 이유**
  - 층을 선형으로만 쌓으면 한 번 곱한 것과 다르지 않아서 층마다 다른 관점을 볼 수 없다고 했다.
  - ReLU를 구현하며 `x ≤ 0`인 칸을 0으로 막는 것이 그 "다른 관점"을 만드는 비선형이라는 것을 이해했다. 또한 막힌 칸은 기울기도 0이라 backward에서 같은 mask를 재사용한다는 것까지 연결했다.

- **분류 문제의 출력 함수**
  - 분류 문제는 마지막 출력을 확률로 바꿔야 해서 softmax를 쓴다고 했다.
  - 모델은 logits(점수)까지만 내고, `SoftmaxWithLoss`에서 확률로 바꾼다는 역할 분리를 코드에서 확인했다. max-shift를 해도 결과가 같은 이유(분자·분모의 `exp(-max)`가 약분)도 직접 따라가 봤다.

- **손실 함수로 -log를 쓰는 이유**
  - 정답에 가까우면 변화가 작고, 틀릴수록 크게 변하며, 확률이 조금만 바뀌어도 loss가 반응해야 한다고 했다.
  - 모든 logits가 같으면 확률 `1/10`, loss = `-log(1/10) = ln(10) ≈ 2.3`이라는 것을 "10개 중 하나를 찍는 상태"의 기준값으로 이해했다.
  - `log(0)`을 피할 때 `log(p + 1e-7)`이 아니라 `np.clip`을 써야 gradient check를 통과하는 이유도 이해했다. (`+1e-7`은 loss의 미분을 1/(p+δ)로 바꿔 backward가 가정한 식과 어긋나기 때문)

- **미분과 역전파**
  - 미분은 "아주 조금 바꿨을 때 loss가 얼마나, 어느 방향으로 변하나"이고, 역전파는 앞에서 계산한 값을 재사용해서 모든 파라미터를 일일이 미분하는 비용을 줄이는 방법이라고 했다.
  - `Affine backward`에서 뒤에서 온 gradient(`dout`)에 이 층의 기울기만 곱해 앞으로 넘기는 구조를 구현했고, gradient check로 수치 미분과 같은 값이 나오는 것을 확인했다.
  - 전치가 붙는 이유를 shape과 선형대수(수반) 관점에서 다시 정리했다.

- **미니배치**
  - 6만 장을 한 번에 넣지 않고 나눠서 넣는다고 했다.
  - batch 크기 B가 shape 앞에 붙고, `db`는 batch 방향으로 합쳐야 하며, softmax gradient는 batch 평균 때문에 B로 나눈다는 것을 구현하며 확인했다.

- **경사하강법**
  - 새 W = 기존 W - (보폭 × 기울기)로 조금씩 이동한다고 했다.
  - `SGD.update`를 구현하며, params와 레이어가 같은 배열을 공유하기 때문에 반드시 제자리(`-=`)로 갱신해야 실제로 학습된다는 것을 확인했다.

#### 7.3 아직 설명하기 어려운 것

- **과적합**
  - 강의에서 학습 데이터에만 맞춰져 실제 데이터에서 정확도가 떨어지는 문제가 신경망의 큰 과제이고, 그래서 학습/테스트 데이터를 나눈다고 했다.
  - 이번에는 baseline 1회만 실행해서 train/test 차이나 Dropout 효과를 직접 확인하지는 못했다.
  - 지금은 test로 한 번만 평가했는데, 설정을 바꿔 가며 비교하려면 검증 데이터를 따로 둬야 한다. test 정확도를 보고 epoch나 Dropout 여부를 정하면 모델이 간접적으로 test에 맞춰져, test가 더 이상 처음 보는 데이터가 아니게 되기 때문이다.

- **옵티마이저와 초기화**
  - 강의에서 SGD 외에 Momentum, Adam 같은 방법과 가중치 초깃값이 출발점을 정해 학습 속도에 영향을 준다고 했지만, 이번에는 제공된 He 초기화와 SGD(`lr=0.1`)를 그대로 써서 차이를 비교하지 않았다.

- **비선형 함수의 선택**
  - ReLU와 Sigmoid 중 어떤 상황에서 무엇이 더 나은지는 개념으로만 알고 실험해 보지 않았다.

#### 7.4 다시 구현한다면 먼저 확인할 것
  - 구현 전에 전체 조립도부터 읽는다.

    이번에는 Affine부터 바로 짜기 시작해서 "몇 층인지, 이 함수가 어디서 호출되는지"를 중간에 network.py와 training.py를 보고 알았다.
    부품(layer)을 만들기 전에 조립도(network)와 호출하는 쪽(train, 테스트)을 먼저 보면
    각 함수가 무엇을 반환하고 무엇을 저장해야 하는지가 미리 정해진다.

  - 함수마다 "입력 shape → 출력 shape → 저장할 값"을 먼저 적고 코드를 쓴다.

    수식은 맞게 이해했는데 shape이나 축 방향을 코드로 옮기는 과정에서 오류가 생긴 경우들이 있었다.
    특히 B와 H처럼 숫자가 같은 차원은 기호로 구분해 두지 않으면 리뷰할 때도 놓친다.

  - 큰 데이터로 돌리기 전에 손으로 계산할 수 있는 작은 배열로 먼저 확인한다.

    (2, 3) 정도의 배열로 결과와 shape을 직접 출력해 보면, 오류가 어느 줄에서 생겼는지 바로 좁힐 수 있었다.

  - 검증 도구가 무엇을 확인하는지 알고 쓴다.

    forward 테스트를 통과해도 backward와 맞지 않을 수 있고(log 하한 처리), 단위 테스트를 통과해도 학습 루프 연결은 별개였다.
    단위 테스트 → gradient check → Smoke → 실제 데이터 순서로, 각 단계가 무엇을 보장하는지 구분해서 진행한다.