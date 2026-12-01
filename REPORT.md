# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
|  |  |  |  |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요.

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 (128, 10) / db2 (10,) / dx(128, 128)
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 (784, 128) / db1 (128,) / dx (128, 784)
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유<br/>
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

- `x @ W + b`에서 각 배열의 shape:
  - x는 (B, 입력 차원)으로, 행은 batch 안의 이미지 수, 열은 입력 차원이다.
  - W는 (입력 차원, 출력 차원)으로, 입력을 다음 층(은닉층 또는 출력층)에서 원하는 차원으로 바꿔준다.
  - b는 (출력 차원,)인 1차원 배열이고, broadcasting으로 B개 행 모두에 똑같이 더해진다.
  - Affine 1: x (B, 784) @ W1 (784, H) + b1 (H,) → (B, H)
  - Affine 2: x (B, H) @ W2 (H, 10) + b2 (10,) → (B, 10)
  - baseline에서는 B=128, H=128이라 숫자가 같지만 B는 이미지 수, H는 은닉 뉴런 수다.

- `dW = x.T @ dout`이 되는 이유:
    흘러들어온 입력값 x와 W를 곱해서 y를 만들었으므로, W를 조금 바꿨을 때 y가 변하는 정도는 곱해졌던 x다.
    여기에 뒤에서 넘어온 dout(∂L/∂y)을 곱하면 W에 대한 loss의 기울기가 된다(체인룰).
    이 값을 batch의 모든 이미지에 대해 더해야 하므로 x를 전치해 x.T (784, B) @ dout (B, H)로 계산하면,
    안쪽의 B가 합쳐지면서 W와 같은 (784, H)가 나온다.

- `db`를 batch 방향으로 합산하는 이유:
    forward에서 b는 broadcasting으로 batch의 모든 행(B개)에 똑같이 더해졌다.
    즉 b 하나가 B번 쓰였으므로, b를 조금 바꾸면 B개 출력이 모두 바뀐다.
    그래서 각 행에서 온 gradient를 axis=0으로 모두 더해야 b 하나에 대한 gradient가 되고,
    결과는 (B, H) → (H,)로 b와 같은 shape이 된다.

- forward 입력을 저장해야 하는 이유:
    backward에서 dW = x.T @ dout을 계산하려면 forward 때 W와 곱해졌던 입력 x의 실제 값이 필요하다.
    W를 조금 바꿨을 때 출력이 변하는 정도가 곱해졌던 x이기 때문이다.
    그런데 backward는 dout만 인자로 받고 x는 다시 받지 않으므로,
    forward에서 self.x에 저장해 두었다가 backward에서 꺼내 쓴다.

### 2.2 ReLU

- forward에서 저장한 mask:
    입력 x에서 0 이하인 위치를 True로 표시한 boolean 배열(x와 같은 shape)이다.
    forward에서는 x를 복사한 뒤 mask가 True인 칸을 0으로 만들어 반환하고,
    backward에서 같은 위치를 다시 쓰기 위해 self.mask에 저장해 둔다.

- backward에서 gradient가 0이 되는 위치와 이유:
    forward 때 입력 x가 0 이하였던 위치(mask가 True인 칸)에서 gradient가 0이 된다.
    그 칸들은 출력이 항상 0으로 고정되어, 입력을 조금 바꿔도 출력이 변하지 않는다.
    즉 기울기(∂y/∂x)가 0이므로 뒤에서 온 dout이 그 칸을 통과할 수 없다.
    반대로 x > 0인 칸은 y = x라 기울기가 1이어서 dout이 그대로 통과한다.
    그래서 forward의 mask를 그대로 재사용해 dout을 복사한 뒤 같은 위치만 0으로 만든다.

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이:
    logits는 마지막 Affine이 낸 클래스별 점수로, 음수도 될 수 있고 한 행의 합이 1이 아니다.
    확률은 logits에 exp를 취해 모두 양수로 만든 뒤 행 합으로 나눈 값(softmax)으로,
    0~1 사이이고 한 행(이미지 하나)의 합이 1이다.

- max-shift를 적용한 이유:
    exp는 입력이 조금만 커져도 값이 급격히 커져서, logits가 크면 exp에서 오버플로우(inf)가 나고 nan이 된다.
    각 행에서 그 행의 최댓값을 빼면 가장 큰 값이 0이 되어 exp 결과가 1 이하가 되고,
    최댓값 칸은 exp(0)=1이므로 분모가 최소 1이 되어 0이 될 일도 없다.
    분자와 분모에 똑같이 exp(-max)가 곱해져 약분되므로 softmax 결과는 수학적으로 같다.

- 모든 logits가 같을 때 loss가 `ln(10)`인 이유:
    logits가 모두 같으면 max-shift 후 모든 칸이 0이 되고 exp를 취하면 모두 1이 된다.
    따라서 softmax 확률은 10개 클래스가 똑같이 나눠 가져 각 칸이 1/10이 된다.
    정답 클래스의 확률도 1/10이므로 한 이미지의 loss는 -log(1/10) = log(10) ≈ 2.3026이다.
    batch의 모든 이미지가 같은 값이므로 평균을 내도 ln(10)이다.
    즉 ln(10)은 모델이 아무 정보 없이 10개 중 하나를 찍는 상태의 loss이고,
    학습 전 MNIST 초기 loss가 2.3 근처(대략 2.0~2.8)면 출력층 forward가 정상이라는 근거가 된다.
    
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미:
    예측 확률과 정답의 차이가 그대로 gradient가 된다.
    정답이 아닌 클래스는 확률만큼 양수여서 그 점수를 낮추는 방향,
    정답 클래스는 (확률 - 1)로 음수여서 그 점수를 높이는 방향으로 학습된다.
    예측이 정답과 같으면 gradient가 0이 되어 더 이상 바꿀 것이 없다.
    forward에서 loss를 batch 평균으로 계산했으므로 gradient도 batch_size로 나눈다.

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유: 
    gradient는 파라미터를 조금 키웠을 때 loss가 증가하는 방향과 크기를 나타낸다.
    따라서 gradient의 반대 방향으로 움직이면 loss가 작아지므로,
    W -= lr * dW처럼 learning rate만큼 반대 방향으로 조금씩 이동한다.

- 파라미터를 제자리에서 갱신해야 하는 이유:
    TwoLayerNet의 params dict와 Affine 레이어의 W, b는 같은 배열 객체를 공유한다.
    -=로 제자리 갱신하면 그 배열의 값이 바뀌어 레이어도 갱신된 가중치로 다음 forward를 계산한다.
    반대로 params[key] = params[key] - lr * grads[key]처럼 새 배열을 대입하면
    params만 새 배열을 가리키고 레이어는 옛 배열을 계속 보게 되어, 학습이 되지 않고 loss가 줄지 않는다.

- 한 미니배치에서 실행한 네 단계:
    1) Forward: x_batch (B, 784)를 model.forward에 넣어 Affine1 → ReLU → Affine2를 거친 logits (B, 10)를 얻는다.
    2) Loss: SoftmaxWithLoss.forward로 logits를 확률로 바꾸고 정답 y_batch와 비교해 batch 평균 loss(스칼라)를 계산한다.
    3) Backward: SoftmaxWithLoss.backward로 dlogits (B, 10)를 만들고 model.backward로 거꾸로 전달해 dW1, db1, dW2, db2를 model.grads에 모은다.
    4) Update: optimizer.update(model.params, model.grads)로 각 파라미터를 gradient 반대 방향으로 제자리 갱신한다.
    backward는 forward에서 저장한 값(x, mask, 확률)을 쓰고 update는 backward가 만든 gradient를 쓰므로, 이 순서를 바꿀 수 없다.

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 |  | 값과 shape |
| 초기 loss | `ln(10)`과 비교 |  | 출력층 forward |
| gradient check | 최대 상대 오차 |  | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 |  ->  | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` |  | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size |  |
| optimizer / learning rate |  |
| epochs / batch size |  |
| 파라미터 수 |  |
| 첫 epoch loss |  |
| 마지막 epoch loss |  |
| 관찰한 정확도 |  |
| 실행 시간 |  |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
|  |  |  |  |  |
|  |  |  |  |  |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재 / 동료 / AI |  |  |  |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념:
- 아직 설명하기 어려운 개념:
- 다시 구현한다면 먼저 확인할 것:
