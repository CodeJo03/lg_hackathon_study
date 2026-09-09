# 06. ResNet Evolution — 딥러닝의 최전선

## 📁 파일 설명
- `train_model_v75.py` — Residual Network + 10-Seed 훈련
- `script_v75_inference.py` — ResNet MLP + TTA + Platt Scaling 통합 추론

## 🎯 이 폴더에서 배울 것
1. **Residual Connection (잔차 연결)**: 현대 딥러닝의 핵심 기술
2. **Skip Connection**: 정보 소실 없이 깊은 네트워크를 쌓는 방법
3. **모든 기법의 통합**: 피처 엔지니어링 + 앙상블 + TTA + Platt Scaling

## 💡 핵심 코드 해설

### 기존 MLP (V51) vs ResNet MLP (V75)
```
[V51 - 단순 MLP]
입력 → [fc1 → BatchNorm → ReLU → Dropout] → [fc2 → BatchNorm → ReLU → Dropout] → 출력
      (256 뉴런)                              (128 뉴런)

[V75 - ResNet MLP]
입력 → [in_proj → BatchNorm → ReLU] → [ResBlock1] → [ResBlock2] → [out_proj] → 출력
      (256 뉴런)                      (256 뉴런)    (256 뉴런)    (128 뉴런)
```

### ResidualBlock의 마법
```python
class ResidualBlock(nn.Module):
    def forward(self, x):
        res = x                                    # 1. 원본 입력을 저장해둠
        x = self.relu(self.bn1(self.fc1(x)))       # 2. 첫 번째 변환
        x = self.dropout(x)
        x = self.bn2(self.fc2(x))                  # 3. 두 번째 변환
        x = self.relu(x + res)                     # 4. 💡 원본을 다시 더해줌!
        x = self.dropout(x)
        return x
```

### 왜 `x + res`가 중요한가?

**문제: 기울기 소실 (Gradient Vanishing)**
```
깊은 신경망에서 역전파(학습) 할 때:
입력 ← [변환] ← [변환] ← [변환] ← [변환] ← 오차
                    ↑
              여기쯤 오면 오차 신호가 너무 약해져서
              앞쪽 층은 거의 학습이 안 됨!
```

**해결: 잔차 연결 (Residual Connection)**
```
입력 ← [변환] ← [변환] ← [변환] ← [변환] ← 오차
  │                                           │
  └──────────── 우회도로(shortcut) ────────────┘
              ↑
        오차 신호가 우회도로를 통해
        앞쪽 층에도 강하게 전달됨!
```

> 💡 **비유**: 고속도로에 비유하면...
> - 단순 MLP = 일반 도로만 있음 → 차가 막히면 끝
> - ResNet = 고속도로(우회도로)가 추가됨 → 정보가 빠르게 전달
> 
> 이 기술이 바로 **AlphaGo, GPT, 이미지 인식(ResNet-152)** 등 
> 현대 AI의 핵심 뼈대입니다.

### 모든 기법의 통합 (V75 추론 스크립트)
```
┌─────────────────────────────────────────────────┐
│  1. 피처 엔지니어링 (30개+ 파생변수)             │
│  2. TTA (6가지 시뮬레이션 상황)                  │
│  3. 10-Seed CatBoost + ResNet MLP 앙상블        │
│  4. Platt Scaling (A=1.20)                      │
│                                                 │
│  → 모든 기법이 하나의 파이프라인으로 합쳐짐       │
└─────────────────────────────────────────────────┘
```

## 📈 이 프로젝트의 전체 진화 여정
```
V10 (750점)  → 기본 LightGBM
V31 (970점)  → + 피처 엔지니어링 + TTA
V51 (980점)  → + CatBoost+MLP 앙상블
V64 (1001점) → + Platt Scaling
V74 (1005점) → + A값 최적화
V75 (???)    → + ResNet 딥러닝 진화
```
