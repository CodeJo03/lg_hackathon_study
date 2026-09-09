# 03. Ensemble 10-Seed — 집단 지성

## 📁 파일 설명
- `train_model_v51.py` — CatBoost + MLP를 10개 랜덤 시드로 훈련
- `script_v51_inference.py` — 20개 모델(CatBoost 10 + MLP 10)의 평균 예측

## 🎯 이 폴더에서 배울 것
1. **앙상블(Ensemble)**: 여러 모델의 예측을 합쳐 더 정확한 결과를 얻는 기법
2. **다중 시드(Multi-Seed)**: 같은 구조를 랜덤 시드만 바꿔 여러 번 훈련하는 기법
3. **PyTorch MLP**: 딥러닝의 기초인 다층 퍼셉트론 신경망

## 💡 핵심 코드 해설

### 왜 두 가지 모델을 섞는가?
```
CatBoost (트리 기반)  ─── 85% ──┐
                                 ├──→ 최종 예측
MLP (신경망 기반)     ─── 15% ──┘
```
- **CatBoost**: "만약 이닝이 7 이상이고, 볼카운트가 3-2이면..." 같은 규칙 기반 판단에 강함
- **MLP**: 수십 개 변수 간의 복잡한 비선형 관계를 포착하는 데 강함
- 작동 방식이 완전히 다른 두 모델을 섞으면, 각자의 단점이 서로 보완됨

### 10-Seed 훈련이란?
```python
seeds = [42, 123, 456, 789, 2024, 2025, 2026, 3141, 9999, 12345]
for seed in seeds:
    model = CatBoostClassifier(random_seed=seed)
    model.fit(X, y)  # 같은 데이터로, 다른 랜덤 초기화로 훈련
```
- 랜덤 시드가 다르면 → 트리 분기 순서나 신경망 초기 가중치가 달라짐
- 10개 모델의 예측 평균을 내면 → 개별 모델의 "운 나쁜 실수"가 상쇄됨

### MLP (다층 퍼셉트론) 구조
```python
class BaseballMLP(nn.Module):
    # 입력(피처 80개) → 256뉴런 → 128뉴런 → 출력(1개, 성공 확률)
    self.fc1 = nn.Linear(input_dim, 256)   # 첫 번째 층
    self.fc2 = nn.Linear(256, 128)         # 두 번째 층
    self.out = nn.Linear(128, 1)           # 출력 층
    
    # BatchNorm: 각 층의 출력값을 정규화 → 학습 안정화
    # Dropout(0.3): 30%의 뉴런을 랜덤으로 끔 → 과적합 방지
```

### Embedding이란?
```python
self.embeddings = nn.ModuleList([nn.Embedding(n, d) for n, d in cat_dims])
# 범주형 변수(팀 이름, 투수 손잡이 등)를 연속적인 벡터로 변환
# 예: "LG" → [0.23, -0.45, 0.12], "두산" → [0.67, 0.11, -0.33]
# AI가 "LG와 두산은 비슷한 팀이네"를 스스로 학습!
```

## 📈 성능 변화
- Before (V31): ~970점
- After (V51): ~980점 (**+10점**)
- 주요 원인: 서로 다른 관점의 모델들이 실수를 상쇄
