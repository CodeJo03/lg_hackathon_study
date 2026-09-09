# 🏆 LG Aimers 6기 - 야구 제구력 예측 AI 해커톤 스터디

> **DACON 온라인 해커톤** | 평가지표: Brier Skill Score (BSS)  
> **최고 달성 점수: 1,005점** (A=1.20 Platt Scaling 적용)

## 📌 프로젝트 소개

이 저장소는 **LG Aimers 6기 온라인 해커톤**에서 실제 사용한 코드들을 공부 목적으로 정리한 것입니다.  
AI/ML 지식이 없는 상태에서 시작하여, 다양한 머신러닝·딥러닝 기법을 실전에 적용하며 점수를 끌어올린 과정을 담고 있습니다.

### 🎯 문제 정의
- **목표**: 야구 투수의 제구 성공 여부(`control_success`)를 **확률**로 예측
- **데이터**: 2019~2024년 KBO 리그 투구 데이터 (약 150만 행)
- **평가**: Brier Skill Score — 확률 예측의 정확도를 측정하는 지표

---

## 📂 폴더 구조

```
lg_hackathon_study/
├── README.md                          ← 지금 읽고 있는 이 파일
├── .gitignore
│
├── 01_baseline/                       ← 🟢 입문: 기본 머신러닝
│   ├── train_model_v10.py             ← LightGBM 단일 모델 훈련
│   └── script_v10.py                  ← 추론(inference) 스크립트
│
├── 02_feature_engineering_tta/        ← 🟡 중급: 피처 엔지니어링 + TTA
│   ├── train_model_v31.py             ← 30개+ 파생 변수 생성
│   └── script_v31_inference.py        ← Test-Time Augmentation 적용
│
├── 03_ensemble_10seed/                ← 🟠 고급: 앙상블 학습
│   ├── train_model_v51.py             ← CatBoost + MLP 10-Seed 앙상블
│   └── script_v51_inference.py        ← 20개 모델 평균 추론
│
├── 04_platt_scaling/                  ← 🔴 고급: 확률 캘리브레이션
│   └── script_v64_platt_inference.py  ← Platt Scaling으로 1001점 달성
│
├── 05_overfitting_lesson/             ← ⚠️ 교훈: 과적합 사례
│   ├── train_model_v72_OVERFIT.py     ← ID 포함 → 544점 폭락
│   └── train_model_v73_FIXED.py       ← ID 제거 → 937점 회복
│
└── 06_resnet_evolution/               ← 🚀 최신: 딥러닝 진화
    ├── train_model_v75.py             ← Residual Network + 10-Seed
    └── script_v75_inference.py        ← TTA + Platt Scaling 통합
```

---

## 📖 학습 순서 & 핵심 개념

### 1️⃣ `01_baseline` — 머신러닝의 첫걸음
**핵심 개념**: `LightGBM`, `train/test split`, `predict_proba`

모든 AI 모델의 기본 흐름을 이해하는 단계입니다:
```
데이터 로드 → 전처리 → 모델 학습(fit) → 예측(predict) → 제출
```

**공부 포인트**:
- `pd.read_csv()`로 데이터를 불러오는 방법
- `LGBMClassifier`의 하이퍼파라미터가 각각 무슨 역할을 하는지
- `predict_proba()`가 왜 `predict()`보다 이 대회에서 중요한지 (확률 예측이니까!)

---

### 2️⃣ `02_feature_engineering_tta` — 도메인 지식의 힘
**핵심 개념**: `Feature Engineering`, `Test-Time Augmentation`  
**성과**: 기본 모델 대비 약 **+100점 이상** 향상

**피처 엔지니어링이란?**  
원본 데이터에는 없는 새로운 변수를 만들어 AI에게 "힌트"를 주는 것입니다.

```python
# 예시: 투수 피로도 = 던진 공 수 × 이닝
df['pitcher_fatigue'] = df['asof_pitcher_n'] * df['inning']

# 예시: 풀카운트 여부 (3볼 2스트라이크)
df['is_full_count'] = ((df['balls_before'] == 3) & (df['strikes_before'] == 2)).astype(int)
```

> 💡 **왜 성능이 올랐나?**  
> AI는 숫자의 패턴만 봅니다. "7회에 100구를 던진 투수는 지칠 거야"라는 인간의 야구 지식을 수학 공식으로 만들어 AI에게 떠먹여 줬기 때문입니다.

**TTA(Test-Time Augmentation)란?**  
테스트 데이터를 살짝 변형한 6가지 버전(점수차+1, 이닝+1 등)을 만들어 예측값의 평균을 내는 기법입니다. 모델이 한 가지 상황만 보고 섣불리 판단하는 것을 방지합니다.

---

### 3️⃣ `03_ensemble_10seed` — 집단 지성
**핵심 개념**: `Ensemble`, `Multi-Seed`, `CatBoost + MLP`  
**성과**: 단일 모델 대비 약 **+50점** 향상

```
최종 예측 = CatBoost 예측값 × 85% + MLP 예측값 × 15%
```

**공부 포인트**:
- **CatBoost**: 트리 기반 모델. 범주형(카테고리) 데이터를 자동 처리하는 강점
- **MLP (다층 퍼셉트론)**: 신경망 기반 모델. 비선형 패턴 포착에 강점
- **10-Seed**: 같은 구조의 모델을 랜덤 시드만 바꿔 10번 훈련 → 예측값 평균
- 서로 **작동 방식이 완전히 다른** 두 모델을 섞으면 각자의 약점이 보완됨

---

### 4️⃣ `04_platt_scaling` — 확률의 미세 조정
**핵심 개념**: `Platt Scaling`, `Logit`, `Calibration`  
**성과**: 970점 → **1,001점** (마의 1000점 돌파! 🎉)

```python
# 핵심 코드 1줄
calibrated_logit = 1.24 * blended_logit - 0.023
final_pred = 1 / (1 + exp(-calibrated_logit))   # 시그모이드 함수
```

> 💡 **왜 성능이 올랐나?**  
> Brier Score는 정답을 맞출 때 "얼마나 강한 확신"을 가졌냐에 따라 보너스를 줍니다.  
> `A=1.24`를 곱하면 모델이 0.6이라고 예측한 것을 0.65쯤으로 밀어서 "확신"을 키웁니다.  
> 다만 너무 키우면(A=1.40) 틀렸을 때 페널티가 커져서 점수가 오히려 떨어집니다.  
> 
> 실험 결과, **A=1.20이 최적**이었습니다 (1,005점).

---

### 5️⃣ `05_overfitting_lesson` — 가장 중요한 교훈 ⚠️
**핵심 개념**: `Overfitting (과적합)`, `Data Leakage`  
**성과**: 1,001점 → **544점으로 폭락** (V72) → 937점 회복 (V73)

이 폴더에는 **일부러 실패한 코드**(V72)와 **고친 코드**(V73)가 함께 들어 있습니다.

**무슨 일이 있었나?**
```python
# V72 (544점 - 실패): pitcher_id, batter_id를 피처로 사용
cat_features = ['pitcher_id', 'batter_id', 'top_bottom', ...]

# V73 (937점 - 수정): ID를 제거
drop_cols = ['row_id', 'control_success', 'pitcher_id', 'batter_id']
```

> ⚠️ **과적합이란?**  
> AI가 시험 공부를 하지 않고 **기출문제 정답을 통째로 외워버리는 것**입니다.  
> `pitcher_id`를 넣으면 AI가 "고우석(ID:123)이 이정후(ID:456)한테 작년 5월에 안타 맞았지? 암기 완료!"라고 해버립니다.  
> 훈련 데이터에서는 100점이지만, 새로운 데이터(시험)에서는 0점을 받습니다.

**두 파일을 비교해보세요!** `drop_cols`와 `cat_features` 부분만 다릅니다.

---

### 6️⃣ `06_resnet_evolution` — 딥러닝의 최전선
**핵심 개념**: `Residual Connection`, `Skip Connection`, `Deep Neural Network`

```python
class ResidualBlock(nn.Module):
    def forward(self, x):
        res = x                        # 원본 입력 저장
        x = self.relu(self.bn1(self.fc1(x)))  # 변환 1
        x = self.bn2(self.fc2(x))             # 변환 2
        x = self.relu(x + res)         # 💡 원본을 다시 더해줌!
        return x
```

> 💡 **잔차 연결(Residual Connection)이란?**  
> 신경망을 깊게 쌓으면 정보가 전달되다 사라지는 "기울기 소실" 문제가 생깁니다.  
> `x + res`로 원본 정보의 우회도로를 만들어, 아무리 깊어도 정보가 끊기지 않게 합니다.  
> 이 기술은 **AlphaGo, GPT, 이미지 인식(ResNet)** 등 현대 AI의 핵심 뼈대입니다.

---

## 📈 점수 변화 히스토리

| 버전 | 주요 기법 | 점수 | 변화 |
|------|-----------|------|------|
| V10 | LightGBM 단일 모델 | ~750 | 베이스라인 |
| V31 | 피처 엔지니어링 + TTA | ~970 | +220 📈 |
| V51 | CatBoost+MLP 10-Seed 앙상블 | ~980 | +10 📈 |
| V64 | Platt Scaling (A=1.24) | 1,001 | +21 📈 |
| V72 | pitcher_id 추가 (과적합) | 544 | -457 📉💀 |
| V73 | ID 제거 (과적합 해결) | 937 | +393 📈 |
| V74 | A=1.20 최적화 | **1,005** | +4 📈 |
| V75 | ResNet + TTA | 실험 중 | — |

---

## 🛠️ 기술 스택

- **언어**: Python 3.10+
- **ML 프레임워크**: CatBoost, LightGBM, scikit-learn
- **딥러닝**: PyTorch
- **데이터 처리**: pandas, numpy
- **평가**: Brier Score (sklearn.metrics)

---

## 💬 공부 팁

1. **처음에는 `01_baseline`의 코드 흐름만 따라가세요** — 데이터 로드 → 학습 → 예측
2. **`add_features()` 함수를 꼼꼼히 읽어보세요** — 이것만 이해해도 피처 엔지니어링의 50%
3. **V72 vs V73 파일을 직접 비교(diff)해보세요** — 과적합의 무서움을 체감할 수 있습니다
4. **코드의 특정 줄이 이해 안 되면, AI에게 물어보세요!** — "V51 코드의 78번째 줄이 뭐야?"

---

## 📜 라이선스

이 프로젝트는 학습 목적으로 공개되었습니다.
