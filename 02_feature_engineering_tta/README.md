# 02. Feature Engineering + TTA — 도메인 지식의 힘

## 📁 파일 설명
- `train_model_v31.py` — 30개+ 파생변수 생성 + CatBoost+XGBoost+MLP 앙상블 훈련
- `script_v31_inference.py` — TTA(Test-Time Augmentation) 적용 추론

## 🎯 이 폴더에서 배울 것
1. **피처 엔지니어링**: 원본 데이터를 가공해서 AI에게 힌트를 주는 기술
2. **TTA**: 테스트 데이터를 여러 각도로 보게 만들어 예측 안정성을 높이는 기법

## 💡 핵심 코드 해설

### 피처 엔지니어링 (add_features 함수)
```python
# 투수 피로도: 던진 공 수 × 이닝 → 후반 이닝에 많은 공을 던졌으면 피로
df['pitcher_fatigue'] = df['asof_pitcher_n'] * df['inning']

# 위기 상황 압박감: 점수차를 이닝으로 나눔 → 후반에 점수차가 크면 부담
df['pressure_index'] = df['score_diff_pitcher_team'] / (df['inning'] + 1)

# 풀카운트: 3볼 2스트라이크 → 투수/타자 모두 긴장하는 상황
df['is_full_count'] = ((df['balls_before'] == 3) & (df['strikes_before'] == 2)).astype(int)

# 볼-스트라이크 비율: 볼을 많이 던지는 투수 = 제구력 불안정
df['pitcher_ball_strike_ratio'] = df['asof_pitcher_ball_rate'] / (df['asof_pitcher_strike_rate'] + 0.001)
```

### TTA (Test-Time Augmentation)
```python
# 원본 데이터 + 5가지 가상 시뮬레이션을 만들어 예측값의 평균을 냄
variants = [original, score_diff+1, score_diff-1, inning+1, outs+1, runners+1]
final_prediction = mean([model.predict(v) for v in variants])
# → 한 가지 상황만 보고 섣부른 판단을 하는 것을 방지!
```

## 📈 성능 변화
- Before (V10): ~750점
- After (V31): ~970점 (**+220점!**)
- 주요 원인: 야구 도메인 지식을 숫자로 변환하여 AI에게 제공
