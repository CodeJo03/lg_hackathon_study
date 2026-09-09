# 01. Baseline — LightGBM 단일 모델

## 📁 파일 설명
- `train_model_v10.py` — 모델 훈련 코드
- `script_v10.py` — 추론(inference) 코드

## 🎯 이 폴더에서 배울 것
1. **LightGBM**: Microsoft가 만든 트리 기반 머신러닝 라이브러리
2. **기본 ML 파이프라인**: 데이터 로드 → 전처리 → 훈련 → 예측 → 제출

## 💡 핵심 코드 해설

### 하이퍼파라미터 (모델 설정값)
```python
lgb_params = {
    'objective': 'binary',       # 이진 분류 (성공/실패)
    'num_leaves': 31,            # 트리의 잎 개수 (복잡도 조절)
    'learning_rate': 0.015,      # 학습률 (작을수록 신중하게 학습)
    'n_estimators': 1500,        # 트리 개수 (많을수록 정교하지만 느림)
    'min_child_samples': 100,    # 과적합 방지용 최소 샘플 수
}
```

### predict vs predict_proba
```python
# predict(): "성공이다" 또는 "실패다" (0 또는 1)
# predict_proba(): "성공 확률이 73.5%다" (0~1 사이의 실수)
# → Brier Score는 확률의 정확도를 평가하므로 predict_proba()를 써야 함!
probs = model.predict_proba(X_test)[:, 1]  # [:, 1]은 "성공 확률" 열을 선택
```
