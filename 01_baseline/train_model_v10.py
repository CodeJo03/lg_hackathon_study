"""
v10: 1000점 돌파 전략 (v7 기반 최적화 + 세이버메트릭스)
- v7의 성공적인 앙상블 및 Target Encoding 복구
- 2차 Cross-Validation (CalibratedClassifierCV) 삭제 (0점 붕괴 원인 차단)
- 야구 세이버메트릭스(플래툰 이점, 카운트 차이 등) 추가
"""
import pandas as pd
import numpy as np
import os
import pickle
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from scipy.optimize import minimize

def add_features(df):
    # v5 & Sabermetrics
    df['count_state'] = df['balls_before'] * 4 + df['strikes_before']
    df['is_full_count'] = ((df['balls_before'] == 3) & (df['strikes_before'] == 2)).astype(int)
    df['is_pitcher_ahead'] = (df['strikes_before'] > df['balls_before']).astype(int)
    df['is_batter_ahead'] = (df['balls_before'] > df['strikes_before']).astype(int)
    df['count_diff'] = df['strikes_before'] - df['balls_before']
    
    df['pitcher_fatigue'] = df['asof_pitcher_n'] * df['inning']
    df['same_hand'] = (df['pitcher_hand'] == df['batter_hand']).astype(int)
    
    df['recent_form_dev_1'] = df['asof_pitcher_prev1_game_success_rate'] - df['asof_pitcher_success_rate']
    df['recent_form_dev_3'] = df['asof_pitcher_prev3_game_success_rate'] - df['asof_pitcher_success_rate']
    df['recent_form_dev_5'] = df['asof_pitcher_prev5_game_success_rate'] - df['asof_pitcher_success_rate']
    
    df['runner_pressure'] = df['runner_on_1b'] * 1 + df['runner_on_2b'] * 2 + df['runner_on_3b'] * 3
    df['score_diff_pitcher_team'] = df['score_diff_home'] # Approximate for train
    df['pressure_index'] = df['score_diff_pitcher_team'] * df['inning']
    
    # v6 features
    df['li_x_inning'] = df['li'] * df['inning']
    df['high_leverage'] = (df['li'] > 1.5).astype(int)
    df['win_exp_diff'] = abs(df['home_win_expectancy'] - df['away_win_expectancy'])
    
    df['pitch_mix_entropy'] = 0.0
    for rate_col in ['asof_pitcher_fastball_rate', 'asof_pitcher_breaking_rate', 'asof_pitcher_offspeed_rate']:
        p = df[rate_col].clip(lower=1e-10)
        df['pitch_mix_entropy'] -= p * np.log2(p)
        
    df['control_stability'] = df['asof_pitcher_success_rate'] - df['asof_pitcher_reverse_rate']
    df['pitcher_experience_log'] = np.log1p(df['asof_pitcher_n'])
    df['batter_experience_log'] = np.log1p(df['asof_batter_n'])
    df['walk_danger'] = (df['balls_before'] == 3).astype(int)
    df['strikeout_chance'] = (df['strikes_before'] == 2).astype(int)
    df['pitcher_vs_batter_rate'] = df['asof_pitcher_success_rate'] - df['asof_batter_success_rate']
    df['inning_phase'] = np.searchsorted([3, 6, 9], df['inning'].fillna(1).values, side='right')
    df['form_trend'] = df['recent_form_dev_1'] - df['recent_form_dev_5']
    df['middle_dev_1'] = df['asof_pitcher_prev1_game_middle_rate'] - df['asof_pitcher_middle_rate']
    df['middle_dev_3'] = df['asof_pitcher_prev3_game_middle_rate'] - df['asof_pitcher_middle_rate']
    df['fatigue_level'] = np.searchsorted([20, 50, 80, 120], df['asof_pitcher_n'].fillna(0).values, side='right')
    return df

def fill_cold_start(df):
    asof_cols = [c for c in df.columns if c.startswith('asof_') and df[c].dtype == 'float64']
    for col in asof_cols:
        df[col] = df[col].fillna(df[col].mean())
    for col in df.columns:
        if df[col].dtype == 'float64' and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mean())
    return df

def target_encode_oof(X, y, col_pairs, skf, global_mean, smoothing=50):
    te_features = {}
    for cols in col_pairs:
        col_name = 'te_' + '_'.join([str(c) for c in cols])
        te_features[col_name] = np.full(len(X), global_mean)
        for train_idx, val_idx in skf.split(X, y):
            fold_train = X.iloc[train_idx]
            fold_y = y.iloc[train_idx]
            temp = fold_train[cols].copy()
            temp['_target'] = fold_y.values
            temp['_count'] = 1
            agg = temp.groupby(cols, observed=True).agg({'_target': 'sum', '_count': 'sum'}).reset_index()
            agg['_te'] = (agg['_target'] + global_mean * smoothing) / (agg['_count'] + smoothing)
            val_data = X.iloc[val_idx][cols].copy()
            val_merged = val_data.merge(agg[cols + ['_te']], on=cols, how='left')
            te_features[col_name][val_idx] = val_merged['_te'].fillna(global_mean).values
    return te_features

def main():
    print("=" * 60)
    print("v10: 1000+ BSS Target (v7 Target Encoding + Sabermetrics)")
    print("=" * 60)

    train_df = pd.read_csv('./data/train.csv')
    train_df = add_features(train_df)
    train_df = fill_cold_start(train_df)

    target_col = 'control_success'
    y = train_df[target_col]
    X = train_df.drop(columns=['row_id', target_col])

    # Target Encoding pairs (Crucial for predictive power)
    te_col_pairs = [
        ['pitcher_id', 'batter_hand'],
        ['pitcher_team_id', 'batter_team_id'],
        ['pitcher_id', 'count_state'],
        ['batter_id', 'pitcher_hand'],
        ['pitcher_id', 'inning_phase'],
    ]
    global_mean = y.mean()

    lgb_cat_features = [
        'top_bottom', 'game_type', 'base_state',
        'pitcher_id', 'batter_id', 'pitcher_hand',
        'batter_hand', 'pitcher_team_id', 'batter_team_id',
        'count_state', 'inning_phase', 'fatigue_level'
    ]
    lgb_cat_features = [col for col in lgb_cat_features if col in X.columns]

    print("StratifiedKFold 5-Fold CV...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for col in lgb_cat_features:
        X[col] = X[col].astype('category')

    te_features = target_encode_oof(X, y, te_col_pairs, skf, global_mean, smoothing=50)
    for col_name, values in te_features.items():
        X[col_name] = values

    features = X.columns.tolist()

    # Label Encode for CatBoost/XGBoost
    label_encoders = {}
    X_encoded = X.copy()
    cb_cat_indices = []

    for i, col in enumerate(features):
        if X_encoded[col].dtype.name == 'category':
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
            label_encoders[col] = le
            cb_cat_indices.append(i)

    # ============================================================
    # MODEL 1: LightGBM
    # ============================================================
    print("\n--- [MODEL 1] LightGBM ---", flush=True)
    lgb_params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'num_leaves': 142,
        'max_depth': 9,
        'learning_rate': 0.02, # Slightly faster than v7 for speed, retaining power
        'min_child_samples': 100,
        'colsample_bytree': 0.6,
        'subsample': 0.9,
        'n_estimators': 1500,
        'random_state': 42,
        'verbose': -1,
        'n_jobs': 4,
    }

    lgb_oof = np.zeros(len(X))
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(
            X.iloc[train_idx], y.iloc[train_idx],
            eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
            callbacks=[lgb.early_stopping(100)],
            categorical_feature=lgb_cat_features,
        )
        lgb_oof[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
    
    lgb_bs = np.mean((lgb_oof - y.values) ** 2)
    print(f"  LightGBM OOF BS: {lgb_bs:.6f}")

    # ============================================================
    # MODEL 2: CatBoost (REMOVED due to CPU bottleneck)
    # ============================================================
    cb_oof = np.zeros(len(X_encoded))
    cb_bs = 0.25

    # ============================================================
    # MODEL 3: XGBoost
    # ============================================================
    print("\n--- [MODEL 3] XGBoost ---", flush=True)
    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'max_depth': 6,
        'learning_rate': 0.04,
        'n_estimators': 800,
        'min_child_weight': 100,
        'subsample': 0.8,
        'colsample_bytree': 0.6,
        'random_state': 42,
        'verbosity': 0,
        'n_jobs': 4,
        'enable_categorical': False,
    }

    xgb_oof = np.zeros(len(X_encoded))
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_encoded, y)):
        xgb_model = xgb.XGBClassifier(**xgb_params)
        xgb_model.fit(
            X_encoded.iloc[train_idx], y.iloc[train_idx],
            eval_set=[(X_encoded.iloc[val_idx], y.iloc[val_idx])],
            verbose=False,
        )
        xgb_oof[val_idx] = xgb_model.predict_proba(X_encoded.iloc[val_idx])[:, 1]

    xgb_bs = np.mean((xgb_oof - y.values) ** 2)
    print(f"  XGBoost OOF BS: {xgb_bs:.6f}")

    # ============================================================
    # ENSEMBLE: Simple Average for Robustness
    # ============================================================
    # Brier score optimization can overfit on OOF. Equal weights is extremely robust.
    print("\nEnsemble...")
    # Just LGBM and XGBoost for extreme speed
    ensemble_oof = (lgb_oof + xgb_oof) / 2.0
    ensemble_oof = np.clip(ensemble_oof, 0.01, 0.99)
    
    ens_bs = np.mean((ensemble_oof - y.values) ** 2)
    ref_brier = y.mean() * (1 - y.mean())
    bss = max(0, 100000 * (1 - ens_bs / ref_brier))
    
    print(f"  Ensemble OOF Brier Score: {ens_bs:.6f}")
    print(f"  Ensemble OOF BSS: {bss:.0f}")

    # === Save final models ===
    print("\nSaving final models...")
    model_dir = './submit_v10/model'
    os.makedirs(model_dir, exist_ok=True)

    print("  Training final LightGBM...")
    lgb_final = lgb.LGBMClassifier(**lgb_params)
    lgb_final.fit(X, y, categorical_feature=lgb_cat_features)
    lgb_final.booster_.save_model(os.path.join(model_dir, 'lgbm_model_v10.txt'))

    print("  Training final XGBoost...")
    xgb_final = xgb.XGBClassifier(**xgb_params)
    xgb_final.fit(X_encoded, y)
    xgb_final.save_model(os.path.join(model_dir, 'xgb_model_v10.json'))

    # TE info
    te_info = {'col_pairs': te_col_pairs, 'global_mean': global_mean, 'smoothing': 50}
    te_agg_tables = {}
    X_no_te = X.drop(columns=[c for c in X.columns if c.startswith('te_')])
    for cols in te_col_pairs:
        col_name = 'te_' + '_'.join([str(c) for c in cols])
        temp = X_no_te[cols].copy()
        temp['_target'] = y.values
        temp['_count'] = 1
        agg = temp.groupby(cols, observed=True).agg({'_target': 'sum', '_count': 'sum'}).reset_index()
        agg['_te'] = (agg['_target'] + global_mean * 50) / (agg['_count'] + 50)
        te_agg_tables[col_name] = agg
    te_info['agg_tables'] = te_agg_tables

    ensemble_info = {
        'weights': {'lgb': 0.5, 'xgb': 0.5},
        'label_encoders': label_encoders,
        'lgb_cat_features': lgb_cat_features,
        'features': features,
    }

    with open(os.path.join(model_dir, 'te_info_v10.pkl'), 'wb') as f:
        pickle.dump(te_info, f)
    with open(os.path.join(model_dir, 'ensemble_info_v10.pkl'), 'wb') as f:
        pickle.dump(ensemble_info, f)

    train_means = {}
    for col in X.columns:
        if X[col].dtype == 'float64':
            train_means[col] = float(X[col].mean())
    with open(os.path.join(model_dir, 'train_means_v10.pkl'), 'wb') as f:
        pickle.dump(train_means, f)

    print("All models saved to", model_dir)
    print("DONE!")

if __name__ == '__main__':
    main()
