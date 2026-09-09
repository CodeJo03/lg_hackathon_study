import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
import lightgbm as lgb
from catboost import CatBoostClassifier
import xgboost as xgb
import pickle
import os
import datetime
import warnings
warnings.filterwarnings('ignore')

VERSION = 'v31'
PROGRESS_FILE = f'{VERSION}_progress.txt'

def write_progress(msg):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(PROGRESS_FILE, 'a') as f:
        f.write(line + '\n')

def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))

def add_features(df):
    df['count_state'] = df['balls_before'] * 4 + df['strikes_before']
    df['platoon_split'] = df['pitcher_hand'].astype(int) * 10 + df['batter_hand'].astype(int)
    
    df['pitcher_fatigue'] = df['asof_pitcher_n'] * df['inning']
    df['pressure_index'] = df['score_diff_pitcher_team'] / (df['inning'].fillna(1) + 1)
    df['high_leverage'] = (df['li'] > 1.5).astype(int)
    
    df['is_full_count'] = ((df['balls_before'] == 3) & (df['strikes_before'] == 2)).astype(int)
    df['is_pitcher_ahead'] = (df['strikes_before'] > df['balls_before']).astype(int)
    df['is_batter_ahead'] = (df['balls_before'] > df['strikes_before']).astype(int)
    df['walk_danger'] = (df['balls_before'] == 3).astype(int)
    df['strikeout_chance'] = (df['strikes_before'] == 2).astype(int)
    
    df['inning_phase'] = np.searchsorted([3, 6, 9], df['inning'].fillna(1).values, side='right')
    
    df['pitcher_batter_exp_ratio'] = df['asof_pitcher_n'] / (df['asof_batter_n'] + 1)
    df['score_inning_pressure'] = df['score_diff_pitcher_team'] * df['inning']
    
    if 'asof_pitcher_success_rate' in df.columns and 'asof_batter_success_rate' in df.columns:
        df['matchup_intersection'] = df['asof_pitcher_success_rate'] * df['asof_batter_success_rate']
    
    if 'asof_pitcher_prev1_game_success_rate' in df.columns:
        df['pitcher_form_diff_1'] = df['asof_pitcher_prev1_game_success_rate'] - df['asof_pitcher_success_rate']
        df['pitcher_form_diff_3'] = df['asof_pitcher_prev3_game_success_rate'] - df['asof_pitcher_success_rate']
        df['pitcher_form_diff_5'] = df['asof_pitcher_prev5_game_success_rate'] - df['asof_pitcher_success_rate']
        if 'asof_pitcher_prev5_game_success_rate' in df.columns:
            df['pitcher_form_trend'] = df['asof_pitcher_prev1_game_success_rate'] - df['asof_pitcher_prev5_game_success_rate']
    
    df['pitcher_is_cold'] = (df['asof_pitcher_success_rate'].isna()).astype(int)
    df['batter_is_cold'] = (df['asof_batter_success_rate'].isna()).astype(int)
    df['both_cold'] = df['pitcher_is_cold'] * df['batter_is_cold']
    
    if 'asof_pitcher_ball_rate' in df.columns:
        df['pitcher_ball_strike_ratio'] = df['asof_pitcher_ball_rate'] / (df['asof_pitcher_strike_rate'] + 0.001)
    if 'asof_pitcher_success_rate' in df.columns and 'asof_pitcher_reverse_rate' in df.columns:
        df['pitcher_success_vs_reverse'] = df['asof_pitcher_success_rate'] - df['asof_pitcher_reverse_rate']
    
    if 'asof_batter_middle_rate' in df.columns:
        df['batter_discipline'] = 1 - df['asof_batter_middle_rate']
    
    if 'asof_pitcher_fastball_rate' in df.columns:
        eps = 0.001
        fb = df['asof_pitcher_fastball_rate'].clip(eps, 1-eps)
        br = df['asof_pitcher_breaking_rate'].clip(eps, 1-eps)
        os_r = df['asof_pitcher_offspeed_rate'].clip(eps, 1-eps)
        df['pitch_mix_entropy'] = -(fb*np.log(fb) + br*np.log(br) + os_r*np.log(os_r))
    
    df['total_runners_pressure'] = df['num_runners_on'] * df['li']
    df['early_game'] = (df['inning'] <= 3).astype(int)
    df['late_game'] = (df['inning'] >= 7).astype(int)
    
    df['pitcher_exp_level'] = pd.cut(df['asof_pitcher_n'], bins=[-1,0,50,200,1000,99999], labels=[0,1,2,3,4]).astype(int)
    df['batter_exp_level'] = pd.cut(df['asof_batter_n'], bins=[-1,0,50,200,1000,99999], labels=[0,1,2,3,4]).astype(int)
    
    # === NEW ADVANCED INTERACTION FEATURES (v31) ===
    df['count_li_interaction'] = df['count_state'] * df['li']
    df['pressure_outs_interaction'] = df['score_diff_pitcher_team'] * (df['outs_before'] + 1)
    df['fatigue_pressure_ratio'] = df['pitcher_fatigue'] / (df['total_runners_pressure'] + 1)
    
    return df

def main():
    if os.path.exists(PROGRESS_FILE):
        os.remove(PROGRESS_FILE)
    
    write_progress("=" * 60)
    write_progress(f"{VERSION}: LogLoss Objective + 10-Seed Ensemble + Advanced Features")
    write_progress("=" * 60)
    
    write_progress("Loading & Setup...")
    train_df = pd.read_csv('./data/train.csv')
    train_df = train_df.sort_values(by=['season', 'game_month']).reset_index(drop=True)
    train_df = add_features(train_df)
    
    y = train_df['control_success']
    
    drop_cols = ['row_id', 'control_success', 'pitcher_id', 'batter_id']
    X = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])
    
    train_means = X.mean(numeric_only=True)
    X = X.fillna(train_means)
    
    cat_features_list = [
        'top_bottom', 'game_type', 'base_state',
        'pitcher_hand', 'batter_hand', 'pitcher_team_id', 'batter_team_id',
        'count_state', 'platoon_split', 'inning_phase',
        'pitcher_exp_level', 'batter_exp_level'
    ]
    cat_features_list = [c for c in cat_features_list if c in X.columns]
    
    X_encoded = X.copy()
    label_encoders = {}
    for col in cat_features_list:
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
        label_encoders[col] = le
    cb_cat_indices = [X_encoded.columns.get_loc(c) for c in cat_features_list]
    
    X_lgb = X.copy()
    for col in cat_features_list:
        X_lgb[col] = X_lgb[col].astype('category')
    
    tscv = TimeSeriesSplit(n_splits=5)
    folds = list(tscv.split(X))
    
    # HARDCODED BEST HYPERPARAMETERS (from optuna_v30.db search)
    bp_lgb = {'num_leaves': 42, 'max_depth': 4, 'learning_rate': 0.0346, 'min_child_samples': 212, 'n_estimators': 2102, 'reg_alpha': 0.225, 'reg_lambda': 0.0088, 'subsample': 0.828, 'colsample_bytree': 0.751}
    bp_cb = {'iterations': 1540, 'learning_rate': 0.0104, 'depth': 8, 'l2_leaf_reg': 23.98, 'random_strength': 0.706, 'bagging_temperature': 0.902}
    bp_xgb = {'max_depth': 7, 'learning_rate': 0.0083, 'n_estimators': 815, 'min_child_weight': 42, 'subsample': 0.724, 'colsample_bytree': 0.922, 'reg_alpha': 0.158, 'reg_lambda': 9.96}
    
    bp_lgb.update({'objective': 'binary', 'metric': 'binary_logloss', 'boosting_type': 'gbdt', 'verbose': -1, 'n_jobs': 6})
    bp_cb.update({'verbose': 0, 'loss_function': 'Logloss', 'thread_count': 6})
    bp_xgb.update({'objective': 'binary:logistic', 'eval_metric': 'logloss', 'n_jobs': 6})
    
    write_progress("Skipping Optuna. Using pre-optimized hyperparams.")
    
    # ============================================================
    # Multi-Seed 5-Fold CV
    # ============================================================
    SEEDS = [42, 123, 456, 789, 2024, 2025, 2026, 3141, 9999, 12345]
    
    write_progress(f"\n--- Multi-Seed ({len(SEEDS)} seeds) x 5-Fold CV ---")
    
    lgb_oof_avg = np.zeros(len(X))
    cb_oof_avg = np.zeros(len(X))
    xgb_oof_avg = np.zeros(len(X))
    
    all_oof = []
    
    model_dir = f'./submit_{VERSION}/model'
    os.makedirs(model_dir, exist_ok=True)
    
    for seed_idx, seed in enumerate(SEEDS):
        write_progress(f"\n  [SEED {seed_idx+1}/{len(SEEDS)}] seed={seed}")
        
        # update seeds
        lgb_params = bp_lgb.copy()
        lgb_params['random_state'] = seed
        
        cb_params = bp_cb.copy()
        cb_params['random_seed'] = seed
        
        xgb_params = bp_xgb.copy()
        xgb_params['random_state'] = seed
        
        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            write_progress(f"    [FOLD {fold_idx+1}/5] Training...")
            if seed_idx == 0:
                all_oof.extend(va_idx)
                
            X_tr, y_tr = X_encoded.iloc[tr_idx], y.iloc[tr_idx]
            X_va, y_va = X_encoded.iloc[va_idx], y.iloc[va_idx]
            
            # LGB
            X_tr_l = X_lgb.iloc[tr_idx]
            X_va_l = X_lgb.iloc[va_idx]
            m_l = lgb.LGBMClassifier(**lgb_params)
            m_l.fit(X_tr_l, y_tr)
            p_l = m_l.predict_proba(X_va_l)[:,1]
            lgb_oof_avg[va_idx] += p_l / len(SEEDS)
            
            # CB
            m_c = CatBoostClassifier(**cb_params)
            m_c.fit(X_tr, y_tr, cat_features=cb_cat_indices)
            p_c = m_c.predict_proba(X_va)[:,1]
            cb_oof_avg[va_idx] += p_c / len(SEEDS)
            
            # XGB
            m_x = xgb.XGBClassifier(**xgb_params)
            m_x.fit(X_tr, y_tr)
            p_x = m_x.predict_proba(X_va)[:,1]
            xgb_oof_avg[va_idx] += p_x / len(SEEDS)
            
        # Retrain on full data for this seed and save
        write_progress(f"    [SEED {seed}] Final Retrain on Full Data...")
        # LGB
        m_l_full = lgb.LGBMClassifier(**lgb_params)
        m_l_full.fit(X_lgb, y)
        m_l_full.booster_.save_model(os.path.join(model_dir, f'lgbm_s{seed}.txt'))
        
        # CB
        m_c_full = CatBoostClassifier(**cb_params)
        m_c_full.fit(X_encoded, y, cat_features=cb_cat_indices)
        m_c_full.save_model(os.path.join(model_dir, f'cb_s{seed}.cbm'))
        
        # XGB
        m_x_full = xgb.XGBClassifier(**xgb_params)
        m_x_full.fit(X_encoded, y)
        m_x_full.save_model(os.path.join(model_dir, f'xgb_s{seed}.json'))
        
    all_oof = np.unique(all_oof)
    
    l_bs = np.mean((lgb_oof_avg[all_oof] - y.iloc[all_oof].values)**2)
    c_bs = np.mean((cb_oof_avg[all_oof] - y.iloc[all_oof].values)**2)
    x_bs = np.mean((xgb_oof_avg[all_oof] - y.iloc[all_oof].values)**2)
    
    write_progress("\n  Multi-Seed Avg LGB BS: {:.6f}".format(l_bs))
    write_progress("  Multi-Seed Avg CB  BS: {:.6f}".format(c_bs))
    write_progress("  Multi-Seed Avg XGB BS: {:.6f}".format(x_bs))
    
    # Meta Model Blending (Logistic Regression on Logits)
    P_all = np.column_stack([logit(lgb_oof_avg[all_oof]), logit(cb_oof_avg[all_oof]), logit(xgb_oof_avg[all_oof])])
    final_meta = LogisticRegression(C=0.01, random_state=42)
    final_meta.fit(P_all, y.iloc[all_oof].values)
    
    meta_preds = final_meta.predict_proba(P_all)[:,1]
    final_bss = np.mean((meta_preds - y.iloc[all_oof].values)**2)
    
    write_progress(f"\n  >>> FINAL META MODEL BSS: {final_bss:.6f}")
    
    ensemble_info = {
        'meta_model': final_meta,
        'blend_weights': None,
        'is_blend': False,
        'use_calibration': False,
        'cal_type': 'raw',
        'label_encoders': label_encoders,
        'cb_cat_indices': cb_cat_indices,
        'lgb_cat_features': cat_features_list,
        'features': X.columns.tolist(),
        'seeds': SEEDS,
        'uses_brier_obj': False,  # We are using native LogLoss
        'best_bss': final_bss,
    }
    
    with open(os.path.join(model_dir, f'ensemble_info_{VERSION}.pkl'), 'wb') as f:
        pickle.dump(ensemble_info, f)
    with open(os.path.join(model_dir, f'train_means_{VERSION}.pkl'), 'wb') as f:
        pickle.dump(train_means, f)
        
    write_progress(f"\nAll models saved to {model_dir}")
    write_progress("DONE!")

if __name__ == '__main__':
    main()
