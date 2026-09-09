import pandas as pd
import numpy as np
import os
import pickle
import lightgbm as lgb
from catboost import CatBoostClassifier
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

def find_model_dir():
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model'),
        os.path.join(os.getcwd(), 'model'),
        '/app/model', './model'
    ]
    for c in candidates:
        if os.path.exists(c) and os.path.isfile(os.path.join(c, 'ensemble_info_v31.pkl')):
            return c
    return None

def logit(p):
    p = np.clip(p, 1e-7, 1-1e-7)
    return np.log(p/(1-p))

def add_features(df):
    df['count_state'] = df['balls_before'] * 4 + df['strikes_before']
    df['platoon_split'] = df['pitcher_hand'].astype(int) * 10 + df['batter_hand'].astype(int)
    
    df['pitcher_fatigue'] = df['asof_pitcher_n'] * df['inning']
    df['pressure_index'] = df['score_diff_pitcher_team'] / (df['inning'].fillna(1) + 1)
    df['high_leverage'] = (df['li'] > 1.5).astype(int)
    
    df['is_full_count'] = ((df['balls_before']==3) & (df['strikes_before']==2)).astype(int)
    df['is_pitcher_ahead'] = (df['strikes_before'] > df['balls_before']).astype(int)
    df['is_batter_ahead'] = (df['balls_before'] > df['strikes_before']).astype(int)
    df['walk_danger'] = (df['balls_before']==3).astype(int)
    df['strikeout_chance'] = (df['strikes_before']==2).astype(int)
    
    df['inning_phase'] = np.searchsorted([3,6,9], df['inning'].fillna(1).values, side='right')
    
    df['pitcher_batter_exp_ratio'] = df['asof_pitcher_n'] / (df['asof_batter_n']+1)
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
        df['pitcher_ball_strike_ratio'] = df['asof_pitcher_ball_rate'] / (df['asof_pitcher_strike_rate']+0.001)
    if 'asof_pitcher_success_rate' in df.columns and 'asof_pitcher_reverse_rate' in df.columns:
        df['pitcher_success_vs_reverse'] = df['asof_pitcher_success_rate'] - df['asof_pitcher_reverse_rate']
    if 'asof_batter_middle_rate' in df.columns:
        df['batter_discipline'] = 1 - df['asof_batter_middle_rate']
    if 'asof_pitcher_fastball_rate' in df.columns:
        eps = 0.001
        fb = df['asof_pitcher_fastball_rate'].clip(eps,1-eps)
        br = df['asof_pitcher_breaking_rate'].clip(eps,1-eps)
        os_r = df['asof_pitcher_offspeed_rate'].clip(eps,1-eps)
        df['pitch_mix_entropy'] = -(fb*np.log(fb) + br*np.log(br) + os_r*np.log(os_r))
    
    df['total_runners_pressure'] = df['num_runners_on'] * df['li']
    df['early_game'] = (df['inning']<=3).astype(int)
    df['late_game'] = (df['inning']>=7).astype(int)
    
    df['pitcher_exp_level'] = pd.cut(df['asof_pitcher_n'], bins=[-1,0,50,200,1000,99999], labels=[0,1,2,3,4]).astype(int)
    df['batter_exp_level'] = pd.cut(df['asof_batter_n'], bins=[-1,0,50,200,1000,99999], labels=[0,1,2,3,4]).astype(int)
    # === NEW ADVANCED INTERACTION FEATURES (v31) ===
    df['count_li_interaction'] = df['count_state'] * df['li']
    df['pressure_outs_interaction'] = df['score_diff_pitcher_team'] * (df['outs_before'] + 1)
    df['fatigue_pressure_ratio'] = df['pitcher_fatigue'] / (df['total_runners_pressure'] + 1)
    
    return df

def predict_on_df(df_raw, info, train_means, lgb_models, cb_models, xgb_models):
    df = add_features(df_raw.copy())
    
    for col in ['pitcher_id', 'batter_id']:
        if col in df.columns:
            df = df.drop(columns=[col])
            
    for col in df.columns:
        if col in train_means and df[col].isna().any():
            df[col] = df[col].fillna(train_means[col])
            
    features = info['features']
    X = df[features].copy()
    
    # LGB setup
    X_lgb = X.copy()
    for col in info['lgb_cat_features']:
        if col in X_lgb.columns:
            X_lgb[col] = X_lgb[col].astype('category')
            
    # CB & XGB setup
    X_enc = X.copy()
    for col, le in info['label_encoders'].items():
        X_enc[col] = X_enc[col].astype(str)
        known = set(le.classes_)
        X_enc[col] = X_enc[col].apply(lambda x: x if x in known else '<unknown>')
        if '<unknown>' not in le.classes_:
            le.classes_ = np.append(le.classes_, '<unknown>')
        X_enc[col] = le.transform(X_enc[col])
        
    p_lgb_list = []
    p_cb_list = []
    p_xgb_list = []
    
    # 10-Seed Average for each algorithm
    for m in lgb_models:
        raw_p = m.predict(X_lgb)
        p = 1.0 / (1.0 + np.exp(-raw_p)) if info.get('uses_brier_obj', False) else raw_p
        p_lgb_list.append(p)
    
    for m in cb_models:
        p_cb_list.append(m.predict_proba(X_enc)[:,1])
        
    for m in xgb_models:
        if info.get('uses_brier_obj', False):
            raw_p = m.predict(X_enc, output_margin=True)
            p = 1.0 / (1.0 + np.exp(-raw_p))
        else:
            p = m.predict_proba(X_enc)[:,1]
        p_xgb_list.append(p)
        
    p_lgb = np.mean(p_lgb_list, axis=0)
    p_cb = np.mean(p_cb_list, axis=0)
    p_xgb = np.mean(p_xgb_list, axis=0)
    
    # Calibration if needed
    if info.get('use_calibration', False) and info.get('cal_type') == 'iso':
        p_lgb = info['iso_lgb'].predict(p_lgb)
        p_cb = info['iso_cb'].predict(p_cb)
        p_xgb = info['iso_xgb'].predict(p_xgb)
    
    # Meta Model or Blend
    if info.get('is_blend', False):
        w = info['blend_weights']
        return w[0]*p_lgb + w[1]*p_cb + w[2]*p_xgb
    else:
        meta = info['meta_model']
        P = np.column_stack([logit(p_lgb), logit(p_cb), logit(p_xgb)])
        return meta.predict_proba(P)[:,1]

def main():
    MODEL_DIR = find_model_dir()
    if MODEL_DIR is None:
        raise FileNotFoundError(f'MODEL_NOT_FOUND|cwd={os.getcwd()}')
    
    with open(os.path.join(MODEL_DIR, 'ensemble_info_v31.pkl'), 'rb') as f:
        info = pickle.load(f)
    
    with open(os.path.join(MODEL_DIR, 'train_means_v31.pkl'), 'rb') as f:
        train_means = pickle.load(f)
        
    seeds = info.get('seeds', [42])
    
    lgb_models = []
    cb_models = []
    xgb_models = []
    
    for s in seeds:
        # LGB
        bst = lgb.Booster(model_file=os.path.join(MODEL_DIR, f'lgbm_s{s}.txt'))
        lgb_models.append(bst)
        
        # CB
        cb = CatBoostClassifier()
        cb.load_model(os.path.join(MODEL_DIR, f'cb_s{s}.cbm'))
        cb_models.append(cb)
        
        # XGB
        xb = xgb.XGBClassifier()
        xb.load_model(os.path.join(MODEL_DIR, f'xgb_s{s}.json'))
        xgb_models.append(xb)
    
    df_base = pd.read_csv('data/test.csv')
    preds_list = []
    
    # TTA 1: Original
    preds_list.append(predict_on_df(df_base, info, train_means, lgb_models, cb_models, xgb_models))
    
    # TTA 2: Score diff +1
    df2 = df_base.copy()
    if 'score_diff_pitcher_team' in df2.columns: df2['score_diff_pitcher_team'] += 1
    preds_list.append(predict_on_df(df2, info, train_means, lgb_models, cb_models, xgb_models))
    
    # TTA 3: Score diff -1
    df3 = df_base.copy()
    if 'score_diff_pitcher_team' in df3.columns: df3['score_diff_pitcher_team'] -= 1
    preds_list.append(predict_on_df(df3, info, train_means, lgb_models, cb_models, xgb_models))
    
    # TTA 4: Leverage Index + 0.1
    df4 = df_base.copy()
    if 'li' in df4.columns: df4['li'] += 0.1
    preds_list.append(predict_on_df(df4, info, train_means, lgb_models, cb_models, xgb_models))
    
    # TTA 5: Leverage Index - 0.1
    df5 = df_base.copy()
    if 'li' in df5.columns: df5['li'] -= 0.1
    preds_list.append(predict_on_df(df5, info, train_means, lgb_models, cb_models, xgb_models))
    
    # TTA 6: Inning + 1
    df6 = df_base.copy()
    if 'inning' in df6.columns: df6['inning'] += 1
    preds_list.append(predict_on_df(df6, info, train_means, lgb_models, cb_models, xgb_models))
    
    final_preds = np.mean(preds_list, axis=0)
    
    # Note: No custom scaling or thresholding. The Brier objective natively produces well-calibrated extreme probabilities.
    
    sub = pd.read_csv('data/sample_submission.csv')
    sub['control_success'] = final_preds
    os.makedirs('output', exist_ok=True)
    sub.to_csv('output/submission.csv', index=False)

if __name__ == '__main__':
    main()
