import pandas as pd
import numpy as np
import os
import sys
import pickle
import warnings
warnings.filterwarnings('ignore')

def find_model_dir():
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model'),
        os.path.join(os.getcwd(), 'model'),
        '/app/model',
        './model',
    ]
    if sys.argv:
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), 'model'))

    check_file = 'ensemble_info_v10.pkl'
    for cand in candidates:
        if cand and os.path.isfile(os.path.join(cand, check_file)):
            return cand

    debug_parts = [f"file={os.path.abspath(__file__)}", f"cwd={os.getcwd()}"]
    for d in ['/app', os.getcwd(), os.path.dirname(os.path.abspath(__file__))]:
        try:
            debug_parts.append(f"ls({d})={os.listdir(d)[:15]}")
        except:
            pass
    raise FileNotFoundError("MODEL_NOT_FOUND|" + "|".join(debug_parts))


MODEL_DIR = None
DATA_DIR = './data/'
TEST_PATH = os.path.join(DATA_DIR, 'test.csv')
SUBMIT_PATH = os.path.join(DATA_DIR, 'sample_submission.csv')
OUTPUT_DIR = './output/'
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'submission.csv')


def add_features(df):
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
    df['score_diff_pitcher_team'] = df['score_diff_home']
    df['pressure_index'] = df['score_diff_pitcher_team'] * df['inning']
    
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

def fill_cold_start(df, train_means):
    asof_cols = [c for c in df.columns if c.startswith('asof_') and df[c].dtype == 'float64']
    for col in asof_cols:
        if col in train_means:
            df[col] = df[col].fillna(train_means[col])
    for col in df.columns:
        if df[col].dtype == 'float64' and df[col].isna().any():
            if col in train_means:
                df[col] = df[col].fillna(train_means[col])
            else:
                df[col] = df[col].fillna(0)
    return df

def apply_target_encoding(X, te_info):
    X_te = X.copy()
    col_pairs = te_info['col_pairs']
    global_mean = te_info['global_mean']
    agg_tables = te_info['agg_tables']
    
    for cols in col_pairs:
        col_name = 'te_' + '_'.join([str(c) for c in cols])
        agg = agg_tables[col_name]
        
        merged = X_te[cols].merge(agg[cols + ['_te']], on=cols, how='left')
        X_te[col_name] = merged['_te'].fillna(global_mean).values
    return X_te

def main():
    global MODEL_DIR
    MODEL_DIR = find_model_dir()
    print(f"MODEL_DIR: {MODEL_DIR}")

    print("1. Loading data...")
    test_df = pd.read_csv(TEST_PATH)
    sample_submission = pd.read_csv(SUBMIT_PATH)

    print("2. Loading model info...")
    with open(os.path.join(MODEL_DIR, 'te_info_v10.pkl'), 'rb') as f:
        te_info = pickle.load(f)
    with open(os.path.join(MODEL_DIR, 'ensemble_info_v10.pkl'), 'rb') as f:
        ensemble_info = pickle.load(f)
    with open(os.path.join(MODEL_DIR, 'train_means_v10.pkl'), 'rb') as f:
        train_means = pickle.load(f)

    weights = ensemble_info['weights']
    label_encoders = ensemble_info['label_encoders']
    lgb_cat_features = ensemble_info['lgb_cat_features']
    features = ensemble_info['features']

    test_df = add_features(test_df)
    test_df = fill_cold_start(test_df, train_means)
    
    # Target Encoding
    X_test = apply_target_encoding(test_df, te_info)

    print("3. Preparing data...")
    X_test = X_test[features].copy()

    X_lgb = X_test.copy()
    for col in lgb_cat_features:
        X_lgb[col] = X_lgb[col].astype('category')

    X_encoded = X_test.copy()
    for col in features:
        if col in label_encoders:
            le = label_encoders[col]
            classes_set = set(le.classes_)
            X_encoded[col] = X_encoded[col].fillna('Unknown').astype(str)
            X_encoded[col] = X_encoded[col].map(lambda s: le.transform([s])[0] if s in classes_set else -1)

    print("4. Inference...")
    import lightgbm as lgb
    lgb_model = lgb.Booster(model_file=os.path.join(MODEL_DIR, 'lgbm_model_v10.txt'))
    p_lgb = lgb_model.predict(X_lgb)

    import xgboost as xgb
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(os.path.join(MODEL_DIR, 'xgb_model_v10.json'))
    p_xgb = xgb_model.predict_proba(X_encoded)[:, 1]

    # Weighted Ensemble
    preds = weights['lgb'] * p_lgb + weights['xgb'] * p_xgb

    # Clip extreme probabilities tightly to avoid BS explosion
    preds = np.clip(preds, 0.01, 0.99)

    print("5. Saving results...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    sample_submission['control_success'] = preds
    sample_submission.to_csv(OUTPUT_FILE, index=False)
    print(f"Done! Results saved to {OUTPUT_FILE}")

if __name__ == '__main__':
    main()
