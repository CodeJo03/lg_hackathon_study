import os
import pickle
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from catboost import CatBoostClassifier

class BaseballMLP(nn.Module):
    def __init__(self, num_cont, cat_dims):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(n, d) for n, d in cat_dims])
        total_embed_dim = sum(d for n, d in cat_dims)
        
        self.fc1 = nn.Linear(num_cont + total_embed_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.out = nn.Linear(128, 1)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x_cont, x_cat):
        embeds = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_cat_emb = torch.cat(embeds, dim=1) if len(embeds) > 0 else torch.zeros((x_cont.size(0), 0), device=x_cont.device)
        x = torch.cat([x_cont, x_cat_emb], dim=1)
        
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        return self.out(x)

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
        fb = df['asof_pitcher_fastball_rate'].clip(eps, 1 - eps)
        br = df['asof_pitcher_breaking_rate'].clip(eps, 1 - eps)
        os_r = df['asof_pitcher_offspeed_rate'].clip(eps, 1 - eps)
        df['pitch_mix_entropy'] = -(fb * np.log(fb) + br * np.log(br) + os_r * np.log(os_r))

    df['total_runners_pressure'] = df['num_runners_on'] * df['li']
    df['early_game'] = (df['inning'] <= 3).astype(int)
    df['late_game'] = (df['inning'] >= 7).astype(int)

    df['pitcher_exp_level'] = pd.cut(df['asof_pitcher_n'], bins=[-1, 0, 50, 200, 1000, 99999], labels=[0, 1, 2, 3, 4]).astype(float).fillna(0).astype(int)
    df['batter_exp_level'] = pd.cut(df['asof_batter_n'], bins=[-1, 0, 50, 200, 1000, 99999], labels=[0, 1, 2, 3, 4]).astype(float).fillna(0).astype(int)

    df['count_li_interaction'] = df['count_state'] * df['li']
    df['pressure_outs_interaction'] = df['score_diff_pitcher_team'] * (df['outs_before'] + 1)
    df['fatigue_pressure_ratio'] = df['pitcher_fatigue'] / (df['total_runners_pressure'] + 1)

    return df

def find_model_dir():
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model'),
        os.path.join(os.getcwd(), 'model'),
        '/app/model',
        './model',
    ]
    import sys
    if sys.argv:
        candidates.append(os.path.join(os.path.dirname(sys.argv[0]), 'model'))

    check_file = 'ensemble_info_v51.pkl'
    for cand in candidates:
        if cand and os.path.isdir(cand) and os.path.isfile(os.path.join(cand, check_file)):
            return cand

    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model')

def main():
    print("Loading test data...")
    try:
        df_raw = pd.read_csv("data/test.csv")
    except FileNotFoundError:
        df_raw = pd.read_csv("../data/test.csv")
        
    row_ids = df_raw['row_id'].values
    
    print("Feature engineering...")
    df = add_features(df_raw.copy())
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(script_dir, "model")
    
    check_file = 'ensemble_info_v51.pkl'
    if not os.path.exists(os.path.join(model_dir, check_file)):
        model_dir = "model"
        
    with open(os.path.join(model_dir, "ensemble_info_v51.pkl"), "rb") as f:
        info = pickle.load(f)
        
    print("Reading data...")
    try:
        df_raw = pd.read_csv("data/test.csv")
    except:
        df_raw = pd.read_csv("test.csv")
        
    variants = []
    variants.append(df_raw.copy())
    
    v1 = df_raw.copy()
    v1['score_diff_pitcher_team'] += 1
    variants.append(v1)
    
    v2 = df_raw.copy()
    v2['score_diff_pitcher_team'] -= 1
    variants.append(v2)
    
    v3 = df_raw.copy()
    v3['inning'] += 1
    variants.append(v3)
    
    v4 = df_raw.copy()
    v4['outs_before'] = v4['outs_before'].apply(lambda x: min(2, x + 1))
    variants.append(v4)
    
    v5 = df_raw.copy()
    v5['num_runners_on'] = v5['num_runners_on'].apply(lambda x: min(3, x + 1))
    variants.append(v5)

    all_preds = []
    print(f"Predicting with {len(variants)} TTA variants...")
    
    device = torch.device('cpu')
    
    for v_idx, df_var in enumerate(variants):
        print(f"Processing TTA variant {v_idx}...")
        df = add_features(df_var)
        
        row_ids = df["row_id"].values
        drop_cols = ["row_id", "pitcher_id", "batter_id"]
        X = df.drop(columns=[c for c in drop_cols if c in df.columns])
        
        for col in info['features']:
            if col not in X.columns:
                X[col] = 0
                
        for col in info['features']:
            if X[col].isna().any():
                X[col] = X[col].fillna(info['train_means'].get(col, 0))
                
        X = X[info['features']]
        
        X_encoded = X.copy()
        for col in info['cat_features']:
            le = info['label_encoders'][col]
            X_encoded[col] = X_encoded[col].astype(str)
            classes = list(le.classes_)
            X_encoded[col] = X_encoded[col].apply(lambda x: x if x in classes else classes[0])
            X_encoded[col] = le.transform(X_encoded[col])
            
        X_scaled = X_encoded.copy()
        X_scaled[info['cont_features']] = info['scaler'].transform(X_encoded[info['cont_features']].values)
        
        X_cont_t = torch.tensor(X_scaled[info['cont_features']].values, dtype=torch.float32)
        X_cat_t = torch.tensor(X_scaled[info['cat_features']].values, dtype=torch.long)
        
        cat_dims = [(len(info['label_encoders'][c].classes_), min(50, (len(info['label_encoders'][c].classes_)+1)//2)) for c in info['cat_features']]
        
        cb_preds = np.zeros(len(X))
        mlp_preds = np.zeros(len(X))
        
        for seed in info['seeds']:
            cb = CatBoostClassifier()
            cb.load_model(os.path.join(model_dir, f"cb_s{seed}.cbm"))
            cb_preds += cb.predict_proba(X_encoded)[:, 1]
            
            mlp = BaseballMLP(len(info['cont_features']), cat_dims).to(device)
            mlp.load_state_dict(torch.load(os.path.join(model_dir, f"mlp_s{seed}.pt"), map_location=device))
            mlp.eval()
            with torch.no_grad():
                out = mlp(X_cont_t, X_cat_t)
                probs = torch.sigmoid(out).numpy().flatten()
                mlp_preds += probs
                
        cb_preds /= len(info['seeds'])
        mlp_preds /= len(info['seeds'])
        
        eps = 1e-7
        cb_p = np.clip(cb_preds, eps, 1 - eps)
        mlp_p = np.clip(mlp_preds, eps, 1 - eps)
        
        cb_logit = np.log(cb_p / (1 - cb_p))
        mlp_logit = np.log(mlp_p / (1 - mlp_p))
        
        blended_logit = 0.85 * cb_logit + 0.15 * mlp_logit
        all_preds.append(blended_logit)
        
    final_blended_logit = np.mean(all_preds, axis=0)
    
    calibrated_logit = 1.20 * final_blended_logit - 0.02257167
    final_preds = 1 / (1 + np.exp(-calibrated_logit))
    res = pd.DataFrame({
        "row_id": row_ids,
        "control_success": final_preds
    })
    
    try:
        res.to_csv("submission.csv", index=False)
        print("Saved to submission.csv (CWD)")
    except:
        pass

    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        res.to_csv(os.path.join(script_dir, "submission.csv"), index=False)
        print(f"Saved to {os.path.join(script_dir, 'submission.csv')}")
    except:
        pass

    try:
        os.makedirs("output", exist_ok=True)
        res.to_csv("output/submission.csv", index=False)
        print("Saved to output/submission.csv")
    except:
        pass

    try:
        if script_dir:
            out_dir = os.path.join(script_dir, "output")
            os.makedirs(out_dir, exist_ok=True)
            res.to_csv(os.path.join(out_dir, "submission.csv"), index=False)
            print(f"Saved to {os.path.join(out_dir, 'submission.csv')}")
    except:
        pass

if __name__ == '__main__':
    main()
