import os
import pickle
import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from catboost import CatBoostClassifier
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

warnings.filterwarnings('ignore')

def write_progress(msg):
    print(msg)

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

class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        res = x
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.bn2(self.fc2(x))
        x = self.relu(x + res)
        x = self.dropout(x)
        return x

class BaseballMLP(nn.Module):
    def __init__(self, num_cont, cat_dims):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(n, d) for n, d in cat_dims])
        total_embed_dim = sum(d for n, d in cat_dims)
        
        self.in_proj = nn.Linear(num_cont + total_embed_dim, 256)
        self.in_bn = nn.BatchNorm1d(256)
        
        self.res1 = ResidualBlock(256)
        self.res2 = ResidualBlock(256)
        
        self.out_proj = nn.Linear(256, 128)
        self.out_bn = nn.BatchNorm1d(128)
        self.out = nn.Linear(128, 1)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x_cont, x_cat):
        embeds = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_cat_emb = torch.cat(embeds, dim=1) if len(embeds) > 0 else torch.zeros((x_cont.size(0), 0), device=x_cont.device)
        x = torch.cat([x_cont, x_cat_emb], dim=1)
        
        x = self.relu(self.in_bn(self.in_proj(x)))
        x = self.dropout(x)
        
        x = self.res1(x)
        x = self.res2(x)
        
        x = self.relu(self.out_bn(self.out_proj(x)))
        x = self.dropout(x)
        
        return self.out(x)

def get_sample_weights(seasons):
    # Time-Decay weights: prioritize recent ABS era data
    w_map = {2019: 0.4, 2020: 0.6, 2021: 0.8, 2022: 1.0, 2023: 1.5, 2024: 2.5}
    return np.array([w_map.get(s, 1.0) for s in seasons])

def main():
    os.makedirs("submit_v75/model", exist_ok=True)
    model_dir = "submit_v75/model"
    
    write_progress("Loading and preprocessing data...")
    train_df = pd.read_csv("data/train.csv")
    train_df = train_df.sort_values(by=["season", "game_month"]).reset_index(drop=True)
    
    train_df = add_features(train_df)
    
    y = train_df["control_success"]
    sample_weights = get_sample_weights(train_df["season"].values)
    
    drop_cols = ["row_id", "control_success", "pitcher_id", "batter_id"]
    X = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])
    
    train_means = X.mean(numeric_only=True).to_dict()
    for col in X.columns:
        if X[col].isna().any():
            X[col] = X[col].fillna(train_means.get(col, 0))
            
    cat_features_list = [c for c in ["top_bottom", "game_type", "base_state", "pitcher_hand", "batter_hand", "pitcher_team_id", "batter_team_id", "count_state", "platoon_split"] if c in X.columns]
    
    label_encoders = {}
    X_encoded = X.copy()
    for col in cat_features_list:
        X_encoded[col] = X_encoded[col].astype(str)
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X_encoded[col])
        label_encoders[col] = le
        
    cb_cat_indices = [X_encoded.columns.get_loc(c) for c in cat_features_list]
    
    # Standardize continuous features for MLP
    cont_features = [c for c in X_encoded.columns if c not in cat_features_list]
    scaler = StandardScaler()
    X_scaled = X_encoded.copy()
    X_scaled[cont_features] = scaler.fit_transform(X_encoded[cont_features].values)
    
    info = {
        "features": list(X.columns),
        "cat_features": cat_features_list,
        "label_encoders": label_encoders,
        "train_means": train_means,
        "scaler": scaler,
        "cont_features": cont_features,
        "seeds": [42, 123, 456, 789, 2024, 2025, 2026, 3141, 9999, 12345]
    }
    with open(os.path.join(model_dir, "ensemble_info_v51.pkl"), "wb") as f:
        pickle.dump(info, f)
    
    bp_cb = {"iterations": 1540, "learning_rate": 0.0104, "depth": 8, "l2_leaf_reg": 23.98, "random_strength": 0.706, "bagging_temperature": 0.902}
    bp_cb.update({"verbose": 0, "loss_function": "Logloss", "thread_count": 6})
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    write_progress(f"Using device for MLP: {device}")
    
    cat_dims = [(len(le.classes_), min(50, (len(le.classes_)+1)//2)) for c, le in label_encoders.items()]
    
    for seed in info["seeds"]:
        write_progress(f"\\n=== Training SEED {seed} ===")
        
        # 1. Train CatBoost on FULL Data (Weighted)
        write_progress(f"    [SEED {seed}] Retraining CatBoost on Full Data (Weighted)...")
        bp_cb["random_seed"] = seed
        m_c_full = CatBoostClassifier(**bp_cb)
        m_c_full.fit(X_encoded, y, cat_features=cb_cat_indices, sample_weight=sample_weights)
        m_c_full.save_model(os.path.join(model_dir, f"cb_s{seed}.cbm"))
        
        # 2. Train MLP on FULL Data
        write_progress(f"    [SEED {seed}] Retraining MLP on Full Data...")
        mlp = BaseballMLP(len(cont_features), cat_dims).to(device)
        criterion = nn.BCEWithLogitsLoss(weight=torch.tensor(sample_weights, dtype=torch.float32).to(device).unsqueeze(1))
        optimizer = optim.Adam(mlp.parameters(), lr=0.003)
        
        X_cont_t = torch.tensor(X_scaled[cont_features].values, dtype=torch.float32)
        X_cat_t = torch.tensor(X_scaled[cat_features_list].values, dtype=torch.long)
        y_t = torch.tensor(y.values, dtype=torch.float32).unsqueeze(1)
        
        dataset = TensorDataset(X_cont_t, X_cat_t, y_t, torch.tensor(sample_weights, dtype=torch.float32))
        loader = DataLoader(dataset, batch_size=16384, shuffle=True)
        
        mlp.train()
        for epoch in range(5):
            for bc, bcat, by, bw in loader:
                bc, bcat, by, bw = bc.to(device), bcat.to(device), by.to(device), bw.to(device)
                optimizer.zero_grad()
                out = mlp(bc, bcat)
                
                loss = nn.BCEWithLogitsLoss(reduction='none')(out, by)
                loss = (loss * bw.unsqueeze(1)).mean()
                
                loss.backward()
                optimizer.step()
                
        torch.save(mlp.state_dict(), os.path.join(model_dir, f"mlp_s{seed}.pt"))
        write_progress(f"    [SEED {seed}] MLP Saved!")

if __name__ == "__main__":
    main()
