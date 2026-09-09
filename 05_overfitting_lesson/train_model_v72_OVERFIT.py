import os
import pickle
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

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

class BaseballMLP(nn.Module):
    def __init__(self, num_cont, cat_dims):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(n, d) for n, d in cat_dims])
        total_embed_dim = sum(d for n, d in cat_dims)
        
        self.fc1 = nn.Linear(num_cont + total_embed_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.dropout1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.dropout2 = nn.Dropout(0.2)
        self.fc3 = nn.Linear(128, 64)
        self.bn3 = nn.BatchNorm1d(64)
        self.dropout3 = nn.Dropout(0.1)
        self.out = nn.Linear(64, 1)

    def forward(self, cont_x, cat_x):
        x = [emb(cat_x[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(x, dim=1)
        x = torch.cat([cont_x, x], dim=1)
        
        x = torch.relu(self.bn1(self.fc1(x)))
        x = self.dropout1(x)
        x = torch.relu(self.bn2(self.fc2(x)))
        x = self.dropout2(x)
        x = torch.relu(self.bn3(self.fc3(x)))
        x = self.dropout3(x)
        
        return self.out(x)

def train_mlp_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for cont_x, cat_x, labels in loader:
        cont_x, cat_x, labels = cont_x.to(device), cat_x.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(cont_x, cat_x).squeeze()
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * cont_x.size(0)
    return total_loss / len(loader.dataset)

def val_mlp_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    preds = []
    with torch.no_grad():
        for cont_x, cat_x, labels in loader:
            cont_x, cat_x, labels = cont_x.to(device), cat_x.to(device), labels.to(device)
            out = model(cont_x, cat_x).squeeze()
            loss = criterion(out, labels)
            total_loss += loss.item() * cont_x.size(0)
            probs = torch.sigmoid(out)
            preds.extend(probs.cpu().numpy())
    return total_loss / len(loader.dataset), np.array(preds)

def get_platt_scaler(y_true, y_prob):
    eps = 1e-7
    y_prob = np.clip(y_prob, eps, 1 - eps)
    logit = np.log(y_prob / (1 - y_prob))
    
    def loss_func(params):
        A, B = params
        calibrated_prob = 1 / (1 + np.exp(-(A * logit + B)))
        return np.mean((y_true - calibrated_prob)**2)
    
    res = minimize(loss_func, x0=[1.0, 0.0], method='L-BFGS-B')
    return res.x

def main():
    print("Loading data...")
    df_train = pd.read_csv('data/train.csv')
    df_train = add_features(df_train)
    
    drop_cols = ['row_id', 'control_success']
    features = [c for c in df_train.columns if c not in drop_cols]
    cat_features = ['pitcher_id', 'batter_id', 'top_bottom', 'game_type', 'base_state', 'pitcher_hand', 'batter_hand', 'pitcher_team_id', 'batter_team_id', 'count_state', 'platoon_split']
    cont_features = [c for c in features if c not in cat_features]
    
    y = df_train['control_success'].values
    y_float = y.astype(np.float32)
    
    # 1. Processing for Trees (CatBoost/LightGBM)
    X_tree = df_train[features].copy()
    for col in cat_features:
        X_tree[col] = X_tree[col].fillna(-999).astype(str)
        
    train_means = X_tree[cont_features].mean().to_dict()
    X_tree[cont_features] = X_tree[cont_features].fillna(X_tree[cont_features].mean())
    
    X_lgb = X_tree.copy()
    for col in cat_features:
        X_lgb[col] = X_lgb[col].astype('category')
        
    # 2. Processing for PyTorch MLP
    label_encoders = {}
    X_mlp_cat = df_train[cat_features].copy()
    for col in cat_features:
        X_mlp_cat[col] = X_mlp_cat[col].fillna(-999).astype(str)
        unique_vals = list(X_mlp_cat[col].unique())
        if 'UNSEEN' not in unique_vals:
            unique_vals.insert(0, 'UNSEEN')
        mapping = {val: i for i, val in enumerate(unique_vals)}
        label_encoders[col] = mapping
        X_mlp_cat[col] = X_mlp_cat[col].map(mapping)
        
    cat_dims = [(len(label_encoders[c]), min(50, (len(label_encoders[c]) + 1) // 2)) for c in cat_features]
    
    scaler = StandardScaler()
    X_mlp_cont = scaler.fit_transform(X_tree[cont_features].values)
    X_mlp_cat_vals = X_mlp_cat.values
    
    model_dir = 'submit_v72/model'
    os.makedirs(model_dir, exist_ok=True)
    
    info = {
        'features': features,
        'cat_features': cat_features,
        'cont_features': cont_features,
        'train_means': train_means,
        'label_encoders': label_encoders,
        'cat_dims': cat_dims,
        'scaler': scaler
    }
    with open(f'{model_dir}/info.pkl', 'wb') as f:
        pickle.dump(info, f)
        
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    cb_oof = np.zeros(len(df_train))
    lgb_oof = np.zeros(len(df_train))
    mlp_oof = np.zeros(len(df_train))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_tree)):
        print(f"\\n--- Fold {fold+1} ---")
        y_tr, y_va = y[train_idx], y[val_idx]
        
        # 1. CatBoostClassifier
        print("Training CatBoostClassifier...")
        X_tr_cb, X_va_cb = X_tree.iloc[train_idx], X_tree.iloc[val_idx]
        cb = CatBoostClassifier(
            iterations=1500,
            learning_rate=0.03,
            depth=6,
            loss_function='Logloss',
            eval_metric='Logloss',
            random_seed=42+fold,
            task_type='GPU' if os.environ.get('CUDA_VISIBLE_DEVICES', None) else 'CPU',
            thread_count=-1
        )
        cb.fit(X_tr_cb, y_tr, eval_set=(X_va_cb, y_va), cat_features=cat_features, early_stopping_rounds=50, verbose=100)
        cb.save_model(f'{model_dir}/cb_fold{fold}.cbm')
        cb_oof[val_idx] = cb.predict_proba(X_va_cb)[:, 1]
        
        # 2. LGBMClassifier
        print("Training LGBMClassifier...")
        X_tr_lgb, X_va_lgb = X_lgb.iloc[train_idx], X_lgb.iloc[val_idx]
        lgb_model = LGBMClassifier(
            n_estimators=1500,
            learning_rate=0.03,
            max_depth=6,
            num_leaves=31,
            objective='binary',
            random_state=42+fold,
            n_jobs=-1
        )
        lgb_model.fit(X_tr_lgb, y_tr, eval_set=[(X_va_lgb, y_va)], categorical_feature=cat_features, callbacks=[])
        with open(f'{model_dir}/lgb_fold{fold}.pkl', 'wb') as f:
            pickle.dump(lgb_model, f)
        lgb_oof[val_idx] = lgb_model.predict_proba(X_va_lgb)[:, 1]
        
        # 3. BaseballMLP
        print("Training PyTorch MLP...")
        train_cont, val_cont = X_mlp_cont[train_idx], X_mlp_cont[val_idx]
        train_cat, val_cat = X_mlp_cat_vals[train_idx], X_mlp_cat_vals[val_idx]
        train_y_f, val_y_f = y_float[train_idx], y_float[val_idx]
        
        train_loader = DataLoader(TensorDataset(torch.tensor(train_cont, dtype=torch.float32), 
                                                torch.tensor(train_cat, dtype=torch.long), 
                                                torch.tensor(train_y_f, dtype=torch.float32)), 
                                  batch_size=8192, shuffle=True)
        val_loader = DataLoader(TensorDataset(torch.tensor(val_cont, dtype=torch.float32), 
                                              torch.tensor(val_cat, dtype=torch.long), 
                                              torch.tensor(val_y_f, dtype=torch.float32)), 
                                batch_size=8192, shuffle=False)
        
        mlp = BaseballMLP(len(cont_features), cat_dims).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
        
        best_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(30):
            train_loss = train_mlp_epoch(mlp, train_loader, criterion, optimizer, device)
            val_loss, preds = val_mlp_epoch(mlp, val_loader, criterion, device)
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save(mlp.state_dict(), f"{model_dir}/mlp_fold{fold}.pt")
                mlp_oof[val_idx] = preds
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= 5:
                    break
                    
    # Blending & Calibration (Platt Scaling directly to minimize Brier Score)
    print("\\nOptimizing Platt Scaling weights on OOF...")
    blended_oof = (cb_oof * 0.45) + (lgb_oof * 0.45) + (mlp_oof * 0.10)
    
    A, B = get_platt_scaler(y, blended_oof)
    print(f"Platt Scaling parameters: A = {A:.5f}, B = {B:.5f}")
    
    info['platt_A'] = A
    info['platt_B'] = B
    info['blend_weights'] = {'cb': 0.45, 'lgb': 0.45, 'mlp': 0.10}
    
    with open(f'{model_dir}/info.pkl', 'wb') as f:
        pickle.dump(info, f)
        
    eps = 1e-7
    clipped_oof = np.clip(blended_oof, eps, 1 - eps)
    logit = np.log(clipped_oof / (1 - clipped_oof))
    calibrated_oof = 1 / (1 + np.exp(-(A * logit + B)))
    
    print(f"Raw Blend OOF Brier Score (MSE): {np.mean((blended_oof - y)**2):.6f}")
    print(f"Calibrated OOF Brier Score (MSE): {np.mean((calibrated_oof - y)**2):.6f}")

if __name__ == '__main__':
    main()
