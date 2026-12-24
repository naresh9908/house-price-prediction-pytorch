# -*- coding: utf-8 -*-
"""
Created on Sun Dec 14 12:41:54 2025

@author: Naresh Bashaboina
"""
import os, math, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

RAW = "/content/realtor-data.zip.csv"
OUT = Path("/content"); OUT.mkdir(parents=True, exist_ok=True)
np.random.seed(42); torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def mape_floor(y_true, y_pred, floor=10_000.0):
    y = np.maximum(np.asarray(y_true, float), floor)
    p = np.maximum(np.asarray(y_pred, float), floor)
    return float(np.mean(np.abs((y - p) / y)) * 100.0)
def smape(y_true, y_pred, eps=1e-9):
    y = np.asarray(y_true, float); p = np.asarray(y_pred, float)
    return float(np.mean(2.0 * np.abs(p - y) / (np.abs(y) + np.abs(p) + eps)) * 100.0)
def median_ape(y_true, y_pred):
    y = np.asarray(y_true, float); p = np.asarray(y_pred, float)
    return float(np.median(np.abs((p - y) / np.maximum(y, 1e-9))) * 100.0)
def emb_dim(n): return int(min(64, max(2, round(n**0.5) + 2)))

print("Loading CSV …")
if not Path(RAW).exists(): raise FileNotFoundError(f"Missing file: {RAW}")
df = pd.read_csv(RAW, low_memory=False)

date_cols = [c for c in ["prev_sold_date","sold_date","listed_date","sale_date","date"] if c in df.columns]
if not date_cols: raise KeyError("No date column found")
df["month"] = pd.to_datetime(df[date_cols[0]], errors="coerce").dt.to_period("M").dt.to_timestamp()

for c in ["price","bed","bath","acre_lot","house_size","zip_code","price_per_sqft"]:
    if c in df.columns: df[c] = pd.to_numeric(df[c], errors="coerce")
df["zip5"] = (df.get("zip_code").astype("Int64").astype(str).str.replace("<NA>","", regex=False)
              .str.extract(r"(\d{3,5})")[0].str.zfill(5))
df["state"] = df.get("state", pd.Series(index=df.index, dtype=object)).astype(str).replace({"nan":np.nan})
df["status"] = df.get("status", pd.Series(index=df.index, dtype=object)).astype(str).replace({"nan":np.nan})
df["price_per_sqft"] = np.where((df.get("house_size", np.nan) > 0) & (df.get("price", np.nan) > 0),
                                df["price"]/df["house_size"], np.nan)

print("Building ZIP×month medians …")
ts = (df.dropna(subset=["zip5","month","price"])
        .groupby(["zip5","month"], as_index=False)["price"].median()
        .rename(columns={"price":"zip_median"})
        .sort_values(["zip5","month"]))
def _roll(g):
    g = g.sort_values("month").copy()
    zm = g["zip_median"]
    g["last_median_1"] = zm.shift(1)
    g["last_median_3"] = zm.shift(1).rolling(3, min_periods=1).mean()
    g["last_median_6"] = zm.shift(1).rolling(6, min_periods=1).mean()
    return g
feat_roll = ts.groupby("zip5", group_keys=False).apply(_roll).reset_index(drop=True)

print("Merging trend features …")
base = (df.merge(feat_roll, on=["zip5","month"], how="left")
          .assign(baseline_price=lambda x: x["last_median_1"]
                  .fillna(x["last_median_3"])
                  .fillna(x["last_median_6"])
                  .fillna(x["zip_median"])))
base = base.dropna(subset=["price","baseline_price","month"]).copy()
base = base[(base["price"] > 0) & (base["baseline_price"] > 0)]

num_cols = [c for c in ["bed","bath","acre_lot","house_size","price_per_sqft","zip_median","last_median_1","last_median_3","last_median_6"] if c in base.columns]
cat_cols = [c for c in ["state","status"] if c in base.columns]
need = num_cols + cat_cols + ["price","baseline_price","month"]
miss = [c for c in need if c not in base.columns]
if miss: raise KeyError(f"Missing columns: {miss}")
dfm = base[need].copy()

months = np.sort(dfm["month"].dropna().unique())
cut = months[int(len(months)*0.85)]
train_mask = dfm["month"] < cut
val_mask = ~train_mask

train_df = dfm.loc[train_mask].reset_index(drop=True)
val_df   = dfm.loc[val_mask].reset_index(drop=True)

for c in num_cols:
    train_df[c] = pd.to_numeric(train_df[c], errors="coerce")
    val_df[c]   = pd.to_numeric(val_df[c], errors="coerce")
num_medians = train_df[num_cols].median(numeric_only=True).to_dict()
for c in num_cols:
    train_df[c] = train_df[c].fillna(num_medians[c])
    val_df[c]   = val_df[c].fillna(num_medians[c])

cat_maps = {}
cat_sizes = {}
for c in cat_cols:
    tr = train_df[c].fillna("UNK").astype(str)
    vocab = ["UNK"] + sorted(tr.dropna().unique().tolist())
    cat_maps[c] = {v:i for i,v in enumerate(vocab)}
    cat_sizes[c] = len(vocab)
for c in cat_cols:
    train_df[c] = train_df[c].fillna("UNK").astype(str).map(lambda x: cat_maps[c].get(x, 0)).astype("int64")
    val_df[c]   = val_df[c].fillna("UNK").astype(str).map(lambda x: cat_maps[c].get(x, 0)).astype("int64")

b_tr = train_df["baseline_price"].to_numpy("float64")
b_va = val_df["baseline_price"].to_numpy("float64")
y_true_tr = train_df["price"].to_numpy("float64")
y_true_va = val_df["price"].to_numpy("float64")
y_tr = (np.log(y_true_tr) - np.log(b_tr)).astype("float32")
y_va = (np.log(y_true_va) - np.log(b_va)).astype("float32")

Xnum_tr = train_df[num_cols].to_numpy("float32")
Xnum_va = val_df[num_cols].to_numpy("float32")
mu = Xnum_tr.mean(axis=0); sigma = Xnum_tr.std(axis=0); sigma[sigma==0] = 1.0
Xnum_tr = (Xnum_tr - mu) / sigma
Xnum_va = (Xnum_va - mu) / sigma

Xcat_tr = [train_df[c].to_numpy("int64") for c in cat_cols]
Xcat_va = [val_df[c].to_numpy("int64") for c in cat_cols]

class PriceDataset(torch.utils.data.Dataset):
    def __init__(self, Xnum, Xcats, y):
        self.Xnum = torch.from_numpy(Xnum)
        self.Xcats = [torch.from_numpy(x) for x in Xcats]
        self.y = torch.from_numpy(y)
    def __len__(self): return self.Xnum.shape[0]
    def __getitem__(self, i): return self.Xnum[i], [x[i] for x in self.Xcats], self.y[i]

ds_tr = PriceDataset(Xnum_tr, Xcat_tr, y_tr)
ds_va = PriceDataset(Xnum_va, Xcat_va, y_va)
dl_tr = DataLoader(ds_tr, batch_size=4096, shuffle=True, num_workers=0, pin_memory=True)
dl_va = DataLoader(ds_va, batch_size=8192, shuffle=False, num_workers=0, pin_memory=True)

class MLPRes(nn.Module):
    def __init__(self, d_num, cat_sizes, emb_drop=0.05):
        super().__init__()
        self.embs = nn.ModuleDict({c: nn.Embedding(cat_sizes[c], emb_dim(cat_sizes[c])) for c in cat_sizes})
        emb_total = sum(emb_dim(cat_sizes[c]) for c in cat_sizes)
        self.drop_emb = nn.Dropout(emb_drop)
        self.net = nn.Sequential(
            nn.Linear(d_num + emb_total, 512), nn.ReLU(), nn.BatchNorm1d(512), nn.Dropout(0.2),
            nn.Linear(512, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.1),
            nn.Linear(128, 1)
        )
        self.cat_order = list(cat_sizes.keys())
    def forward(self, xnum, xcats):
        em = []
        for name, x in zip(self.cat_order, xcats):
            em.append(self.embs[name](x))
        if em:
            em = torch.cat(em, dim=1)
            em = self.drop_emb(em)
            x = torch.cat([xnum, em], dim=1)
        else:
            x = xnum
        return self.net(x).squeeze(1)

model = MLPRes(d_num=Xnum_tr.shape[1], cat_sizes=cat_sizes).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
loss_fn = nn.SmoothL1Loss(beta=0.01)
best, best_state, wait, patience = float("inf"), None, 0, 4

for epoch in range(20):
    model.train()
    for xb_num, xb_cats, yb in dl_tr:
        xb_num, yb = xb_num.to(device), yb.to(device)
        xb_cats = [t.to(device) for t in xb_cats]
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(xb_num, xb_cats), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    vals = []
    with torch.no_grad():
        for xb_num, xb_cats, yb in dl_va:
            xb_num, yb = xb_num.to(device), yb.to(device)
            xb_cats = [t.to(device) for t in xb_cats]
            vals.append(loss_fn(model(xb_num, xb_cats), yb).item())
    v = float(np.mean(vals))
    sched.step()
    print(f"Epoch {epoch+1:02d} | val loss {v:.5f}")
    if v < best:
        best, best_state, wait = v, {k: v.clone() for k, v in model.state_dict().items()}, 0
    else:
        wait += 1
        if wait >= patience: break

model.load_state_dict(best_state)
model.eval()

@torch.inference_mode()
def infer_num_cat(Xnum, Xcats, bs=65536):
    preds = []
    n = Xnum.shape[0]
    for i in range(0, n, bs):
        xb_num = torch.from_numpy(Xnum[i:i+bs]).to(device)
        xb_cats = [torch.from_numpy(x[i:i+bs]).to(device) for x in Xcats]
        preds.append(model(xb_num, xb_cats).cpu().numpy())
    return np.concatenate(preds, axis=0)

yhat_tr = infer_num_cat(Xnum_tr, Xcat_tr)
yhat_va = infer_num_cat(Xnum_va, Xcat_va)
pred_tr = np.exp(np.log(b_tr) + yhat_tr)
pred_va = np.exp(np.log(b_va) + yhat_va)

bl_mae = float(np.mean(np.abs(y_true_va - b_va)))
bl_rmse = math.sqrt(float(np.mean((y_true_va - b_va)**2)))
bl_r2 = float(1.0 - np.sum((y_true_va - b_va)**2) / np.sum((y_true_va - np.mean(y_true_va))**2))
bl_mape = mape_floor(y_true_va, b_va, floor=10_000)
bl_smape = smape(y_true_va, b_va)
bl_medape = median_ape(y_true_va, b_va)

pt_mae = float(np.mean(np.abs(y_true_va - pred_va)))
pt_rmse = math.sqrt(float(np.mean((y_true_va - pred_va)**2)))
pt_r2 = float(1.0 - np.sum((y_true_va - pred_va)**2) / np.sum((y_true_va - np.mean(y_true_va))**2))
pt_mape = mape_floor(y_true_va, pred_va, floor=10_000)
pt_smape = smape(y_true_va, pred_va)
pt_medape = median_ape(y_true_va, pred_va)

pd.DataFrame({"price": y_true_va, "baseline_price": b_va, "pred_price": pred_va}).to_csv(OUT/"val_predictions.csv", index=False)

def perm_importance_pytorch(Xnum_val, Xcat_val, bline, y_true, feat_names_num, n_repeats=2, k_top=40, seed=42, subsample=120_000):
    rng = np.random.default_rng(seed)
    idx = np.arange(Xnum_val.shape[0])
    if len(idx) > subsample: idx = rng.choice(idx, subsample, replace=False)
    Xn0 = Xnum_val[idx].copy()
    Xc0 = [x[idx].copy() for x in Xcat_val]
    y0 = y_true[idx].copy()
    b0 = bline[idx].copy()
    base_resid = infer_num_cat(Xn0, Xc0)
    base_pred = np.exp(np.log(b0) + base_resid)
    base_mae = np.mean(np.abs(base_pred - y0))
    imps = []
    for j in range(Xn0.shape[1]):
        drops = []
        for _ in range(n_repeats):
            Xp = Xn0.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            rp = infer_num_cat(Xp, Xc0)
            pp = np.exp(np.log(b0) + rp)
            drops.append(np.mean(np.abs(pp - y0)) - base_mae)
        imps.append(("num__"+feat_names_num[j], float(np.mean(drops))))
    for c_idx, c_name in enumerate(cat_cols):
        drops = []
        for _ in range(n_repeats):
            Xc = [x.copy() for x in Xc0]
            Xc[c_idx] = rng.permutation(Xc[c_idx])
            rp = infer_num_cat(Xn0, Xc)
            pp = np.exp(np.log(b0) + rp)
            drops.append(np.mean(np.abs(pp - y0)) - base_mae)
        imps.append(("cat__"+c_name, float(np.mean(drops))))
    imp = pd.DataFrame(imps, columns=["feature_name","perm_importance"]).sort_values("perm_importance", ascending=False)
    return imp.head(k_top)

imp = perm_importance_pytorch(Xnum_va, Xcat_va, b_va, y_true_va, num_cols, n_repeats=3, k_top=50)
imp.to_csv(OUT/"feature_importance_pytorch.csv", index=False)

plt.figure(figsize=(6,6))
plt.scatter(y_true_va, pred_va, s=3, alpha=0.3)
m0, m1 = float(np.nanmin(y_true_va)), float(np.nanmax(y_true_va))
plt.plot([m0,m1],[m0,m1])
plt.xlabel("Actual"); plt.ylabel("Predicted"); plt.title("PyTorch Residual: Pred vs Actual")
plt.tight_layout(); plt.savefig(OUT/"pt_fig_pred_vs_actual.png", dpi=160); plt.close()

res = pred_va - y_true_va
plt.figure(figsize=(6,4))
plt.hist(res, bins=100)
plt.title("Residuals (Pred - Actual)")
plt.tight_layout(); plt.savefig(OUT/"pt_fig_residual_hist.png", dpi=160); plt.close()

bins = np.quantile(pred_va, np.linspace(0,1,21))
idx = np.digitize(pred_va, bins, right=True)
cal = pd.DataFrame({"bin": idx, "pred": pred_va, "true": y_true_va}).groupby("bin").mean().reset_index(drop=True)
plt.figure(figsize=(6,6))
plt.plot(cal["pred"], cal["true"])
c0, c1 = float(cal["true"].min()), float(cal["true"].max())
plt.plot([c0,c1],[c0,c1])
plt.xlabel("Mean Pred"); plt.ylabel("Mean Actual"); plt.title("Calibration")
plt.tight_layout(); plt.savefig(OUT/"pt_fig_calibration.png", dpi=160); plt.close()

vm = pd.DataFrame({"month": val_df["month"].to_numpy(),
                   "ae": np.abs(pred_va - y_true_va)})
mae_by_m = vm.groupby("month")["ae"].mean().reset_index()
plt.figure(figsize=(8,4))
plt.plot(mae_by_m["month"], mae_by_m["ae"])
plt.title("Validation MAE by Month")
plt.tight_layout(); plt.savefig(OUT/"pt_fig_mae_by_month.png", dpi=160); plt.close()

dec = pd.qcut(pred_va, 10, duplicates="drop")
mae_by_dec = pd.DataFrame({"decile": dec, "ae": np.abs(pred_va - y_true_va)}).groupby("decile")["ae"].mean().reset_index()
plt.figure(figsize=(7,4))
plt.bar([str(i) for i in range(len(mae_by_dec))], mae_by_dec["ae"])
plt.title("MAE by Predicted Price Decile")
plt.tight_layout(); plt.savefig(OUT/"pt_fig_mae_by_decile.png", dpi=160); plt.close()

cdf_x = np.sort(np.abs(res))
cdf_y = np.arange(1, len(cdf_x)+1)/len(cdf_x)
plt.figure(figsize=(6,4))
plt.plot(cdf_x, cdf_y)
plt.xlabel("|Residual|"); plt.ylabel("CDF"); plt.title("Residual CDF")
plt.tight_layout(); plt.savefig(OUT/"pt_fig_residual_cdf.png", dpi=160); plt.close()

topk = imp.sort_values("perm_importance", ascending=False).head(20)
plt.figure(figsize=(8,6))
plt.barh(topk["feature_name"][::-1], topk["perm_importance"][::-1])
plt.title("Top Feature Importance (Permutation)")
plt.tight_layout(); plt.savefig(OUT/"pt_fig_feature_importance.png", dpi=160); plt.close()

by_state = pd.DataFrame({"state": val_df["state"].map({v:k for k,v in cat_maps["state"].items()}).fillna("UNK").to_numpy()
                         if "state" in cat_cols else pd.Series(["NA"]*len(pred_va)),
                         "ae": np.abs(pred_va - y_true_va)}).groupby("state")["ae"].mean().sort_values(ascending=False).reset_index()
by_month = mae_by_m.rename(columns={"ae":"mae"})
by_dec = mae_by_dec.rename(columns={"ae":"mae"})
by_state.to_csv(OUT/"pt_error_by_state.csv", index=False)
by_month.to_csv(OUT/"pt_error_by_month.csv", index=False)
by_dec.to_csv(OUT/"pt_error_by_decile.csv", index=False)

metrics = {
    "cut_date": str(pd.Timestamp(cut).date()),
    "val_n": int(len(y_true_va)),
    "baseline": {"MAE": bl_mae, "RMSE": bl_rmse, "R2": bl_r2, "MAPE_floor10k": bl_mape, "sMAPE": bl_smape, "MedAPE": bl_medape},
    "pytorch_residual": {"MAE": pt_mae, "RMSE": pt_rmse, "R2": pt_r2, "MAPE_floor10k": pt_mape, "sMAPE": pt_smape, "MedAPE": pt_medape},
    "delta_MAE": bl_mae - pt_mae
}
with open(OUT/"pt_metrics.json","w") as f: json.dump(metrics, f, indent=2)

report = f"""# Real Estate Price Modeling — PyTorch Residual

**Cut date:** {metrics['cut_date']}  
**Validation rows:** {metrics['val_n']}

## Baseline (ZIP×month median blend)
MAE: {metrics['baseline']['MAE']:.0f}  
RMSE: {metrics['baseline']['RMSE']:.0f}  
R²: {metrics['baseline']['R2']:.3f}  
MAPE₍floor10k₎: {metrics['baseline']['MAPE_floor10k']:.2f}%  
sMAPE: {metrics['baseline']['sMAPE']:.2f}%  
Median APE: {metrics['baseline']['MedAPE']:.2f}%

## PyTorch residual (baseline + MLP + embeddings)
MAE: {metrics['pytorch_residual']['MAE']:.0f}  
RMSE: {metrics['pytorch_residual']['RMSE']:.0f}  
R²: {metrics['pytorch_residual']['R2']:.3f}  
MAPE₍floor10k₎: {metrics['pytorch_residual']['MAPE_floor10k']:.2f}%  
sMAPE: {metrics['pytorch_residual']['sMAPE']:.2f}%  
Median APE: {metrics['pytorch_residual']['MedAPE']:.2f}%

ΔMAE vs baseline: {metrics['delta_MAE']:.0f}

## Figures
- pt_fig_pred_vs_actual.png
- pt_fig_residual_hist.png
- pt_fig_residual_cdf.png
- pt_fig_calibration.png
- pt_fig_mae_by_month.png
- pt_fig_mae_by_decile.png
- pt_fig_feature_importance.png

## Artifacts
- pt_model_state.pt
- pt_metrics.json
- pt_report.md
- val_predictions.csv
- feature_importance_pytorch.csv
- pt_error_by_state.csv / pt_error_by_month.csv / pt_error_by_decile.csv
"""
Path(OUT/"pt_report.md").write_text(report, encoding="utf-8")

torch.save({
    "state_dict": model.state_dict(),
    "num_cols": num_cols,
    "cat_cols": cat_cols,
    "cat_maps": cat_maps,
    "cat_sizes": cat_sizes,
    "num_mean": mu,
    "num_std": sigma
}, OUT/"pt_model_state.pt")

print("=== Baseline ===")
print(f"MAE : {bl_mae:,.0f}")
print(f"RMSE: {bl_rmse:,.0f}")
print(f"R^2 : {bl_r2:.3f}")
print(f"MAPE_floor(10k): {bl_mape:.2f}% | sMAPE: {bl_smape:.2f}% | MedAPE: {bl_medape:.2f}%\n")

print("=== PyTorch residual ===")
print(f"MAE : {pt_mae:,.0f}")
print(f"RMSE: {pt_rmse:,.0f}")
print(f"R^2 : {pt_r2:.3f}")
print(f"MAPE_floor(10k): {pt_mape:.2f}% | sMAPE: {pt_smape:.2f}% | MedAPE: {pt_medape:.2f}%\n")

print("Saved:")
for p in ["pt_model_state.pt","pt_metrics.json","pt_report.md",
          "val_predictions.csv","feature_importance_pytorch.csv",
          "pt_error_by_state.csv","pt_error_by_month.csv","pt_error_by_decile.csv",
          "pt_fig_pred_vs_actual.png","pt_fig_residual_hist.png","pt_fig_residual_cdf.png",
          "pt_fig_calibration.png","pt_fig_mae_by_month.png","pt_fig_mae_by_decile.png",
          "pt_fig_feature_importance.png"]:
    print(str(OUT/p))