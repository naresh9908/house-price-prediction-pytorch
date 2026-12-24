# Real Estate Price Modeling — PyTorch Residual

**Cut date:** 2014-03-01  
**Validation rows:** 1188515

## Baseline (ZIP×month median blend)
MAE: 266729  
RMSE: 1273654  
R²: -0.249  
MAPE₍floor10k₎: 81.19%  
sMAPE: 45.41%  
Median APE: 31.54%

## PyTorch residual (baseline + MLP + embeddings)
MAE: 163111  
RMSE: 967829  
R²: 0.279  
MAPE₍floor10k₎: 52.01%  
sMAPE: 32.78%  
Median APE: 21.15%

ΔMAE vs baseline: 103618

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
