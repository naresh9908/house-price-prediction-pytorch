# Real estate price prediction (PyTorch)

ECE655 final project. A baseline estimate from median prices by ZIP code and month, then a PyTorch MLP with embeddings that learns the log-price correction to that baseline.

## Recorded results

Time-based split, 1,188,515 validation rows, cut date 2014-03-01.

| Metric | Baseline | Baseline + MLP |
|---|---|---|
| MAE | 266,729 | 163,111 |
| Median APE | 31.5% | 21.1% |
| R² | -0.249 | 0.279 |

## Known limitation: target leakage

These numbers are optimistic and should not be read as real-world accuracy.

- `price_per_sqft` is computed from the sale price and used as a model input.
- `zip_median` covers the same month as the sale being predicted, so it includes that sale. The baseline also falls back to it.

A fair evaluation would remove `price_per_sqft`, use only earlier months for ZIP features, and retrain.

## Running

The script was written for Google Colab and reads `/content/realtor-data.zip.csv` (a public US real estate listings dataset, not included). Requires `numpy`, `pandas`, `matplotlib` and `torch`.

The recorded results and figures come from the original project run. This copy of the script restores characters lost in the saved file (`__init__`, `**2`); it has been syntax-checked but not rerun.
