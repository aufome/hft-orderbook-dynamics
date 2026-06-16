# High-Frequency Limit Order Book Microstructure Analysis and Alpha Signal Generation

This repository contains an independent quantitative research project focused on predicting ultra-short-term price movements using high-frequency Limit Order Book (LOB) data. 

The primary goal of this research is to construct an ultra-low latency predictive model (sub-15 microseconds per event) that leverages microstructural features such as order book imbalance, bid-ask spread dynamics, and tick arrival rates to generate actionable trading signals.

## Project Structure

All quantitative research and modeling are documented in sequential Jupyter notebooks located in the `experiments/` directory. The analysis progresses from raw data validation to the deployment of a highly optimized linear regression inference engine.

* **00_schema_and_data_quality.ipynb**: Validates the raw data schema, checks timestamp integrity, and empirically estimates tick sizes across heterogeneous trading pairs.
* **A_notional_distribution.ipynb**: Inspects the raw order book data and visualizes order book imbalance.
* **B1_tick_size_and_price_change_analysis.ipynb**: Analyzes how differing tick sizes and imbalance states affect immediate price changes.
* **B2_volatility_and_regime_analysis.ipynb**: Investigates market volatility regimes and their impact on price jump probabilities.
* **C1_heuristic_reference_price_model.ipynb**: Formulates an initial hypothesis on whether order book imbalance can predict the next immediate price direction.
* **C2_heuristic_prediction_method.ipynb**: Builds and evaluates a fast, rule-based heuristic model to predict directional price movement (up, down, same).
* **D_generic_prediction_model.ipynb**: Constructs a composite `microstructure_score` combining imbalance, spread, volatility, and event interarrival time to generalize directional prediction across all assets.
* **E_bps_prediction_model.ipynb**: Replaces heuristic rules with a highly optimized Linear Regression model to predict the exact continuous basis point (bps) return, minimizing MSE while achieving extreme inference speeds.
* **F_hurdle_xgboost_comparison.ipynb**: Benchmarks the fast Linear Regression model against a non-linear Hurdle XGBoost architecture, explicitly analyzing the trade-off between statistical predictive power and latency constraints in HFT.

## How to Run

### 1. Install Dependencies
This project uses `uv` and a `pyproject.toml` file to manage dependencies (like pandas, scikit-learn, and xgboost). 
If you have `uv` installed, you can effortlessly set up the environment:
```bash
uv sync
```
Alternatively, you can install the dependencies directly using pip:
```bash
pip install .
```

### 2. Run the Notebooks
1. Download the complete dataset (which includes both raw CSVs and processed Parquet files) [here](https://drive.google.com/file/d/1SB2uIcjw9zjXzz3TtY7_BRd85BXyX8ug/view?usp=drive_link) and extract the `data` folder into the root directory of this project.
2. Navigate to the `experiments/` directory.
3. Execute the notebooks sequentially from `00` to `F`.

## Key Findings

* **Extreme Inference Speed**: The final Linear Regression estimator mathematically reduces to a simple vector dot-product, executing at approximately **0.025 microseconds** per event in Python. This comfortably satisfies strict HFT latency constraints (typically <15us).
* **Microstructural Predictive Power**: Order book imbalance serves as a highly robust leading indicator for short-horizon directional price moves across different market regimes.
* **The Accuracy vs. Latency Trade-off**: The benchmarking in Notebook F mathematically proves that while tree-based ensemble models (XGBoost) significantly increase predictive R², their sequential tree traversal logic introduces latency overhead that violates sub-microsecond HFT execution requirements. For latency-critical infrastructure, mathematically simpler vector operations are strictly superior.