# Enhanced MultiGSA for Wind Power Forecasting

This repository contains the official code and datasets for the paper "Enhanced MultiGSA for Wind Power Forecasting: Integrating Dual Sparsity, Multi-Task Learning, and Conformalized Quantile Regression".

## 1. Environment
- Python 3.13
- PyTorch 2.13 (CPU)

## 2. Dataset
The datasets (Location 1 to 4) are provided in the `./dataset/` folder.
- File names: `Location1_hd.csv`, `Location2_hd.csv`, `Location3_hd.csv`, `Location4_hd.csv`.

## 3. How to Run
To reproduce the main experimental results, you can run the following commands.

Train the MultiGSA model with Dual Sparsity:
python run_longExp.py --model CoGNN --data custom --data_path Location1_hd.csv --dynamic_scale True

Train the Multi-Task Learning model:
python run_longExp.py --model CoGNN --data custom --data_path Location1_hd.csv --joint_mode True

## 4. Scripts
Additional evaluation scripts are located in the `./scripts/` folder:
- `sparsity_eval.py`: Evaluates the Top-k graph sparsification.
- `calib_eval.py`: Evaluates the CQR calibration.
- `joint_eval.py`: Evaluates the multi-task learning.
- `cross_site_eval.py`: Evaluates cross-site transfer.
- `noise_eval_checkpoints.py`: Evaluates robustness under defect injection.
- `xai_graphviz.py`: Generates the interpretability visualizations.
