# Private Equity Cash Flow Modeling (Direct + Indirect)

Forecast PE fund cash flows using two neural approaches:
- Direct model: predict future flow components directly from history.
- Indirect model: predict Yale model parameters and reconstruct flows, with an identity (reconstruction) penalty.

GPU is used if available (PyTorch CUDA); otherwise CPU.

## Installation

It is recommended to use a fresh virtual environment (venv or conda).

Python version: 3.10+ (3.11 recommended).

Using pip and venv (CPU):

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
python -m pip install -U pip
pip install numpy pandas torch scikit-learn matplotlib scipy tqdm
```

PyTorch with GPU: follow the official selector for the right CUDA build, e.g.:

```bash
# Example (may vary by system). See: https://pytorch.org/get-started/locally/
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio
pip install numpy pandas scikit-learn matplotlib scipy tqdm
```

Alternatively with conda (CPU):

```bash
conda create -n pe-modeling python=3.11 -y
conda activate pe-modeling
conda install numpy pandas scikit-learn matplotlib scipy -y
pip install torch tqdm
```

## Data 
- Place the primary performance CSV in the `PE_data/` directory and name it `performance.csv`.
- Required raw columns (strict):
  - `Fund_Id`
  - `Called_Pcent`
  - `Distr_DPI_Pcent`
  - `Value_RVPI_Pcent`
- The loader will rename these to standardized columns used by models:
  - `fund_id`, `calls_pct`, `dists_pct`, `nav_pct`
- If any required columns are missing, the loader raises a clear `ValueError`.
- See `load_real_pe_data()` in `models/data_processor.py` for normalization, capping, and interpolation logic.
 - Time axis: the returned `time` column is in YEARS (fund age); forecast steps in plots use quarters (0.25 years).

Advanced: If you prefer a different filename, call the loader directly in Python and pass it explicitly:

```python
from models.data_processor import load_real_pe_data
df = load_real_pe_data(performance_file='my_performance_file.csv')
```

## Usage

1) Place your CSV at `PE_data/performance.csv` with raw columns:
   `Fund_Id`, `Called_Pcent`, `Distr_DPI_Pcent`, `Value_RVPI_Pcent`.
   Time is interpreted as YEARS (fund age); forecast steps are quarters (0.25 years).

2) Run a quick Transformer training on a subset:

```bash
python main.py --epochs 30 --batch_size 32 --max_funds 60 --patience 10 --arch transformer
```

 

### What gets printed/saved
- Console prints final losses in scaled space for both models.
- The direct model also computes an unscaled test RMSE attribute: `direct_model.test_rmse_unscaled` (available in Python after training).
- Per-epoch histories saved to CSV with reproducibility tags:
  - `history_direct_seed<seed>_mf<max_funds>_<timestamp>.csv`
  - `history_indirect_seed<seed>_mf<max_funds>_<timestamp>.csv`
- Plots:
  - `cashflow_projections.png` – side-by-side forecast comparison (direct vs indirect).
  - `direct_scenarios.png` – residual-bootstrap scenarios for the direct model (cumulative if specified).
  - `indirect_scenarios.png` – MC-dropout scenarios for the indirect model (cumulative if specified).

### Convergence plotting (optional)
Quick one-liner to plot the latest direct history:

```python
import glob, os
from models.plot_utils import plot_convergence_curves as pc
files = sorted(glob.glob('history_direct_*.csv'), key=os.path.getmtime)
pc(files[-1], out_path='convergence_latest.png', title='Latest run', smooth=3)
```

## Tips
- Filenames include `seed`, `max_funds` (or `all`), and a timestamp for reproducibility.

## Requirements
- Python 3.10+ (3.11 recommended)
- Packages: `numpy`, `pandas`, `torch`, `scikit-learn`, `matplotlib`, `scipy`, `tqdm`

Install with pip (example):
```bash
pip install numpy pandas torch scikit-learn matplotlib scipy tqdm
```

## Notes
- All per-epoch losses (train/val/test) are computed in SCALED space for stable, comparable curves.
- The direct model also exposes a final unscaled test RMSE to aid business interpretation.
- If CUDA is available, training will automatically utilize the GPU.

## Troubleshooting
- Missing columns error when loading data: ensure your CSVs include `Fund_Id`, `Called_Pcent`, `Distr_DPI_Pcent`, `Value_RVPI_Pcent`.
- Slow training or out-of-memory: reduce `--batch_size` and/or `--transformer_d_model`, lower `--epochs`, or set `--max_funds` to a smaller number (e.g., 60).
- GPU not used: verify your PyTorch install matches your CUDA version (`import torch; torch.cuda.is_available()`).

## Citation
This repository implements methods described in the following work:
 
Tugce Karatas, Federico Klinkert, and Ali Hirsa. "Supervised Neural Networks for Illiquid Alternative Asset Cash Flow Forecasting." arXiv:2108.02853 (2021). DOI: https://doi.org/10.48550/arXiv.2108.02853
