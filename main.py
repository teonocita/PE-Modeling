"""Main entry point for the PE fund simulation and modeling.
 
 Implements methods described in:
 Tugce Karatas, Federico Klinkert, and Ali Hirsa. "Supervised Neural Networks for Illiquid Alternative Asset Cash Flow Forecasting." arXiv:2108.02853 (2021). DOI: https://doi.org/10.48550/arXiv.2108.02853
 """

import argparse
import numpy as np
import pandas as pd
from datetime import datetime

from models.direct_model import DirectModelApproach
from models.indirect_model import IndirectModelApproach
from models.plot_utils import plot_forecasts, print_scenario_summary, plot_forecast_scenarios
from models.data_processor import load_real_pe_data, _temporal_split


def main(seed: int = 42,
         epochs: int = 300,
         batch_size: int = 64,
         max_funds: int | None = None,
         # Architecture selection and hyperparameters
         arch: str = 'rnn',
         transformer_d_model: int = 64,
         transformer_nhead: int = 4,
         transformer_num_layers: int = 2,
         transformer_dim_feedforward: int = 128,
         transformer_dropout: float = 0.1,
         # Adversarial training (default OFF)
         use_adversarial: bool = False,
         lambda_adv: float = 0.1,
         d_hidden: tuple[int, int] = (256, 128),
         d_dropout: float = 0.2,
         d_lr: float = 1e-4,
         d_updates: int = 1,
         label_smooth: float = 0.1,
         # Early stopping
         early_stopping_patience: int = 10,
         ):

    print("Loading PE data…")
    data = load_real_pe_data()

    # Optional down-sample for speed
    if max_funds and data['fund_id'].nunique() > max_funds:
        rng = np.random.default_rng(seed)
        selected_funds = rng.choice(data['fund_id'].unique(), size=max_funds, replace=False)
        data = data[data['fund_id'].isin(selected_funds)]
        print(f"Sampled {len(selected_funds)} funds for training")
    
    # Define modeling configuration 
    window_size = 20
    horizon = 8

    # Temporal split per fund
    train_data, test_data = _temporal_split(data, window_size, horizon)

    direct_model = DirectModelApproach(
        window_size=window_size,
        horizon=horizon,
        arch=arch,
        transformer_d_model=transformer_d_model,
        transformer_nhead=transformer_nhead,
        transformer_num_layers=transformer_num_layers,
        transformer_dim_feedforward=transformer_dim_feedforward,
        transformer_dropout=transformer_dropout,
        early_stopping_patience=early_stopping_patience,
        use_adversarial=use_adversarial,
        lambda_adv=lambda_adv,
        d_hidden_sizes=d_hidden,
        d_dropout=d_dropout,
        d_lr=d_lr,
        d_updates=d_updates,
        label_smooth=label_smooth,
    )

    # Use a simple parameter net for indirect model so no need to specify transformer hyperparameters
    indirect_model = IndirectModelApproach(window_size=window_size, horizon=horizon)
    
    print("Training models direct & indirect...")
    
    direct_history = direct_model.fit_with_split(train_data, test_data, epochs=epochs, batch_size=batch_size)
    indirect_history = indirect_model.fit_with_split(train_data, test_data, epochs=epochs, batch_size=batch_size)

    # print losses
    print(
        f"Direct model   – train loss: {direct_model.final_train_loss:.6f}, "
        f"val loss: {direct_model.final_val_loss:.6f}" + (
            f", test loss: {direct_model.final_test_loss:.6f}" if hasattr(direct_model, 'final_test_loss') else ""
        )
    )
    print(
        f"Indirect model – train loss: {indirect_model.final_train_loss:.6f}, "
        f"val loss: {indirect_model.final_val_loss:.6f}" + (
            f", test loss: {indirect_model.final_test_loss:.6f}" if hasattr(indirect_model, 'final_test_loss') else ""
        )
    )
    # Save per-epoch histories to CSV for reproducibility/analysis
    try:
        tag = f"seed{seed}_mf{max_funds if max_funds is not None else 'all'}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        dh_df = pd.DataFrame(direct_history)
        ih_df = pd.DataFrame(indirect_history)
        dh_df.insert(0, 'epoch', np.arange(1, len(dh_df) + 1))
        ih_df.insert(0, 'epoch', np.arange(1, len(ih_df) + 1))
        dh_path = f"history_direct_{tag}.csv"
        ih_path = f"history_indirect_{tag}.csv"
        dh_df.to_csv(dh_path, index=False)
        ih_df.to_csv(ih_path, index=False)
        print(f"Saved training histories to '{dh_path}' and '{ih_path}'")
    except Exception as e:
        print(f"Warning: failed to save histories: {e}")


    # Generate forecasts for a sample fund
    available_funds = sorted(data['fund_id'].unique())
    valid_funds = [fid for fid in available_funds if len(data[data['fund_id'] == fid]) >= 28]
    if not valid_funds:
        valid_fund = available_funds[0]
        print("No fund with sufficient history found; using first available fund.")
    else:
        valid_fund = int(np.random.choice(valid_funds))
    print(f"Generating forecasts for fund {valid_fund}…")
    
    direct_nav_pred, direct_calls_pred, direct_dists_pred = direct_model.predict(data, valid_fund)
    indirect_nav_pred, indirect_calls_pred, indirect_dists_pred = indirect_model.predict(data, valid_fund)
    
    # Plot forecasts
    print("Plotting forecasts...")
    plot_forecasts(
        data,
        fund_id=valid_fund,
        indirect_forecast=(indirect_nav_pred, indirect_calls_pred, indirect_dists_pred),
        direct_forecast=(direct_nav_pred, direct_calls_pred, direct_dists_pred),
        output_path="cashflow_projections.png"
    )

    print(f"Plot saved to 'cashflow_projections.png'")

    # simulate many possible cashflow timeseries using bootstapping (direct) and MC-dropout (indirect)
    n_sims = 100
    print(f"Generating {n_sims} bootstrap scenarios...")
    nav_boot, calls_boot, dists_boot = direct_model.simulate_bootstrap(data, valid_fund, n_scenarios=n_sims)
    nav_mc, calls_mc, dists_mc = indirect_model.simulate_monte_carlo(data, valid_fund, n_scenarios=n_sims)

    print_scenario_summary(nav_boot, calls_boot, dists_boot, label="Direct-bootstrap")
    print_scenario_summary(nav_mc, calls_mc, dists_mc, label="Indirect-MC")

    hist_fund = data[data["fund_id"] == valid_fund].sort_values("time")
    last_time = hist_fund["time"].iloc[-1]
    forecast_times = last_time + np.arange(1, direct_model.horizon + 1) * 0.25

    plot_forecast_scenarios(
        forecast_times,
        base_nav=indirect_nav_pred,
        base_calls=indirect_calls_pred,
        base_dists=indirect_dists_pred,
        nav_sims=nav_mc,
        calls_sims=calls_mc,
        dists_sims=dists_mc,
        output_path="indirect_scenarios.png",
        n_plot=50,
        cumulative=True,
    )
    print("Scenario figure saved to 'indirect_scenarios.png'")

    plot_forecast_scenarios(
        forecast_times,
        base_nav=direct_nav_pred,
        base_calls=direct_calls_pred,
        base_dists=direct_dists_pred,
        nav_sims=nav_boot,
        calls_sims=calls_boot,
        dists_sims=dists_boot,
        output_path="direct_scenarios.png",
        n_plot=50,
        cumulative=True,
    )
    print("Scenario figure saved to 'direct_scenarios.png'")

    print("\nAnalysis complete. Model outputs and visualizations have been saved.")
    
    return direct_model, indirect_model, data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PE Modeling pipeline")
    parser.add_argument("--seed", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=10,
                        help="Early stopping patience (epochs without val loss improvement)")
    parser.add_argument("--max_funds", type=int, default=150)
    parser.add_argument("--arch", choices=["rnn", "transformer"], default="rnn")
    parser.add_argument("--use_adversarial", action="store_true", default=False)

    args = parser.parse_args()
    main(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        early_stopping_patience=args.patience,
        max_funds=args.max_funds,
        arch=args.arch,
        use_adversarial=args.use_adversarial,
    )
