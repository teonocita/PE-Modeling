"""Indirect PE cash-flow forecasting."""

import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm.auto import tqdm
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

def yale_simulate_torch(
    rc: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    nav_prev: torch.Tensor,
    horizon: int,
    fund_life_years: int = 10,
    min_y: float = 0.0,
):
    """Differentiable Yale simulation in PyTorch for identity penalty.

    Parameters
    ----------
    rc, g, b : torch.Tensor of shape (batch,)
    nav_prev : torch.Tensor of shape (batch,)
    horizon : int
    """
    device = rc.device
    batch = rc.shape[0]
    calls = torch.zeros(batch, horizon, device=device)
    dists = torch.zeros(batch, horizon, device=device)
    nav_out = torch.zeros(batch, horizon, device=device)

    cc_cum = torch.zeros(batch, device=device)
    rvc_prev = nav_prev
    growth_q = (1.0 + g).pow(0.25)
    base_ratio = 1.0 / float(fund_life_years)
    for q in range(horizon):
        qcc_hat = rc * (1.0 - cc_cum) * 0.25
        rvc_growth = rvc_prev * growth_q
        years_into_fund = (q + 1) / 4.0
        bow_base = torch.full_like(cc_cum, years_into_fund * base_ratio)
        bow_mult = bow_base.pow(b).clamp_min(min_y)
        qdc_hat = bow_mult * rvc_growth * 0.25

        rvc_t = rvc_growth + qcc_hat - qdc_hat

        calls[:, q] = qcc_hat
        dists[:, q] = qdc_hat
        nav_out[:, q] = rvc_t

        cc_cum = cc_cum + qcc_hat
        rvc_prev = rvc_t

    return calls, dists, nav_out

def estimate_yale_params(
    calls: np.ndarray,
    dists: np.ndarray,
    nav_prev: float,
    nav_true: np.ndarray,
):
    """Jointly estimate (RC, G, B) via least-squares"""
    horizon = len(calls)

    def objective(x):
        rc, g, b = x
        if not (0.0 <= rc <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 5.0):
            return 1e6
        # Use torch-based simulator for a single-sample objective
        with torch.no_grad():
            rc_t = torch.tensor([rc], dtype=torch.float32)
            g_t = torch.tensor([g], dtype=torch.float32)
            b_t = torch.tensor([b], dtype=torch.float32)
            navp_t = torch.tensor([nav_prev], dtype=torch.float32)
            c_t, d_t, n_t = yale_simulate_torch(rc_t, g_t, b_t, navp_t, horizon)
            c_hat = c_t.squeeze(0).cpu().numpy()
            d_hat = d_t.squeeze(0).cpu().numpy()
            nav_hat = n_t.squeeze(0).cpu().numpy()
        return (
            ((c_hat - calls) ** 2).mean()
            + ((d_hat - dists) ** 2).mean()
            + ((nav_hat - nav_true) ** 2).mean()
        )

    res = minimize(
        objective,
        x0=np.array([0.5, 0.05, 1.0]),
        bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 5.0)],
        method="L-BFGS-B",
    )
    return res.x if res.success else np.array([0.5, 0.05, 1.0])

class ParameterNet(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, dropout_p: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.dropout = nn.Dropout(p=dropout_p)

        self.head_delta_nav = nn.Sequential(nn.Linear(hidden_size, 1), nn.Sigmoid())
        self.head_calls = nn.Sequential(nn.Linear(hidden_size, 1), nn.Sigmoid())
        self.head_dists = nn.Sequential(nn.Linear(hidden_size, 1), nn.Sigmoid())

    def forward(self, x):
        """Return Yale (rc, g, b) parameters in valid ranges."""
        h = self.dropout(self.lstm(x)[1][0][-1])
        rc = self.head_delta_nav(h).squeeze(-1)    # [0,1]
        g  = self.head_calls(h).squeeze(-1)        # [0,1]
        b  = 5.0 * self.head_dists(h).squeeze(-1)  # [0,5]
        return rc, g, b

class IndirectModelApproach:
    """Paper's indirect model: predict Yale parameters with identity penalty linking to flows."""
    def __init__(self, window_size=20, horizon=8, early_stopping_patience=20, penalty_lambda=10.0):
        self.window_size = window_size
        self.horizon = horizon
        self.early_stopping_patience = early_stopping_patience
        self.penalty_lambda = penalty_lambda

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.scaler_X = StandardScaler()
        self.feature_cols = None
        self.model = None

  

    def make_sequences_unscaled(self, data):
        """Create UN-SCALED sequences with Yale params and true flow slices for identity penalty.

        Returns
        -------
        X : (N, W, 3)
        params : (N, 3)
        nav_prev : (N,)
        calls_true, dists_true, nav_true : (N, H) each
        """
        data = data.sort_values(["fund_id", "time"])
        self.feature_cols = ["calls_pct", "dists_pct", "nav_pct"]
        X_seq, y_params = [], []
        nav_prev_list, calls_true_list, dists_true_list, nav_true_list = [], [], [], []
        for fid in data["fund_id"].unique():
            fund_df = data[data["fund_id"] == fid]
            arr = fund_df[self.feature_cols].values.astype(float)
            nav_arr = fund_df["nav_pct"].values.astype(float)
            calls_arr = fund_df["calls_pct"].values.astype(float)
            dists_arr = fund_df["dists_pct"].values.astype(float)
            total_windows = len(arr) - self.window_size - self.horizon + 1
            if total_windows <= 0:
                continue
            for i in range(total_windows):
                X_seq.append(arr[i : i + self.window_size])
                calls_slice = calls_arr[i + self.window_size : i + self.window_size + self.horizon]
                dists_slice = dists_arr[i + self.window_size : i + self.window_size + self.horizon]
                nav_slice = nav_arr[i + self.window_size : i + self.window_size + self.horizon]
                nav_prev = nav_arr[i + self.window_size - 1]
                if (
                    np.any(np.isnan(calls_slice))
                    or np.any(np.isnan(dists_slice))
                    or np.any(np.isnan(nav_slice))
                    or np.isnan(nav_prev)
                ):
                    continue
                try:
                    rc, g, b = estimate_yale_params(calls_slice, dists_slice, nav_prev, nav_slice)
                    y_params.append([rc, g, b])
                    nav_prev_list.append(nav_prev)
                    calls_true_list.append(calls_slice)
                    dists_true_list.append(dists_slice)
                    nav_true_list.append(nav_slice)
                except Exception:
                    # Skip this window if parameter estimation fails
                    continue
        if not X_seq:
            return (
                np.empty((0, self.window_size, 3)),
                np.empty((0, 3)),
                np.empty((0,)),
                np.empty((0, self.horizon)),
                np.empty((0, self.horizon)),
                np.empty((0, self.horizon)),
            )
        return (
            np.array(X_seq),
            np.array(y_params),
            np.array(nav_prev_list, dtype=np.float32),
            np.array(calls_true_list, dtype=np.float32),
            np.array(dists_true_list, dtype=np.float32),
            np.array(nav_true_list, dtype=np.float32),
        )

    def _forward_and_losses(self, xb, yparam, navp, ctrue, dtrue, ntrue, mse):
        """Run model forward and compute parameter and reconstruction losses."""
        rc_pred, g_pred, b_pred = self.model(xb)
        param_loss = mse(torch.stack((rc_pred, g_pred, b_pred), dim=1), yparam)
        calls_hat, dists_hat, nav_hat = yale_simulate_torch(rc_pred, g_pred, b_pred, navp, self.horizon)
        recon_loss = mse(calls_hat, ctrue) + mse(dists_hat, dtrue) + mse(nav_hat, ntrue)
        total = param_loss + self.penalty_lambda * recon_loss
        return param_loss, recon_loss, total

    def _fit_internal(
        self,
        X,
        params,
        epochs=200,
        batch_size=64,
        val_split=0.2,
        nav_prev=None,
        calls_true=None,
        dists_true=None,
        nav_true=None,
        X_test=None,
        params_test=None,
        nav_prev_test=None,
        calls_true_test=None,
        dists_true_test=None,
        nav_true_test=None,
    ):
        # Build dataset (identity penalty always available in our usage)
        dataset = TensorDataset(
            torch.FloatTensor(X),
            torch.FloatTensor(params),
            torch.FloatTensor(nav_prev),
            torch.FloatTensor(calls_true),
            torch.FloatTensor(dists_true),
            torch.FloatTensor(nav_true),
        )
        train_size = int(len(dataset) * (1 - val_split))
        train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, len(dataset) - train_size])
        tl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        vl = DataLoader(val_ds, batch_size=batch_size)

        self.model = ParameterNet(input_size=X.shape[2], dropout_p=0.2).to(self.device)
        opt = optim.Adam(self.model.parameters(), lr=1e-3)
        mse = nn.MSELoss()
        best_val, patience = float("inf"), 0
        best_state = self.model.state_dict()  # Initialize best_state
        history = {"train_loss": [], "val_loss": []}
        if X_test is not None:
            history["test_loss"] = []
        for epoch in tqdm(range(epochs), desc="Indirect training", leave=False):
            self.model.train()
            train_loss = 0
            for batch in tl:
                xb, yparam, navp, ctrue, dtrue, ntrue = batch
                xb = xb.to(self.device)
                yparam = yparam.to(self.device)
                navp = navp.to(self.device)
                ctrue = ctrue.to(self.device)
                dtrue = dtrue.to(self.device)
                ntrue = ntrue.to(self.device)
                opt.zero_grad()
                _, _, loss = self._forward_and_losses(xb, yparam, navp, ctrue, dtrue, ntrue, mse)
                loss.backward()
                opt.step()
                train_loss += loss.item() * xb.size(0)
            train_loss /= train_size
            history["train_loss"].append(train_loss)
            # validation
            self.model.eval()
            with torch.no_grad():
                val_loss = 0
                for batch in vl:
                    xb, yparam, navp, ctrue, dtrue, ntrue = batch
                    xb = xb.to(self.device)
                    yparam = yparam.to(self.device)
                    navp = navp.to(self.device)
                    ctrue = ctrue.to(self.device)
                    dtrue = dtrue.to(self.device)
                    ntrue = ntrue.to(self.device)
                    _, _, vloss = self._forward_and_losses(xb, yparam, navp, ctrue, dtrue, ntrue, mse)
                    val_loss += vloss.item() * xb.size(0)
                val_loss /= len(val_ds)
            history["val_loss"].append(val_loss)
            # optional per-epoch test evaluation
            if X_test is not None:
                with torch.no_grad():
                    Xte = torch.FloatTensor(X_test).to(self.device)
                    rc_pred, g_pred, b_pred = self.model(Xte)
                    test_param_loss = 0.0
                    if params_test is not None:
                        test_param_loss = mse(
                            torch.stack((rc_pred, g_pred, b_pred), dim=1),
                            torch.FloatTensor(params_test).to(self.device),
                        ).item()
                    navp = torch.FloatTensor(nav_prev_test).to(self.device) if nav_prev_test is not None else None
                    if navp is not None:
                        ctrue = torch.FloatTensor(calls_true_test).to(self.device)
                        dtrue = torch.FloatTensor(dists_true_test).to(self.device)
                        ntrue = torch.FloatTensor(nav_true_test).to(self.device)
                        _, _, test_total = self._forward_and_losses(
                            torch.FloatTensor(X_test).to(self.device),
                            torch.FloatTensor(params_test).to(self.device) if params_test is not None else torch.stack((rc_pred, g_pred, b_pred), dim=1),
                            navp,
                            ctrue,
                            dtrue,
                            ntrue,
                            mse,
                        )
                        test_recon_total = test_total.item() - test_param_loss
                    else:
                        test_recon_total = 0.0
                    history["test_loss"].append(test_param_loss + test_recon_total)
            if val_loss < best_val:
                best_val = val_loss
                best_state = self.model.state_dict()
                patience = 0
            else:
                patience += 1
                if patience >= self.early_stopping_patience:
                    break
        self.model.load_state_dict(best_state)

        # expose last-epoch train/val losses for summary diagnostics
        self.final_train_loss = train_loss
        self.final_val_loss = val_loss
        # optional per-epoch test evaluation
        if X_test is not None:
            # one-shot test evaluation at the end
            self.model.eval()
            with torch.no_grad():
                Xte = torch.FloatTensor(X_test).to(self.device)
                rc_pred, g_pred, b_pred = self.model(Xte)
                test_param_loss = 0.0
                if params_test is not None:
                    test_param_loss = mse(torch.stack((rc_pred, g_pred, b_pred), dim=1), torch.FloatTensor(params_test).to(self.device)).item()
                navp = torch.FloatTensor(nav_prev_test).to(self.device) if nav_prev_test is not None else None
                if navp is not None:
                    ctrue = torch.FloatTensor(calls_true_test).to(self.device)
                    dtrue = torch.FloatTensor(dists_true_test).to(self.device)
                    ntrue = torch.FloatTensor(nav_true_test).to(self.device)
                    _, _, test_total = self._forward_and_losses(
                        Xte,
                        torch.FloatTensor(params_test).to(self.device) if params_test is not None else torch.stack((rc_pred, g_pred, b_pred), dim=1),
                        navp,
                        ctrue,
                        dtrue,
                        ntrue,
                        mse,
                    )
                    test_recon_total = test_total.item() - test_param_loss
                else:
                    test_recon_total = 0.0
                self.final_test_loss = test_param_loss + test_recon_total

        # store history for external consumers (e.g., CSV export)
        self.history = history
        return history


    
    def fit_with_split(self, train_data, test_data, epochs=200, batch_size=64, val_split=0.2):
        """Split-aware training: fit scaler on train only and include identity penalty."""
        # Train sequences (unscaled)
        X_tr, p_tr, navp_tr, c_tr, d_tr, n_tr = self.make_sequences_unscaled(train_data)
        if X_tr.size == 0:
            raise ValueError("No training sequences available. Check window_size/horizon or data length.")
        # Fit scaler on train only
        X_tr_scaled = self.scaler_X.fit_transform(X_tr.reshape(-1, X_tr.shape[2])).reshape(X_tr.shape)

        # Test sequences (ensure upstream prepares only last window per fund)
        X_te, p_te, navp_te, c_te, d_te, n_te = self.make_sequences_unscaled(test_data)
        if X_te.size > 0:
            X_te_scaled = self.scaler_X.transform(X_te.reshape(-1, X_te.shape[2])).reshape(X_te.shape)
        else:
            X_te_scaled = None

        history = self._fit_internal(
            X_tr_scaled,
            p_tr,
            epochs=epochs,
            batch_size=batch_size,
            val_split=val_split,
            nav_prev=navp_tr,
            calls_true=c_tr,
            dists_true=d_tr,
            nav_true=n_tr,
            X_test=X_te_scaled,
            params_test=p_te if p_te.size > 0 else None,
            nav_prev_test=navp_te if navp_te.size > 0 else None,
            calls_true_test=c_te if c_te.size > 0 else None,
            dists_true_test=d_te if d_te.size > 0 else None,
            nav_true_test=n_te if n_te.size > 0 else None,
        )
        return history

    # Predict nav, calls, dists arrays (length = horizon) for a given fund
    def predict(self, data, fund_id: int):

        fund_df = data[data["fund_id"] == fund_id].copy()
   
        fund_df = fund_df.sort_values("time")
        arr = fund_df[self.feature_cols].values.astype(float)
        if len(arr) < self.window_size:
            raise ValueError(
                f"Not enough history for fund {fund_id}. Need at least {self.window_size} observations."
            )

        nav_prev = fund_df["nav_pct"].values.astype(float)[-1]
        arr_scaled = self.scaler_X.transform(arr[-self.window_size :])
        x = torch.FloatTensor(arr_scaled).unsqueeze(0).to(self.device)
        self.model.eval()
        with torch.no_grad():
            rc_pred, g_pred, b_pred = self.model(x)
            navp_t = torch.tensor([nav_prev], dtype=torch.float32, device=self.device)
            calls_t, dists_t, nav_t = yale_simulate_torch(rc_pred, g_pred, b_pred, navp_t, self.horizon)
        return (
            nav_t.squeeze(0).cpu().numpy(),
            calls_t.squeeze(0).cpu().numpy(),
            dists_t.squeeze(0).cpu().numpy(),
        )


    def simulate_monte_carlo(self, data, fund_id: int, n_scenarios: int = 100):
        """Generate K cash-flow paths by sampling Yale parameters with MC-dropout."""
        fund_df = data[data["fund_id"] == fund_id].copy().sort_values("time")
        if len(fund_df) < self.window_size:
            raise ValueError(
                f"Not enough history for fund {fund_id}. Need at least {self.window_size} observations."
            )

        nav_prev = fund_df["nav_pct"].values.astype(float)[-1]
        arr = fund_df[self.feature_cols].values.astype(float)
        arr_scaled = self.scaler_X.transform(arr[-self.window_size :])
        x = torch.FloatTensor(arr_scaled).unsqueeze(0).to(self.device)

        nav_sims = np.zeros((n_scenarios, self.horizon))
        calls_sims = np.zeros_like(nav_sims)
        dists_sims = np.zeros_like(nav_sims)

        self.model.train()  # enable dropout
        navp_t = torch.tensor([nav_prev], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            for i in range(n_scenarios):
                rc_pred, g_pred, b_pred = self.model(x)
                calls_t, dists_t, nav_t = yale_simulate_torch(rc_pred, g_pred, b_pred, navp_t, self.horizon)
                nav_sims[i] = nav_t.squeeze(0).cpu().numpy()
                calls_sims[i] = calls_t.squeeze(0).cpu().numpy()
                dists_sims[i] = dists_t.squeeze(0).cpu().numpy()
        self.model.eval()
        return nav_sims, calls_sims, dists_sims
