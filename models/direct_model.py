"""Direct PE cash-flow forecasting (RNN/Transformer, optional adversarial)."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm.auto import tqdm
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler


class DirectRNN(nn.Module):
    """PyTorch LSTM/GRU network for direct cash flow prediction"""
    
    def __init__(self, input_size, hidden_size=64, output_size=4, use_gru=False, dropout=0.2):
        super(DirectRNN, self).__init__()
        
        rnn_layer = nn.GRU if use_gru else nn.LSTM

        self.rnn1 = rnn_layer(
            input_size=input_size, 
            hidden_size=hidden_size,
            batch_first=True
        )
        
        self.dropout = nn.Dropout(dropout)
        
        self.rnn2 = rnn_layer(
            input_size=hidden_size, 
            hidden_size=hidden_size//2,
            batch_first=True
        )
        
        self.fc = nn.Linear(hidden_size//2, output_size)
        
    def forward(self, x):
        out, _ = self.rnn1(x)
        out = self.dropout(out)

        out, _ = self.rnn2(out)
        out = out[:, -1, :] 
        
        out = self.fc(out)
        
        return out


class SinusoidalPositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding for sequences."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(0, max_len).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-(np.log(10000.0) / d_model)))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position.float() * div_term)
        pe[:, 1::2] = torch.cos(position.float() * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, D)
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class TransformerDirect(nn.Module):
    """Transformer encoder for direct cash flow prediction.

    Expects inputs of shape (batch, seq_len, input_size). Uses batch_first.
    """

    def __init__(
        self,
        input_size: int,
        out_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_proj = nn.Linear(input_size, d_model)
        self.pos_encoder = SinusoidalPositionalEncoding(d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, F)
        h = self.in_proj(x)
        h = self.pos_encoder(h)
        h = self.encoder(h)  # (B, S, D)
        h = self.dropout(h)
        h = h[:, -1, :]  # last token, consistent with RNN usage
        out = self.fc(h)
        return out


class Discriminator(nn.Module):
    """Simple MLP discriminator operating on the scaled target vector.

    Input dimension equals the generator output dimension (out_dim), i.e.,
    horizon * 3 for component-wise outputs (calls, dists, nav).
    Outputs a single logit per sample for BCEWithLogitsLoss.
    """

    def __init__(self, in_dim: int, hidden_sizes=(256, 128), dropout: float = 0.2):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))  # logit
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, in_dim)
        return self.net(x)


class DirectModelApproach:
    """Predicts horizon cash-flow components."""
    
    def __init__(
        self,
        window_size=20,
        horizon=8,
        use_gru=False,
        early_stopping_patience=10,
        arch: str = "rnn",
        # Transformer hyperparameters (used when arch='transformer')
        transformer_d_model: int = 64,
        transformer_nhead: int = 4,
        transformer_num_layers: int = 2,
        transformer_dim_feedforward: int = 128,
        transformer_dropout: float = 0.1,
        # Adversarial training hyperparameters (default OFF)
        use_adversarial: bool = False,
        lambda_adv: float = 0.1,
        d_hidden_sizes: tuple = (256, 128),
        d_dropout: float = 0.2,
        d_lr: float = 1e-4,
        d_updates: int = 1,
        label_smooth: float = 0.1,
    ):
        self.window_size = window_size
        self.horizon = horizon
        self.use_gru = use_gru
        self.early_stopping_patience = early_stopping_patience
        assert arch in {"rnn", "transformer"}
        self.arch = arch
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.feature_cols = None
        # pool of training residual paths for bootstrap simulation
        self.residual_pool = None

        # Transformer configuration
        self.transformer_d_model = transformer_d_model
        self.transformer_nhead = transformer_nhead
        self.transformer_num_layers = transformer_num_layers
        self.transformer_dim_feedforward = transformer_dim_feedforward
        self.transformer_dropout = transformer_dropout
        
        # Adversarial (discriminator) configuration
        self.use_adversarial = use_adversarial
        self.lambda_adv = lambda_adv
        self.d_hidden_sizes = d_hidden_sizes
        self.d_dropout = d_dropout
        self.d_lr = d_lr
        self.d_updates = d_updates
        self.label_smooth = label_smooth
        self.discriminator = None
        

    def _build_model(self, input_size: int, out_dim: int):
        """Construct the forecasting network according to selected architecture."""
        if self.arch == "rnn":
            return DirectRNN(
                input_size=input_size,
                hidden_size=64,
                output_size=out_dim,
                use_gru=self.use_gru,
            ).to(self.device)
        else:
            return TransformerDirect(
                input_size=input_size,
                out_dim=out_dim,
                d_model=self.transformer_d_model,
                nhead=self.transformer_nhead,
                num_layers=self.transformer_num_layers,
                dim_feedforward=self.transformer_dim_feedforward,
                dropout=self.transformer_dropout,
            ).to(self.device)

    def _eval_loss(self, loader: DataLoader, criterion: nn.Module) -> float:
        """Evaluate average loss over a data loader (on self.device)."""
        self.model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for Xb, yb in loader:
                Xb, yb = [t.to(self.device) for t in (Xb, yb)]
                total += criterion(self.model(Xb), yb).item() * Xb.size(0)
                n += Xb.size(0)
        return total / max(n, 1)

    def make_sequences_unscaled(self, data, fund_ids=None):
        """Create UN-SCALED sequences (X, y) for component-wise targets.

        Used by split-aware training to fit scalers on train only.
        """
        if fund_ids is not None:
            data = data[data['fund_id'].isin(fund_ids)]

        self.feature_cols = ['calls_pct', 'dists_pct', 'nav_pct']
        X_sequences, y_sequences = [], []
        for fund_id in data['fund_id'].unique():
            fund_data = data[data['fund_id'] == fund_id].sort_values('time')
            if len(fund_data) < self.window_size + self.horizon:
                continue
            for i in range(len(fund_data) - self.window_size - self.horizon + 1):
                X_sequences.append(fund_data.iloc[i:i+self.window_size][self.feature_cols].values)
                target_slice = fund_data.iloc[i+self.window_size:i+self.window_size+self.horizon][['calls_pct','dists_pct','nav_pct']].values
                # Always use component-wise flattened targets (calls, dists, nav)
                y_sequences.append(target_slice.flatten())
        if not X_sequences:
            return np.empty((0, self.window_size, 3)), np.empty((0, self.horizon * 3))
        X = np.array(X_sequences)
        y = np.array(y_sequences)
        return X, y
            
    def _train_model(self, X, y, epochs=100, batch_size=32, validation_split=0.2, X_test=None, y_test=None):
        """Train the model with early stopping and learning rate scheduling"""

        dataset = TensorDataset(torch.FloatTensor(X), torch.FloatTensor(y))
        train_size = int((1 - validation_split) * len(dataset))
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, len(dataset) - train_size])
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        out_dim = y.shape[1]
        self.model = self._build_model(X.shape[2], out_dim)
        
        criterion = nn.MSELoss()
        optimizer_g = optim.Adam(self.model.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer_g, patience=5, factor=0.5)
        # Optional adversarial setup
        if self.use_adversarial:
            self.discriminator = Discriminator(
                in_dim=out_dim,
                hidden_sizes=self.d_hidden_sizes,
                dropout=self.d_dropout,
            ).to(self.device)
            bce = nn.BCEWithLogitsLoss()
            optimizer_d = optim.Adam(self.discriminator.parameters(), lr=self.d_lr)
        else:
            self.discriminator = None
        best_val_loss, patience = float('inf'), 0
        best_state = None
        history = {'train_loss': [], 'val_loss': []}
        if X_test is not None and y_test is not None and len(y_test) > 0:
            history['test_loss'] = []
        if self.use_adversarial:
            history['d_loss'] = []
            history['g_mse_loss'] = []
            history['g_adv_loss'] = []
            history['g_total_loss'] = []
        
        for epoch in tqdm(range(epochs), desc="Direct training", leave=False):
            self.model.train()
            train_loss = 0.0
            if self.use_adversarial and self.discriminator is not None:
                self.discriminator.train()
                epoch_d_loss = 0.0
                epoch_g_mse = 0.0
                epoch_g_adv = 0.0
                epoch_g_total = 0.0
                batch_count = 0

            for X_batch, y_batch in train_loader:
                X_batch, y_batch = [t.to(self.device) for t in (X_batch, y_batch)]
                # Forward once per batch
                preds = self.model(X_batch)
                mse_loss = criterion(preds, y_batch)

                if self.use_adversarial and self.discriminator is not None:
                    # Train Discriminator (real vs. fake from current preds)
                    for _ in range(self.d_updates):
                        optimizer_d.zero_grad()
                        real_logits = self.discriminator(y_batch)
                        fake_logits = self.discriminator(preds.detach())
                        real_labels = torch.full_like(real_logits, 1.0 - self.label_smooth)
                        fake_labels = torch.zeros_like(fake_logits)
                        d_loss_real = bce(real_logits, real_labels)
                        d_loss_fake = bce(fake_logits, fake_labels)
                        d_loss = 0.5 * (d_loss_real + d_loss_fake)
                        d_loss.backward()
                        optimizer_d.step()

                    # Train Generator (MSE + adversarial)
                    optimizer_g.zero_grad()
                    for p in self.discriminator.parameters():
                        p.requires_grad = False
                    gen_logits = self.discriminator(preds)
                    gen_real_labels = torch.ones_like(gen_logits)
                    g_adv_loss = bce(gen_logits, gen_real_labels)
                    g_total_loss = mse_loss + self.lambda_adv * g_adv_loss
                    g_total_loss.backward()
                    optimizer_g.step()
                    for p in self.discriminator.parameters():
                        p.requires_grad = True

                    # Logging
                    train_loss += mse_loss.item() * X_batch.size(0)
                    epoch_d_loss += float(d_loss.item())
                    epoch_g_mse += mse_loss.item() * X_batch.size(0)
                    epoch_g_adv += g_adv_loss.item() * X_batch.size(0)
                    epoch_g_total += g_total_loss.item() * X_batch.size(0)
                    batch_count += 1
                else:
                    # Non-adversarial: MSE only
                    optimizer_g.zero_grad()
                    mse_loss.backward()
                    optimizer_g.step()
                    train_loss += mse_loss.item() * X_batch.size(0)

            train_loss /= len(train_loader.dataset)
            history['train_loss'].append(train_loss)

            val_loss = self._eval_loss(val_loader, criterion)
            history['val_loss'].append(val_loss)
            scheduler.step(val_loss)
            # optional test loss per epoch (log BEFORE early-stopping check so lengths match)
            if 'test_loss' in history:
                with torch.no_grad():
                    Xte = torch.FloatTensor(X_test).to(self.device)
                    yte = torch.FloatTensor(y_test).to(self.device)
                    tpred = self.model(Xte)
                    tloss = criterion(tpred, yte).item()
                history['test_loss'].append(tloss)

            if self.use_adversarial and self.discriminator is not None:
                if batch_count > 0:
                    history['d_loss'].append(epoch_d_loss / batch_count)
                    history['g_mse_loss'].append(epoch_g_mse / len(train_loader.dataset))
                    history['g_adv_loss'].append(epoch_g_adv / len(train_loader.dataset))
                    history['g_total_loss'].append(epoch_g_total / len(train_loader.dataset))

            if val_loss < best_val_loss:
                best_val_loss, patience, best_state = val_loss, 0, self.model.state_dict().copy()
            else:
                patience += 1
                if patience >= self.early_stopping_patience:
                    break
        
        if best_state:
            self.model.load_state_dict(best_state)

        # store final epoch losses for reporting
        self.final_train_loss = train_loss
        self.final_val_loss = val_loss
        if 'test_loss' in history and history['test_loss']:
            self.final_test_loss = history['test_loss'][-1]
        # expose history for downstream consumers
        self.history = history
        return history
    
    
    def fit_with_split(self, train_data, test_data, validation_split=0.2, epochs=100, batch_size=32):
        """Fit with temporal train/test split."""

        # Train sequences (UNSCALED)
        X_tr, y_tr = self.make_sequences_unscaled(train_data)
        if X_tr.size == 0:
            raise ValueError("No training sequences available. Check window_size/horizon or data length.")
        # Fit scalers on train only
        X_tr_scaled = self.scaler_X.fit_transform(X_tr.reshape(-1, X_tr.shape[2])).reshape(X_tr.shape)
        self.scaler_y.fit(y_tr)
        y_tr_scaled = self.scaler_y.transform(y_tr)

        # Test sequences: ensure only the final window per fund by preprocessing upstream
        X_te, y_te = self.make_sequences_unscaled(test_data)
        if X_te.size > 0:
            X_te_scaled = self.scaler_X.transform(X_te.reshape(-1, X_te.shape[2])).reshape(X_te.shape)
            y_te_scaled = self.scaler_y.transform(y_te)
        else:
            X_te_scaled, y_te_scaled = None, None

        history = self._train_model(
            X_tr_scaled, y_tr_scaled,
            epochs=epochs, batch_size=batch_size, validation_split=validation_split,
            X_test=X_te_scaled, y_test=y_te_scaled,
        )

        # Build residual pool from train sequences
        self._build_residual_pool(X_tr_scaled, y_tr_scaled)
        
        # Compute a final UN-SCALED test RMSE for interpretability (if test set exists)
        if X_te is not None and X_te.size > 0:
            self.model.eval()
            with torch.no_grad():
                preds_scaled = self.model(torch.FloatTensor(X_te_scaled).to(self.device)).cpu().numpy()
            preds_unscaled_2d = self.scaler_y.inverse_transform(preds_scaled)
            y_true_unscaled_2d = y_te
            rmse_unscaled = float(np.sqrt(np.mean((preds_unscaled_2d - y_true_unscaled_2d) ** 2)))
            self.test_rmse_unscaled = rmse_unscaled
        return history
    
    def predict(self, data, fund_id: int = 0):
        """Return forecasts *per-period* as three arrays (nav, calls, dists)"""

        fund_data = data[data["fund_id"] == fund_id]
        if len(fund_data) < self.window_size:
            raise ValueError(
                f"Not enough data for fund {fund_id}. Need at least {self.window_size} time steps."
            )

        X_input = fund_data.iloc[-self.window_size :][self.feature_cols].values
        X_input_scaled = self.scaler_X.transform(X_input.reshape(-1, X_input.shape[1])).reshape(
            1, self.window_size, -1
        )

        self.model.eval()
        with torch.no_grad():
            y_pred_scaled = self.model(torch.FloatTensor(X_input_scaled).to(self.device)).cpu().numpy()
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled).reshape(self.horizon, 3)

        calls_pred = y_pred[:, 0]
        dists_pred = y_pred[:, 1]
        nav_pred = y_pred[:, 2]
        return nav_pred, calls_pred, dists_pred

    #  Bootstrap residual scenario generator (Baseline-plus-Bootstrap)
    def _build_residual_pool(self, X_scaled: np.ndarray, y_scaled: np.ndarray):
        """Compute residuals on the training windows and store for bootstrap."""
        self.model.eval()
        with torch.no_grad():
            preds_scaled = (
                self.model(torch.FloatTensor(X_scaled).to(self.device)).cpu().numpy()
            )
        # inverse transforms
        y_unscaled = self.scaler_y.inverse_transform(y_scaled)
        preds_unscaled = self.scaler_y.inverse_transform(preds_scaled)
        # residuals shape: (n_samples, horizon, 3)
        residuals = (y_unscaled - preds_unscaled).reshape(-1, self.horizon, 3)
        self.residual_pool = residuals

    def simulate_bootstrap(self, data, fund_id: int, n_scenarios: int = 100):
        """Generate cash-flow scenarios via residual bootstrap."""
        
        if self.residual_pool is None:
            raise RuntimeError("Residual pool not built. Fit the model first.")
        nav_mean, calls_mean, dists_mean = self.predict(data, fund_id)
        mean_mat = np.stack([calls_mean, dists_mean, nav_mean], axis=1)  # (h,3)

        nav_sims = np.zeros((n_scenarios, self.horizon))
        calls_sims = np.zeros_like(nav_sims)
        dists_sims = np.zeros_like(nav_sims)

        n_pool = self.residual_pool.shape[0]
        for i in range(n_scenarios):
            idx = np.random.randint(0, n_pool)
            residual = self.residual_pool[idx]  # (h,3)
            scenario = mean_mat + residual
            calls_sims[i] = scenario[:, 0]
            dists_sims[i] = scenario[:, 1]
            nav_sims[i]   = scenario[:, 2]
        return nav_sims, calls_sims, dists_sims
