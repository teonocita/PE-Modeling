"""Data preprocessing for PE fund data (returns [fund_id, time, calls_pct, dists_pct, nav_pct])."""

import os
import numpy as np
import pandas as pd
from datetime import datetime


REQUIRED_RAW_COLS = {'Fund_Id', 'Called_Pcent', 'Distr_DPI_Pcent', 'Value_RVPI_Pcent'}
DEFAULT_PERFORMANCE_FILE = 'performance.csv'


class PEDataProcessor:
    """Processor for real PE fund data."""
    
    def __init__(self, data_dir='./PE_data', min_quarters=12, min_funds=10, performance_file: str = DEFAULT_PERFORMANCE_FILE):
        """Initialize processor with directory and basic filtering params."""
        self.data_dir = data_dir
        self.min_quarters = min_quarters
        self.min_funds = min_funds
        self.performance_file = performance_file
        self.performance_data = None
        
    def load_data(self):
        """Load PE data from an explicitly named CSV in data_dir."""

        path = os.path.join(self.data_dir, self.performance_file)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Expected performance CSV not found: {path}. "
                "Rename your file to this name or pass performance_file explicitly."
            )
        self.performance_data = pd.read_csv(path)
        return self

    def _parse_dates(self, df):
        """Convert date strings to datetime objects."""
        if 'Date_Reported' in df.columns:
            df['Date_Reported'] = pd.to_datetime(df['Date_Reported'])
        return df
    
    def _preprocess_values(self, df):
        """Normalize quarterly flows, fix units, and cap to reasonable ranges."""
       
        # Per-fund unit detection & rescaling 
        if 'fund_id' in df.columns:
            sub_cols = ['calls_pct', 'dists_pct', 'nav_pct']
            for fid, g in df.groupby('fund_id'):
                # robust max over the three columns
                sub_max = g[sub_cols].max().max()
                if sub_max > 800:  # basis-points (0–10 000)
                    df.loc[df['fund_id'] == fid, sub_cols] = g[sub_cols] / 10000.0
                elif sub_max > 20:  # whole percent (0–100)
                    df.loc[df['fund_id'] == fid, sub_cols] = g[sub_cols] / 100.0

        # Early-history filter to keep funds near inception
        if 'time' in df.columns and 'fund_id' in df.columns:
            df = df.sort_values(['fund_id', 'time'])
            first_obs = df.groupby('fund_id').head(1).copy()
            keep_funds = first_obs[
                (first_obs['calls_pct'] <= 0.05) & (first_obs['time'] <= 8)
            ]['fund_id']
            df = df[df['fund_id'].isin(keep_funds)]

        # Convert cumulative percentages to per-quarter flows before any capping
        if 'time' in df.columns:
            # Ensure chronological order per fund
            df = df.sort_values(['fund_id', 'time'])
            for flow_col in ('calls_pct', 'dists_pct'):
                if flow_col in df.columns:
                    df[flow_col] = df.groupby('fund_id')[flow_col].diff().fillna(df[flow_col])
                    # Guard against negative diffs from data quirks/corrections
                    df[flow_col] = df[flow_col].clip(lower=0)

        # Apply reasonable caps aligned with academic paper ranges
        if 'calls_pct' in df.columns:
            # Dynamic cap based on 99th percentile, max 20%
            upper_limit = min(0.20, df['calls_pct'].quantile(0.99))
            df['calls_pct'] = np.clip(df['calls_pct'], 0, upper_limit)
            
        if 'dists_pct' in df.columns:
            # Dynamic cap for distributions (99th percentile, max 25%)
            upper_limit = min(0.25, df['dists_pct'].quantile(0.99))
            df['dists_pct'] = np.clip(df['dists_pct'], 0, upper_limit)
            
        if 'nav_pct' in df.columns:
            # NAV rarely exceeds 120% of commitment
            upper_limit = 1.20  # 120% of commitment
            df['nav_pct'] = np.clip(df['nav_pct'], -0.05, upper_limit)  
        
        return df
    
    def _calculate_fund_age(self, df):
        """Calculate fund age in quarters since inception (vintage year)."""

        if 'Date_Reported' in df.columns and 'Vintage' in df.columns:
            # Create inception date (assume January 1st of vintage year)
            df['Inception_Date'] = df['Vintage'].apply(lambda x: datetime(int(x), 1, 1))
            
            # Calculate age in days then convert to YEARS (consistent with plotting)
            df['Age_Days'] = (df['Date_Reported'] - df['Inception_Date']).dt.days
            df['time'] = df['Age_Days'] / 365.25  # Convert to years
            
            # Clean up temporary columns
            df = df.drop(['Inception_Date', 'Age_Days'], axis=1)
        return df
    
    def _interpolate_missing_values(self, group_df):
        """Interpolate per-fund time series using simple linear interpolation with edge fills."""
        group_df = group_df.sort_values('time')
        for col in ['calls_pct', 'dists_pct', 'nav_pct']:
            if col in group_df.columns:
                group_df[col] = (
                    group_df[col]
                    .interpolate(method='linear')
                    .fillna(method='ffill')
                    .fillna(method='bfill')
                )
        return group_df
    
    def preprocess(self):
        """Preprocess the data to match the format expected by the models."""
        if self.performance_data is None:
            raise ValueError("Data must be loaded first using load_data()")
        
        df = self._parse_dates(self.performance_data.copy())
        
        if REQUIRED_RAW_COLS.issubset(df.columns):
            df = df.rename(columns={
                'Fund_Id': 'fund_id',
                'Called_Pcent': 'calls_pct',
                'Distr_DPI_Pcent': 'dists_pct',
                'Value_RVPI_Pcent': 'nav_pct'
            })
        else:
            missing = REQUIRED_RAW_COLS.difference(df.columns)
            raise ValueError(f"Could not identify required columns. Missing: {sorted(list(missing))}")
            
        if 'time' not in df.columns:
            df = self._calculate_fund_age(df)
            
        df = self._preprocess_values(df)
        
        required_columns = ['fund_id', 'time', 'calls_pct', 'dists_pct', 'nav_pct']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        df = df[required_columns]
        
        fund_counts = df.groupby('fund_id').size()
        sufficient_funds = fund_counts[fund_counts >= self.min_quarters].index
        
        # Keep only funds with sufficient history
        df = df[df['fund_id'].isin(sufficient_funds)]
        
        # Handle missing values by interpolation within each fund's time series
        df = df.groupby('fund_id').apply(self._interpolate_missing_values).reset_index(drop=True)
        
        # Convert fund_id to integer for consistency with simulated data
        df['fund_id'] = df['fund_id'].astype(int)
        
        return df

def load_real_pe_data(min_quarters=12, min_funds=10, performance_file: str = DEFAULT_PERFORMANCE_FILE):
    """Return preprocessed real PE data as DataFrame [fund_id, time, calls_pct, dists_pct, nav_pct]."""
    return (
        PEDataProcessor(min_quarters=min_quarters, min_funds=min_funds, performance_file=performance_file)
        .load_data()
        .preprocess()
    )


def _temporal_split(data: pd.DataFrame, window_size: int, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-fund temporal split used consistently in training and tests.

    Train: all but the last `horizon` rows.
    Test: the last `(window_size + horizon)` rows, yields exactly 1 sliding window per fund.
    """
    train_parts, test_parts = [], []
    for fid, fund_df in data.groupby("fund_id"):
        fund_df = fund_df.sort_values("time")
        n = len(fund_df)
        if n >= window_size + horizon:
            train_parts.append(fund_df.iloc[: n - horizon])
            test_parts.append(fund_df.iloc[n - (window_size + horizon) :])
        else:
            train_parts.append(fund_df)
    train_data = pd.concat(train_parts, ignore_index=True)
    test_data = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame(columns=data.columns)
    return train_data, test_data