import gymnasium as gym
import numpy as np
import pandas as pd

class PortfolioEnv(gym.Env):
    """
    A custom RL environment for portfolio optimization.
    """

    def __init__(self, data_df, initial_capital=100000):
        super().__init__()

        self.df = data_df.fillna(0).clip(-1e6, 1e6).copy()
        self.initial_capital = initial_capital

        # Identify columns
        self.return_cols = [col for col in self.df.columns if '_return' in col]
        self.feature_cols = [col for col in self.df.columns if '_return' not in col]

        self.n_assets = len(self.return_cols)
        self.n_features = len(self.feature_cols)

        # --- Spaces ---
        self.action_space = gym.spaces.Box(low=0, high=1, shape=(self.n_assets + 1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.n_features,), dtype=np.float32)

        self.reset()

    def _get_obs(self):
        obs = self.df[self.feature_cols].iloc[self.current_step].values.astype(np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)

    def _get_returns(self):
        rets = self.df[self.return_cols].iloc[self.current_step].values.astype(np.float32)
        return np.nan_to_num(rets, nan=0.0, posinf=0.0, neginf=0.0)

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.portfolio_value = self.initial_capital
        self.portfolio_history = [self.initial_capital]
        return self._get_obs(), {}

    def step(self, action):
        # 1. Normalize weights safely
        weights = np.nan_to_num(np.array(action, dtype=np.float32))
        weights = weights / (np.sum(weights) + 1e-8)

        # 2. Calculate returns
        asset_returns = self._get_returns()
        full_returns = np.append(asset_returns, 0.0)  # cash has 0 return

        monthly_return = np.dot(weights, full_returns)
        monthly_return = np.clip(monthly_return, -1.0, 1.0)  # avoid extremes

        # 3. Update portfolio
        self.portfolio_value *= (1 + monthly_return)
        self.portfolio_value = np.nan_to_num(self.portfolio_value, nan=self.initial_capital)
        self.portfolio_history.append(self.portfolio_value)

        # 4. Reward
        reward = self._calculate_reward()

        # 5. Step forward
        self.current_step += 1
        terminated = self.current_step >= len(self.df) - 1
        truncated = False

        next_obs = self._get_obs() if not terminated else np.zeros(self.observation_space.shape, dtype=np.float32)
        return next_obs, reward, terminated, truncated, {}

    def _calculate_reward(self):
        history_window = np.array(self.portfolio_history[-12:], dtype=np.float32)
        if len(history_window) < 2:
            return 0.0

        # ROI
        roi = (self.portfolio_value / self.portfolio_history[-2]) - 1
        roi = np.nan_to_num(roi, nan=0.0)

        # Volatility
        returns = (history_window[1:] / (history_window[:-1] + 1e-8)) - 1
        returns = np.nan_to_num(returns, nan=0.0)
        volatility = np.std(returns)

        # Drawdown
        peak = np.maximum.accumulate(history_window)
        peak = np.where(peak == 0, 1e-8, peak)
        drawdown = (history_window - peak) / peak
        max_drawdown = np.min(drawdown)

        # Coefficients (tunable)
        alpha_1, alpha_2, alpha_3 = 1.0, 2.0, 0.5

        reward = (alpha_1 * roi) + (alpha_2 * max_drawdown) - (alpha_3 * volatility)
        return float(np.nan_to_num(reward, nan=0.0))
