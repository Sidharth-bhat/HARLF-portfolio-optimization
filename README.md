# HARLF – Hierarchical Reinforcement Learning for Portfolio Optimization

This repository implements a **hierarchical reinforcement learning (HRL)** framework for multi-asset portfolio optimization. The system combines:

- Market data (prices, returns, technical features)  
- News / event-driven sentiment features  
- A hierarchy of RL agents (base → meta → super-agent)  

The goal is to learn trading policies that maximize **risk-adjusted returns** under **transaction costs** and realistic portfolio constraints.

> ⚠️ This project is for **research and educational purposes only** and must **not** be used for live trading or financial advice.

---

## 🎯 High-Level Idea

Traditional single-agent RL for trading often struggles with:

- Noisy financial time series  
- Multiple conflicting signals (technical, sentiment, macro)  
- Different decision horizons (short vs long term)

HARLF uses a **three-tier hierarchy**:

1. **Base Agents**  
   - Trained on different feature sets (e.g., purely quantitative vs sentiment-augmented).  
   - Learn low-level trading behaviors for individual assets or portfolios.

2. **Meta Agents**  
   - Operate on the outputs of base agents.  
   - Learn how to select/weight base agents under different market regimes.

3. **Super Agent**  
   - Top-level controller that allocates capital across meta-agents.  
   - Learns when to rely on which meta-strategy (e.g., risk-on vs risk-off regimes).

The final policy is a **hierarchical ensemble** that tries to be more robust than any single RL strategy.

---

## 🧱 Project Structure

```text
HARLF-portfolio-optimization/
├─ models/
│  └─ base_agents/          # Saved RL base agent models (ignored in git if large)
│
├─ notebooks/
│  ├─ 01_data_preprocessing.ipynb   # Build training dataset, features, normalisation
│  ├─ 02_ModelTraining.ipynb        # Train base agents, meta-agents, super-agent
│  └─ 03_Evaluation.ipynb           # Backtesting, plots, basic metrics
│
├─ results/
│  └─ harlf_super_agent_backtest.csv  # Example backtest output (portfolio values)
│
├─ src/
│  ├─ rl_environment.py       # Custom Gymnasium trading environment
│  ├─ sentiment_data_collector.py  # Market-based sentiment via VIX / indices
│  ├─ gdelt_sentiment_collector.py # GDELT-based news/event sentiment
│  └─ (other utility modules)
│
├─ README.md                  # This file (project overview)
├─ README_sentiment.md        # Extra details on the sentiment pipeline
├─ aboutthestuffs.md          # Additional project notes / design decisions
├─ requirements.txt           # Minimal Python dependencies
├─ run_gdelt_sentiment.py     # Script to download / build GDELT sentiment data
├─ setup_paths.py             # Helper to configure import paths
└─ test_gdelt_download.py     # Quick test for GDELT sentiment collection
