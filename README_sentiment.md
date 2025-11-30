# Sentiment Data Collection for HARLF

## Quick Start

1. **Activate your virtual environment:**
   ```bash
   harlf\Scripts\activate
   ```

2. **Run sentiment collection:**
   ```bash
   python run_sentiment_collection.py
   ```

3. **Or use the notebook:**
   ```bash
   jupyter notebook notebooks/sentiment_collection.ipynb
   ```

## What it does

- Collects **VIX-based market sentiment** (fear/greed indicator)
- Generates **sector sentiment** from ETF performance (financials, technology, energy)
- Creates **asset-specific sentiment** from price action patterns
- Combines everything into a **training dataset**

## Output Files

- `data/processed/sentiment_features.csv` - All sentiment features
- `data/processed/training_data.csv` - Combined price + sentiment data for training

## Features Generated

- `market_sentiment` - VIX-based market fear/greed (-1 to 1)
- `financials_sentiment` - Financial sector performance
- `technology_sentiment` - Tech sector performance  
- `energy_sentiment` - Energy sector performance
- `{ASSET}_sentiment` - Individual asset sentiment for each of your 14 assets

## Ready for Training

The `training_data.csv` file contains both your normalized price data and sentiment features, ready to feed into your HARLF model.