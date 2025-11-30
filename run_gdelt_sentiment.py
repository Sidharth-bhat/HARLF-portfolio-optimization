#!/usr/bin/env python3
"""
GDELT GKG sentiment collection for HARLF trading system
"""

import sys
import os
sys.path.append('src')

from gdelt_sentiment_collector import GDELTSentimentCollector
import pandas as pd

def main():
    print("=== HARLF GDELT Sentiment Collection ===")
    
    # Create directories
    os.makedirs('data/processed', exist_ok=True)
    
    # Initialize GDELT collector
    collector = GDELTSentimentCollector()
    
    # Collect monthly sentiment data
    print("Collecting GDELT news sentiment...")
    sentiment_data = collector.collect_monthly_sentiment()
    
    # Try to combine with price data
    try:
        print("Loading price data...")
        price_data = pd.read_csv('data/processed/normalized_prices.csv', index_col=0, parse_dates=True)
        
        # Resample price data to monthly
        monthly_prices = price_data.resample('M').last()
        
        # Align sentiment data with price data
        aligned_sentiment = sentiment_data.reindex(monthly_prices.index, method='ffill')
        
        # Combine datasets
        combined_data = pd.concat([monthly_prices, aligned_sentiment.add_suffix('_sentiment')], axis=1)
        
        # Save combined dataset
        combined_data.to_csv('data/processed/monthly_training_data.csv')
        
        print(f"\n=== SUCCESS ===")
        print(f"Monthly training data shape: {combined_data.shape}")
        print(f"Price features: {len(monthly_prices.columns)}")
        print(f"Sentiment features: {len(aligned_sentiment.columns)}")
        print(f"Date range: {combined_data.index.min()} to {combined_data.index.max()}")
        print(f"Files created:")
        print(f"  - data/processed/gdelt_sentiment_monthly.csv")
        print(f"  - data/processed/monthly_training_data.csv")
        
        return combined_data
        
    except FileNotFoundError:
        print("Price data not found. Sentiment data saved separately.")
        return sentiment_data
    except Exception as e:
        print(f"Error combining data: {e}")
        return sentiment_data

if __name__ == "__main__":
    result = main()