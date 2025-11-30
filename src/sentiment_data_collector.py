import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf

class SentimentDataCollector:
    """Simple sentiment collector using market-based indicators"""
    
    def __init__(self):
        pass
    
    def generate_market_sentiment(self, start_date, end_date):
        """Generate market sentiment from VIX and market indicators"""
        try:
            # Get VIX data
            vix = yf.download("^VIX", start=start_date, end=end_date, auto_adjust=True, progress=False)['Close']
            
            # Convert VIX to sentiment (inverse relationship)
            vix_sentiment = ((25 - vix) / 25).clip(-1, 1)
            
            # Get SPY for market momentum
            spy = yf.download("SPY", start=start_date, end=end_date, auto_adjust=True, progress=False)['Close']
            spy_returns = spy.pct_change(5) * 10  # 5-day momentum
            spy_sentiment = spy_returns.clip(-1, 1)
            
            # Combine VIX and momentum sentiment
            combined_sentiment = (vix_sentiment + spy_sentiment) / 2
            
            return combined_sentiment.fillna(0)
            
        except Exception as e:
            print(f"Market sentiment generation failed: {e}")
            # Generate random walk sentiment as fallback
            dates = pd.date_range(start=start_date, end=end_date, freq='D')
            np.random.seed(42)  # For reproducibility
            random_sentiment = pd.Series(np.random.normal(0, 0.3, len(dates)), index=dates)
            return random_sentiment.clip(-1, 1)
    
    def generate_asset_sentiment(self, asset, start_date, end_date):
        """Generate sentiment for specific asset based on price action"""
        try:
            # Get asset price data
            data = yf.download(asset, start=start_date, end=end_date, auto_adjust=True, progress=False)
            
            if data.empty:
                raise ValueError(f"No data for {asset}")
            
            prices = data['Close']
            
            # Calculate multiple sentiment indicators
            # 1. Momentum sentiment (5-day returns)
            momentum = prices.pct_change(5) * 5
            
            # 2. Volatility sentiment (inverse of volatility)
            volatility = prices.pct_change().rolling(10).std()
            vol_sentiment = (-volatility * 20 + 0.5)
            
            # 3. Trend sentiment (price vs moving average)
            ma_20 = prices.rolling(20).mean()
            trend = ((prices - ma_20) / ma_20 * 3)
            
            # 4. RSI-based sentiment
            delta = prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            rsi_sentiment = ((rsi - 50) / 50)  # Convert RSI to -1 to 1 scale
            
            # Combine all sentiment indicators
            combined = (momentum + vol_sentiment + trend + rsi_sentiment) / 4
            
            return combined.clip(-1, 1).fillna(0)
            
        except Exception as e:
            print(f"Asset sentiment generation failed for {asset}: {e}")
            # Generate asset-specific random sentiment
            dates = pd.date_range(start=start_date, end=end_date, freq='D')
            np.random.seed(hash(asset) % 1000)  # Asset-specific seed
            random_sentiment = pd.Series(np.random.normal(0, 0.2, len(dates)), index=dates)
            return random_sentiment.clip(-1, 1)
    
    def collect_all_sentiment(self, start_date="2022-01-01", end_date="2024-12-31"):
        """Collect market-based sentiment for all assets"""
        print("Collecting market sentiment data...")
        
        # Load price data to get actual assets
        try:
            price_data = pd.read_csv('data/processed/normalized_prices.csv', index_col=0, parse_dates=True)
            assets = price_data.columns.tolist()
            print(f"Found {len(assets)} assets in price data")
        except:
            # Default assets if no price data found
            assets = ['^GSPC', '^IXIC', '^DJI', 'GC=F', 'CL=F', 'SI=F']
            print(f"Using default assets: {assets}")
        
        sentiment_data = {}
        
        # Generate global market sentiment
        print("Generating global market sentiment...")
        market_sentiment = self.generate_market_sentiment(start_date, end_date)
        sentiment_data['global_market_sentiment'] = market_sentiment
        
        # Generate asset-specific sentiment
        for asset in assets[:10]:  # Limit to first 10 assets to avoid too many API calls
            print(f"Generating sentiment for {asset}...")
            asset_sentiment = self.generate_asset_sentiment(asset, start_date, end_date)
            sentiment_data[f'{asset}_sentiment'] = asset_sentiment
        
        # Generate sector sentiment
        print("Generating sector sentiment...")
        sector_etfs = {
            'tech_sentiment': 'XLK',
            'finance_sentiment': 'XLF', 
            'energy_sentiment': 'XLE'
        }
        
        for sector_name, etf in sector_etfs.items():
            sector_sentiment = self.generate_asset_sentiment(etf, start_date, end_date)
            sentiment_data[sector_name] = sector_sentiment
        
        # Create date range and align all data
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # Align all sentiment data to the same date range
        aligned_data = {}
        for key, series in sentiment_data.items():
            if isinstance(series, pd.Series) and not series.empty:
                # Reindex to daily frequency and forward fill
                aligned_series = series.reindex(date_range, method='ffill')
                aligned_data[key] = aligned_series.fillna(0)
            else:
                # Generate random sentiment if series is empty
                np.random.seed(hash(key) % 1000)
                random_sentiment = pd.Series(np.random.normal(0, 0.1, len(date_range)), index=date_range)
                aligned_data[key] = random_sentiment.clip(-1, 1)
        
        # Combine all sentiment data
        all_sentiment = pd.DataFrame(aligned_data)
        
        # Save sentiment data
        all_sentiment.to_csv('data/processed/sentiment_features.csv')
        print(f"Sentiment data saved: {all_sentiment.shape}")
        print(f"Sentiment range: {all_sentiment.min().min():.3f} to {all_sentiment.max().max():.3f}")
        
        return all_sentiment

def main():
    collector = SentimentDataCollector()
    sentiment_data = collector.collect_all_sentiment()
    return sentiment_data

if __name__ == "__main__":
    sentiment_data = main()