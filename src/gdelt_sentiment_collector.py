import pandas as pd
import requests
import zipfile
import io
from datetime import datetime, timedelta
import os

class GDELTSentimentCollector:
    """GDELT GKG-based sentiment collector for true news sentiment"""
    
    def __init__(self):
        # Asset mapping to GDELT location/theme filters
        self.asset_filters = {
            '^GSPC': {'locations': ['United States', 'US'], 'themes': ['ECON_STOCKMARKET']},
            '^IXIC': {'locations': ['United States', 'US'], 'themes': ['ECON_NASDAQ', 'ECON_STOCKMARKET']},
            '^DJI': {'locations': ['United States', 'US'], 'themes': ['ECON_DOW_JONES', 'ECON_STOCKMARKET']},
            '^FCHI': {'locations': ['France', 'FR'], 'themes': ['ECON_STOCKMARKET']},
            '^FTSE': {'locations': ['United Kingdom', 'GB'], 'themes': ['ECON_STOCKMARKET']},
            '^STOXX50E': {'locations': ['Europe', 'EU'], 'themes': ['ECON_STOCKMARKET']},
            '^HSI': {'locations': ['Hong Kong', 'HK'], 'themes': ['ECON_STOCKMARKET']},
            '000001.SS': {'locations': ['China', 'CN'], 'themes': ['ECON_STOCKMARKET']},
            '^BSESN': {'locations': ['India', 'IN'], 'themes': ['ECON_STOCKMARKET']},
            '^NSEI': {'locations': ['India', 'IN'], 'themes': ['ECON_STOCKMARKET']},
            '^KS11': {'locations': ['South Korea', 'KR'], 'themes': ['ECON_STOCKMARKET']},
            'GC=F': {'locations': [], 'themes': ['ECON_GOLD', 'ECON_COMMODITIES']},
            'SI=F': {'locations': [], 'themes': ['ECON_SILVER', 'ECON_COMMODITIES']},
            'CL=F': {'locations': [], 'themes': ['ECON_OIL', 'ECON_COMMODITIES']}
        }
    
    def download_gkg_file(self, date_str):
        """Download GDELT GKG file for specific date"""
        url = f"http://data.gdeltproject.org/gdeltv2/{date_str}.gkg.csv.zip"
        
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # Extract CSV from zip
            with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                csv_filename = f"{date_str}.gkg.csv"
                with z.open(csv_filename) as f:
                    # Read CSV with encoding handling
                    df = pd.read_csv(f, sep='\t', header=None, usecols=[1, 7, 15], 
                                   names=['Date', 'Themes', 'Tone'],
                                   encoding='utf-8', encoding_errors='ignore',
                                   on_bad_lines='skip')
            
            return df
            
        except Exception as e:
            print(f"Failed to download {date_str}: {e}")
            return None
    
    def filter_asset_sentiment(self, gkg_df, asset):
        """Filter GKG data for specific asset and extract sentiment"""
        if gkg_df is None or gkg_df.empty:
            return None
        
        filters = self.asset_filters.get(asset, {})
        locations = filters.get('locations', [])
        themes = filters.get('themes', [])
        
        # Filter by themes
        theme_mask = pd.Series(False, index=gkg_df.index)
        for theme in themes:
            theme_mask |= gkg_df['Themes'].str.contains(theme, na=False)
        
        filtered_df = gkg_df[theme_mask].copy()
        
        if filtered_df.empty:
            return None
        
        # Extract tone scores (format: "tone1,tone2,tone3,...")
        tone_scores = []
        for tone_str in filtered_df['Tone'].dropna():
            try:
                # First value in tone string is average tone
                tone_val = float(str(tone_str).split(',')[0])
                if -100 <= tone_val <= 100:  # Valid tone range
                    tone_scores.append(tone_val)
            except:
                continue
        
        if not tone_scores:
            return None
        
        # Return average sentiment normalized to [-1, 1]
        avg_sentiment = sum(tone_scores) / len(tone_scores) / 100
        return max(-1, min(1, avg_sentiment))
    
    def collect_monthly_sentiment(self, start_date="2022-01-01", end_date="2024-12-31"):
        """Collect monthly sentiment for all assets"""
        print("Starting GDELT GKG sentiment collection...")
        
        # Load assets from price data
        try:
            price_data = pd.read_csv('data/processed/normalized_prices.csv', index_col=0, parse_dates=True)
            assets = price_data.columns.tolist()
        except:
            assets = list(self.asset_filters.keys())
        
        # Generate date range (sample every 7 days to reduce API calls)
        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")
        
        monthly_sentiment = {}
        
        # Process data monthly
        current_date = start.replace(day=1)  # Start of month
        
        while current_date <= end:
            month_str = current_date.strftime("%Y-%m")
            print(f"Processing {month_str}...")
            
            monthly_scores = {}
            
            # Sample 3 days per month to get representative sentiment
            sample_days = [1, 15, 28]  # Beginning, middle, end of month
            
            for day in sample_days:
                try:
                    sample_date = current_date.replace(day=min(day, 28))
                    date_str = sample_date.strftime("%Y%m%d") + "000000"
                    
                    # Download GKG file
                    gkg_df = self.download_gkg_file(date_str)
                    
                    if gkg_df is not None:
                        # Extract sentiment for each asset
                        for asset in assets:
                            sentiment = self.filter_asset_sentiment(gkg_df, asset)
                            if sentiment is not None:
                                if asset not in monthly_scores:
                                    monthly_scores[asset] = []
                                monthly_scores[asset].append(sentiment)
                
                except Exception as e:
                    print(f"Error processing {sample_date}: {e}")
                    continue
            
            # Average sentiment for the month
            for asset in assets:
                if asset in monthly_scores and monthly_scores[asset]:
                    avg_sentiment = sum(monthly_scores[asset]) / len(monthly_scores[asset])
                    if asset not in monthly_sentiment:
                        monthly_sentiment[asset] = {}
                    monthly_sentiment[asset][month_str] = avg_sentiment
            
            # Move to next month
            if current_date.month == 12:
                current_date = current_date.replace(year=current_date.year + 1, month=1)
            else:
                current_date = current_date.replace(month=current_date.month + 1)
        
        # Convert to DataFrame
        sentiment_df = pd.DataFrame(monthly_sentiment)
        sentiment_df.index = pd.to_datetime(sentiment_df.index)
        sentiment_df = sentiment_df.fillna(0)  # Fill missing values
        
        # Save results
        os.makedirs('data/processed', exist_ok=True)
        sentiment_df.to_csv('data/processed/gdelt_sentiment_monthly.csv')
        
        print(f"GDELT sentiment collection complete: {sentiment_df.shape}")
        print(f"Sentiment range: {sentiment_df.min().min():.3f} to {sentiment_df.max().max():.3f}")
        
        return sentiment_df

def main():
    collector = GDELTSentimentCollector()
    sentiment_data = collector.collect_monthly_sentiment()
    return sentiment_data

if __name__ == "__main__":
    sentiment_data = main()