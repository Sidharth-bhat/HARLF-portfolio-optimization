#!/usr/bin/env python3
"""
Test GDELT GKG download and content verification
"""

import sys
sys.path.append('src')

from gdelt_sentiment_collector import GDELTSentimentCollector

def test_download():
    collector = GDELTSentimentCollector()
    
    # Test with a recent date
    test_date = "20241201000000"  # December 1, 2024
    
    print(f"Testing GDELT download for {test_date}...")
    
    # Download sample file
    gkg_df = collector.download_gkg_file(test_date)
    
    if gkg_df is None:
        print("[FAILED] Download failed")
        return False
    
    print(f"[SUCCESS] Download successful!")
    print(f"Data shape: {gkg_df.shape}")
    print(f"Columns: {list(gkg_df.columns)}")
    
    # Check content
    print("\n=== Sample Data ===")
    print(gkg_df.head())
    
    # Check themes column
    print(f"\n=== Themes Sample ===")
    themes_sample = gkg_df['Themes'].dropna().head(3)
    for i, theme in enumerate(themes_sample):
        print(f"{i+1}. {theme[:100]}...")
    
    # Check tone column
    print(f"\n=== Tone Sample ===")
    tone_sample = gkg_df['Tone'].dropna().head(5)
    for i, tone in enumerate(tone_sample):
        print(f"{i+1}. {tone}")
    
    # Test filtering for US stock market
    print(f"\n=== Testing Asset Filter (^GSPC) ===")
    us_sentiment = collector.filter_asset_sentiment(gkg_df, '^GSPC')
    print(f"US Stock Market Sentiment: {us_sentiment}")
    
    # Test filtering for Gold
    print(f"\n=== Testing Asset Filter (GC=F) ===")
    gold_sentiment = collector.filter_asset_sentiment(gkg_df, 'GC=F')
    print(f"Gold Sentiment: {gold_sentiment}")
    
    return True

if __name__ == "__main__":
    success = test_download()
    if success:
        print("\n[SUCCESS] GDELT download test completed successfully!")
    else:
        print("\n[FAILED] GDELT download test failed!")