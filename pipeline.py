"""
pipeline.py — Crypto News Sentiment & Bitcoin Price Direction Predictor
=======================================================================
Production-ready script that runs the full pipeline end-to-end:

  1. Fetch Bitcoin price data from CoinGecko
  2. Scrape crypto news from Hacker News (Algolia API)
  3. Run VADER sentiment analysis on headlines
  4. Engineer features
  5. Train & evaluate ML models
  6. Print a today's prediction

Usage:
    python pipeline.py                   # full pipeline, 90 days back
    python pipeline.py --days 180        # more training data
    python pipeline.py --predict-only    # skip training, load saved model

Author: maheshgadi-ai
"""

import argparse
import os
import time
import warnings
import pickle
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

warnings.filterwarnings("ignore")

# ── Constants ───────────────────────────────────────────────────────────────
DATA_DIR   = "data"
MODEL_PATH = os.path.join(DATA_DIR, "model.pkl")
RANDOM_STATE = 42

FEATURES = [
    "avg_sentiment", "weighted_sentiment", "positive_ratio", "negative_ratio",
    "sentiment_std", "news_count", "total_points", "avg_points", "total_comments",
    "momentum_7d", "momentum_14d", "volatility_7d", "volatility_30d",
    "price_to_ma7", "daily_return", "volume_change", "day_of_week",
]

# ── Data Collection ──────────────────────────────────────────────────────────

def fetch_bitcoin_prices(days: int) -> pd.DataFrame:
    """Fetch daily BTC/USD price + volume from CoinGecko free API."""
    print(f"[1/5] Fetching {days} days of Bitcoin prices from CoinGecko...")
    url = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
    params = {"vs_currency": "usd", "days": str(days), "interval": "daily"}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()

    df = pd.DataFrame(data["prices"], columns=["timestamp", "price"])
    df["date"] = pd.to_datetime(df["timestamp"], unit="ms").dt.normalize()
    df_vol  = pd.DataFrame(data["total_volumes"], columns=["timestamp", "volume"])
    df_mcap = pd.DataFrame(data["market_caps"],   columns=["timestamp", "market_cap"])
    df = df.merge(df_vol[["timestamp","volume"]],       on="timestamp")
    df = df.merge(df_mcap[["timestamp","market_cap"]], on="timestamp")
    df = df[["date","price","volume","market_cap"]].drop_duplicates("date").sort_values("date")
    print(f"    → {len(df)} price records ({df['date'].min().date()} → {df['date'].max().date()})")
    return df.reset_index(drop=True)


def fetch_hn_stories(days: int, max_pages: int = 8) -> pd.DataFrame:
    """
    Scrape Bitcoin/crypto stories from Hacker News via Algolia search_by_date API.
    Uses search_by_date + client-side date filtering (avoids numericFilters issues).
    """
    print(f"[2/5] Scraping Hacker News crypto stories ({days} days)...")
    cutoff_dt = datetime.now() - timedelta(days=days)
    queries   = ["bitcoin", "crypto", "ethereum", "cryptocurrency"]
    seen_ids  = set()
    all_hits  = []

    for query in queries:
        for page in range(max_pages):
            try:
                r = requests.get(
                    "https://hn.algolia.com/api/v1/search_by_date",
                    params={"query": query, "tags": "story",
                            "hitsPerPage": 100, "page": page},
                    timeout=20,
                )
                r.raise_for_status()
                hits = r.json().get("hits", [])
            except Exception as e:
                print(f"    '{query}' page {page}: error — {e}")
                break

            if not hits:
                break

            past_cutoff = False
            for h in hits:
                try:
                    created = datetime.fromtimestamp(h["created_at_i"])
                except Exception:
                    continue
                if created < cutoff_dt:
                    past_cutoff = True
                    break
                sid = h.get("objectID")
                if sid and sid not in seen_ids:
                    seen_ids.add(sid)
                    all_hits.append(h)

            if past_cutoff:
                break
            time.sleep(0.2)

    records = []
    for h in all_hits:
        title = h.get("title") or h.get("story_title")
        if not title:
            continue
        try:
            date = pd.Timestamp.fromtimestamp(h["created_at_i"], tz="UTC").normalize().tz_localize(None)
        except Exception:
            continue
        records.append({
            "story_id"    : h.get("objectID"),
            "title"       : title,
            "date"        : date,
            "points"      : h.get("points") or 0,
            "num_comments": h.get("num_comments") or 0,
        })

    if not records:
        raise ValueError("No stories fetched — check your internet connection.")
    df = pd.DataFrame(records).drop_duplicates("story_id").sort_values("date")
    print(f"    → {len(df)} news stories ({df['date'].min().date()} → {df['date'].max().date()})")
    return df.reset_index(drop=True)


# ── Feature Engineering ──────────────────────────────────────────────────────

def build_features(df_prices: pd.DataFrame, df_news: pd.DataFrame) -> pd.DataFrame:
    """Run sentiment analysis, aggregate daily signals, merge with price features."""
    print("[3/5] Running VADER sentiment analysis & engineering features...")

    # Sentiment
    analyzer = SentimentIntensityAnalyzer()
    df_news["compound"] = df_news["title"].apply(lambda t: analyzer.polarity_scores(str(t))["compound"])
    df_news["label"]    = df_news["compound"].apply(
        lambda s: "positive" if s > 0.05 else ("negative" if s < -0.05 else "neutral")
    )

    # Daily aggregation
    daily = df_news.groupby("date").agg(
        news_count        = ("story_id", "count"),
        avg_sentiment     = ("compound", "mean"),
        sentiment_std     = ("compound", "std"),
        positive_count    = ("label", lambda x: (x == "positive").sum()),
        negative_count    = ("label", lambda x: (x == "negative").sum()),
        total_points      = ("points", "sum"),
        avg_points        = ("points", "mean"),
        total_comments    = ("num_comments", "sum"),
        weighted_sentiment= ("compound", lambda x: np.average(
            x, weights=df_news.loc[x.index, "points"].clip(lower=1)
        )),
    ).reset_index()

    daily["positive_ratio"] = daily["positive_count"] / daily["news_count"]
    daily["negative_ratio"] = daily["negative_count"] / daily["news_count"]
    daily["sentiment_std"]  = daily["sentiment_std"].fillna(0)

    # Price features
    p = df_prices.sort_values("date").copy()
    p["daily_return"]   = p["price"].pct_change()
    p["momentum_7d"]    = p["price"].pct_change(7)
    p["momentum_14d"]   = p["price"].pct_change(14)
    p["volatility_7d"]  = p["daily_return"].rolling(7).std()
    p["volatility_30d"] = p["daily_return"].rolling(30).std()
    p["ma_7d"]          = p["price"].rolling(7).mean()
    p["price_to_ma7"]   = p["price"] / p["ma_7d"] - 1
    p["volume_change"]  = p["volume"].pct_change()
    p["day_of_week"]    = p["date"].dt.dayofweek
    p["target"]         = (p["daily_return"].shift(-1) > 0).astype(int)
    p["next_day_return"] = p["daily_return"].shift(-1)

    # Merge
    df = pd.merge(p, daily, on="date", how="inner")
    df = df.dropna(subset=["daily_return","momentum_7d","volatility_7d",
                            "volatility_30d","avg_sentiment","target"])
    df = df[:-1].sort_values("date").reset_index(drop=True)
    print(f"    → {len(df)} ML-ready samples, {len(FEATURES)} features")
    return df


# ── Training & Evaluation ────────────────────────────────────────────────────

def train_and_evaluate(df: pd.DataFrame) -> dict:
    """Time-series train/test split, train 3 models, return best."""
    print("[4/5] Training models...")
    X, y = df[FEATURES], df["target"]
    split = int(len(df) * 0.80)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    candidates = {
        "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), True),
        "Random Forest"      : (RandomForestClassifier(n_estimators=200, max_depth=6,
                                                        min_samples_leaf=3, random_state=RANDOM_STATE), False),
        "Gradient Boosting"  : (GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                                            learning_rate=0.05, subsample=0.8,
                                                            random_state=RANDOM_STATE), False),
    }

    results = {}
    print(f"\n  {'Model':<22} {'Acc':>6} {'F1':>6} {'AUC':>6}")
    print(f"  {'-'*45}")
    for name, (model, scaled) in candidates.items():
        Xtr = X_train_sc if scaled else X_train.values
        Xte = X_test_sc  if scaled else X_test.values
        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)
        y_prob = model.predict_proba(Xte)[:, 1]
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1"      : f1_score(y_test, y_pred, zero_division=0),
            "roc_auc" : roc_auc_score(y_test, y_prob),
            "model"   : model,
            "scaler"  : scaler if scaled else None,
        }
        results[name] = metrics
        print(f"  {name:<22} {metrics['accuracy']:>6.3f} {metrics['f1']:>6.3f} {metrics['roc_auc']:>6.3f}")

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    print(f"\n  ✓ Best model: {best_name} (AUC={results[best_name]['roc_auc']:.3f})")
    return {"best_name": best_name, "results": results, "scaler": scaler}


# ── Prediction ───────────────────────────────────────────────────────────────

def predict_today(df: pd.DataFrame, trained: dict) -> None:
    """Use the best model to predict tomorrow's direction from today's features."""
    print("[5/5] Today's prediction...")
    best_name = trained["best_name"]
    best      = trained["results"][best_name]
    model     = best["model"]
    scaler    = best["scaler"]

    today = df.iloc[-1]
    X_today = today[FEATURES].values.reshape(1, -1)
    if scaler is not None:
        X_today = scaler.transform(X_today)

    prob_up = model.predict_proba(X_today)[0][1]
    direction = "UP  ▲" if prob_up >= 0.5 else "DOWN ▼"
    confidence = max(prob_up, 1 - prob_up)

    print(f"\n  ┌────────────────────────────────────────┐")
    print(f"  │  Date analyzed : {today['date'].date()}              │")
    print(f"  │  BTC price     : ${today['price']:>10,.0f}              │")
    print(f"  │  Avg sentiment : {today['avg_sentiment']:>+.3f}                  │")
    print(f"  │  News stories  : {int(today['news_count']):>3}                      │")
    print(f"  │  7d momentum   : {today['momentum_7d']*100:>+.1f}%                    │")
    print(f"  │                                        │")
    print(f"  │  Tomorrow's prediction: {direction:<13}  │")
    print(f"  │  Model confidence : {confidence:.1%}               │")
    print(f"  │  Model used       : {best_name:<20}  │")
    print(f"  └────────────────────────────────────────┘")
    print(f"\n  ⚠  DISCLAIMER: This is for educational purposes only.")
    print(f"     Crypto markets are highly volatile. Do not trade on this output.\n")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Crypto News Sentiment ML Pipeline")
    parser.add_argument("--days", type=int, default=90, help="Days of historical data (default: 90)")
    parser.add_argument("--save-data", action="store_true", help="Save intermediate CSVs to data/")
    parser.add_argument("--predict-only", action="store_true", help="Skip training; load saved model from data/model.pkl")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    print("\n" + "=" * 50)
    print("  CRYPTO SENTIMENT ML PIPELINE")
    print("=" * 50 + "\n")

    if args.predict_only:
        if not os.path.exists(MODEL_PATH):
            print(f"  ERROR: No saved model found at {MODEL_PATH}.")
            print(f"  Run without --predict-only (and with --save-data) first to train and save a model.")
            return
        print(f"  Loading saved model from {MODEL_PATH}...")
        with open(MODEL_PATH, "rb") as f:
            trained = pickle.load(f)
        df_prices = fetch_bitcoin_prices(days=args.days)
        df_news   = fetch_hn_stories(days=args.days)
        df = build_features(df_prices, df_news)
        predict_today(df, trained)
        print("Pipeline complete.\n")
        return

    df_prices = fetch_bitcoin_prices(days=args.days)
    df_news   = fetch_hn_stories(days=args.days)

    if args.save_data:
        df_prices.to_csv(os.path.join(DATA_DIR, "bitcoin_prices.csv"), index=False)
        df_news.to_csv(os.path.join(DATA_DIR, "bitcoin_news.csv"), index=False)
        print(f"    Saved raw CSVs to {DATA_DIR}/")

    df = build_features(df_prices, df_news)

    if args.save_data:
        df.to_csv(os.path.join(DATA_DIR, "ml_dataset.csv"), index=False)
        print(f"    Saved ml_dataset.csv")

    trained = train_and_evaluate(df)

    if args.save_data:
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(trained, f)
        print(f"    Model saved to {MODEL_PATH}")

    predict_today(df, trained)
    print("Pipeline complete.\n")


if __name__ == "__main__":
    main()
