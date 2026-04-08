# CryptoCompass

**Predict Bitcoin's next-day price direction using live news sentiment + technical indicators.**

CryptoCompass is an end-to-end ML pipeline that scrapes real-time crypto headlines, scores them with NLP, engineers price and sentiment features, and outputs a daily UP/DOWN signal — all from a single script or a set of Jupyter notebooks.

> Built as a portfolio demonstration of the full data science workflow: web scraping, NLP, feature engineering, model training, and evaluation.

---

## How It Works

```
Web Scraping (requests)        NLP (VADER)           ML (scikit-learn)
┌─────────────────┐      ┌──────────────────┐    ┌─────────────────────┐
│ CoinGecko API   │      │ Sentiment scoring │    │ Logistic Regression │
│ BTC daily OHLCV │─────▶│ per headline     │───▶│ Random Forest       │
│                 │      │                  │    │ Gradient Boosting   │
│ Hacker News API │      │ Daily aggregation│    │                     │
│ Crypto headlines│      │ Feature eng.     │    │ → UP / DOWN signal  │
└─────────────────┘      └──────────────────┘    └─────────────────────┘
```

1. **Fetch** — pulls N days of BTC/USD price + volume from CoinGecko and crypto stories from Hacker News (Algolia API)
2. **Analyze** — VADER sentiment scores each headline; engagement-weighted daily signals are computed
3. **Engineer** — merges sentiment signals with price-based technical indicators (momentum, volatility, MA ratios)
4. **Train** — time-series train/test split across three classifiers; best model selected by ROC-AUC
5. **Predict** — outputs tomorrow's direction, confidence, and key signal values

---

## Features Used for Prediction

| Category | Features |
|----------|---------|
| Sentiment | avg_sentiment, weighted_sentiment, positive_ratio, negative_ratio, sentiment_std |
| Engagement | news_count, total_points, avg_points, total_comments |
| Price/Technical | 7d & 14d momentum, 7d & 30d volatility, price-to-MA7 ratio, volume change, day-of-week |

---

## Quickstart

### 1. Clone the repo
```bash
git clone https://github.com/maheshgadi-ai/web-scraping.git
cd web-scraping
```

### 2. Create and activate a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the pipeline
```bash
python pipeline.py                        # full pipeline, 90 days of data
python pipeline.py --days 180 --save-data # more training data; save model + CSVs to data/
python pipeline.py --predict-only         # skip training, load saved model from data/model.pkl
```

Sample output:
```
  ┌────────────────────────────────────────┐
  │  Date analyzed : 2026-04-06            │
  │  BTC price     :     83,500            │
  │  Avg sentiment : +0.142                │
  │  News stories  :  24                  │
  │  7d momentum   : +3.2%                │
  │                                        │
  │  Tomorrow's prediction: UP  ▲          │
  │  Model confidence : 63.4%             │
  │  Model used       : Gradient Boosting  │
  └────────────────────────────────────────┘
```

---

## Notebooks (run in order)

| Notebook | Description |
|----------|-------------|
| [01_DataCollection.ipynb](01_DataCollection.ipynb) | Scrape BTC prices (CoinGecko) + crypto news (HN Algolia API) → save raw CSVs |
| [02_EDA_and_Preprocessing.ipynb](02_EDA_and_Preprocessing.ipynb) | VADER sentiment analysis, feature engineering, EDA plots, correlation heatmap |
| [03_ML_Pipeline.ipynb](03_ML_Pipeline.ipynb) | Time-series train/test split, 3 models compared, ROC curves, feature importance, ablation study |

To use notebooks in VS Code or Jupyter:
```bash
python -m ipykernel install --user --name=webscraping-venv --display-name="Python (CryptoCompass)"
jupyter notebook
```

---

## Dependencies

```
requests, pandas, numpy, scikit-learn, vaderSentiment, matplotlib, seaborn, jupyter, ipykernel
```

---

## Key Design Decisions

- **Time-based train/test split** — no random shuffling, prevents look-ahead bias in financial data
- **VADER for sentiment** — rule-based, pre-trained on social media text, fast, no API key needed
- **Engagement-weighted sentiment** — headlines with more upvotes carry more weight (crowd wisdom signal)
- **Three competing models** — Logistic Regression, Random Forest, and Gradient Boosting; best AUC wins
- **Free APIs only** — Algolia (HN) and CoinGecko require no authentication, making this fully reproducible
- **Ablation study** in notebook 03 quantifies whether sentiment adds value over price features alone

---

## Disclaimer

CryptoCompass is a portfolio and educational project. It is **not a trading signal**. Crypto markets are highly volatile; past patterns do not predict future prices.

---

## Author

[maheshgadi-ai](https://github.com/maheshgadi-ai)
