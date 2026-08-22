# AI Risk Manager — Fraud Explainer

Built for Razorpay's AI Buildathon — Track 02: AI Risk Manager.

A fraud detection system that doesn't just flag suspicious transactions — it explains
*why*, grounded in the model's actual decision signals and written fraud policy, rather
than generating a plausible-sounding but potentially fabricated justification.

## Problem

Fraud detection systems often act as black boxes: a transaction gets flagged, but
reviewers and customers don't know why. This project builds a detector with honestly
measured performance, then layers an explanation system on top that is explicitly
constrained to avoid hallucinating causes it can't support.

## Architecture

1. **Feature extraction** — transaction data (Kaggle Credit Card Fraud dataset)
2. **Detector** — logistic regression, trained with class balancing to handle ~0.17% fraud rate
3. **Feature attribution** — for each flagged transaction, compute which specific features
   (coefficient × value) drove the model's decision
4. **Policy retrieval (RAG)** — relevant fraud policy text retrieved via embedding search (ChromaDB)
5. **Grounded explanation** — Gemini generates a plain-English explanation constrained to
   the model's actual contributing features, explicitly avoiding invented real-world causes
   for anonymized signals
6. **UI** — Streamlit app for interactive exploration

## Honest metrics (held-out test set)

| Threshold | Precision | Recall | Flagged |
|-----------|-----------|--------|---------|
| 0.50      | 0.061     | 0.918  | 1476    |
| 0.90      | 0.247     | 0.888  | 352     |
| 0.95      | 0.390     | 0.888  | 223     |
| 0.99      | 0.568     | 0.847  | 146     |

**Chosen operating point: 0.95** — catches 88.8% of fraud while keeping precision at 39%,
a level a review team could realistically act on, versus threshold 0.5 where 94% of flags
would be false alarms.

## Known limitation

Early versions of the explanation layer would fabricate plausible-sounding but factually
wrong justifications (e.g. citing "high amount" for a $0.76 transaction) when the true
model signal came from anonymized PCA features. Fixed by grounding explanations in actual
feature-contribution values and instructing the model to describe unattributable signals
as "an unusual behavioral pattern" rather than inventing a cause.

## Running it

\`\`\`
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export GOOGLE_API_KEY="your-key-here"
streamlit run app.py
\`\`\`

Dataset: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud)
(place `creditcard.csv` in the project root — not included in this repo due to size)

## Author

Vishal Raghav — built as part of Razorpay's AI Buildathon prep.