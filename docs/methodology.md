# Technical Methodology

## System Architecture

```
Kaggle CSV + Web Scraper
        │
        ▼
src/data_loader.py          ← Load, validate, normalise dtypes
        │
        ▼
src/nlp_preprocessing.py    ← Normalise → Tokenise → Lemmatise
                               TF-IDF · VADER · TextBlob · Aspects
        │
        ▼
src/feature_engineering.py  ← Interaction features · OHE · Scaling · SMOTE
        │
        ▼
src/model.py                ← LR · RF · XGBoost · LightGBM pipelines
                               RandomizedSearchCV · StratifiedKFold
        │
        ▼
src/evaluate.py             ← Metrics · ROC/PR · SHAP · Calibration
```

---

## NLP Pipeline

### Text Normalisation
- Unicode NFKD normalisation → ASCII encode
- Strip HTML tags and entities
- Remove URLs and email addresses
- Lowercase
- Remove punctuation (preserve apostrophes for contractions)
- Collapse whitespace

### Tokenisation
- `nltk.word_tokenize()` — sentence-aware tokenisation
- Filter: alphabetic tokens only, minimum length 2

### Stop-Word Removal
- NLTK English stopwords (179 words)
- Custom airline domain stops: `flight`, `airline`, `airways`, `british`, `plane`, etc.
- Total: ~195 stop words

### Lemmatisation
- `nltk.stem.WordNetLemmatizer`
- Applied after stop-word removal for efficiency

### TF-IDF Vectorisation
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `max_features` | 500 | Balance between coverage and sparsity |
| `ngram_range` | (1,2) | Captures "not good" vs just "good" |
| `min_df` | 2 | Removes single-document terms |
| `max_df` | 0.90 | Removes near-universal terms |
| `sublinear_tf` | True | log(1+tf) dampens high-frequency terms |

### Sentiment Analysis
Two complementary models are used:

**VADER** (Valence Aware Dictionary and sEntiment Reasoner):
- Rule-based model specifically designed for social media and short texts
- Returns neg / neu / pos / compound scores
- Compound ≥ 0.05 → Positive; ≤ −0.05 → Negative; otherwise Neutral
- Captures intensifiers ("very bad"), negation ("not good"), punctuation ("!!!")

**TextBlob**:
- Pattern-based lexical analysis
- Returns polarity (−1 to +1) and subjectivity (0 to 1)
- Subjectivity distinguishes opinion from fact — high subjectivity reviews carry stronger signal

---

## Feature Engineering

### Interaction Features

| Feature | Formula | Motivation |
|---------|---------|------------|
| `price_per_passenger` | ticket_price / num_passengers | Controls for group booking price effects |
| `lead_bucket` | Bucketed lead_days into 4 windows | Captures non-linear booking intent patterns |
| `is_high_value_cabin` | 1 if Business or First | Proxy for customer lifetime value |
| `loyalty_x_sentiment` | is_frequent_flyer × vader_compound | Captures compound effect of loyalty + positive experience |
| `review_intensity` | word_count × |vader_compound| | Strong opinions expressed in long reviews are more predictive |
| `price_z` | Z-score within route_region | Corrects for route price differences; captures relative price positioning |

### Encoding
- **Numeric features**: StandardScaler (z-score normalisation)
- **Categorical features**: OneHotEncoder (`handle_unknown='ignore'`)
- **Binary features**: Pass-through (already 0/1)
- All via sklearn `ColumnTransformer` — fit on training data only

### Class Imbalance
- **SMOTE** (Synthetic Minority Over-sampling Technique) applied to training set only
- Creates synthetic samples of the minority class by interpolating in feature space
- Applied inside the imblearn pipeline to prevent data leakage

---

## Model Selection

### Models Evaluated

| Model | Hyperparameters Tuned | Notes |
|-------|----------------------|-------|
| Logistic Regression | C, penalty, class_weight | L1/L2 via liblinear solver |
| Random Forest | n_estimators, max_depth, min_samples_split | n_jobs=-1 for parallelism |
| XGBoost | n_estimators, max_depth, learning_rate, subsample | scale_pos_weight for imbalance |
| LightGBM | n_estimators, num_leaves, learning_rate | Faster than XGBoost on sparse features |

### Tuning Strategy
- `RandomizedSearchCV` with `StratifiedKFold(n_splits=5)`
- Scoring metric: `roc_auc` (more appropriate than accuracy for imbalanced classes)
- `n_iter=20` random combinations per model

### Decision Threshold
Default threshold of 0.50 is not optimal for this problem:
- **False Negative cost** (missing a purchaser) = lost revenue
- **False Positive cost** (targeting a non-purchaser) = marketing spend
- Since FN cost > FP cost, threshold is tuned downward
- Threshold analysis performed over range [0.1, 0.9] to maximise F1

---

## Evaluation Framework

### Metrics Used

| Metric | Formula | When it matters |
|--------|---------|-----------------|
| Accuracy | (TP+TN)/N | Overall correctness (misleading if imbalanced) |
| Precision | TP/(TP+FP) | When false positives are costly |
| Recall | TP/(TP+FN) | When false negatives are costly (our priority) |
| F1 | 2×P×R/(P+R) | Balanced trade-off |
| ROC-AUC | Area under ROC curve | Discriminative ability across all thresholds |
| Avg Precision | Area under PR curve | Better than AUC for imbalanced datasets |

### Validation Strategy
- 5-fold stratified cross-validation (maintains class ratio in each fold)
- 80/10/10 train/val/test split
- No data leakage: preprocessing fitted only on training fold in each CV iteration

### Explainability
- SHAP TreeExplainer for tree-based models
- SHAP LinearExplainer for logistic regression
- Global: beeswarm plot (feature × impact distribution)
- Local: waterfall plot (per-prediction explanation)

---

## Dependencies

See `requirements.txt` for full version-pinned list.

Key packages:
- **scikit-learn 1.5**: Pipeline, ColumnTransformer, all classifiers and metrics
- **XGBoost 2.0**: Gradient boosting
- **LightGBM 4.3**: Gradient boosting (faster)
- **NLTK 3.8**: Tokenisation, stopwords, lemmatisation
- **VADER Sentiment 3.3**: Rule-based sentiment
- **TextBlob 0.18**: Polarity/subjectivity scoring
- **SHAP 0.45**: Model explainability
- **imbalanced-learn 0.12**: SMOTE oversampling
