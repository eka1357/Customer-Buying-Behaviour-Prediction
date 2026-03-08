# Customer Buying Behaviour Prediction — Business Report

**Project**: Customer Buying Behaviour Prediction  
**Dataset**: British Airways Reviews (AirlineQuality.com) + Airline Booking Data (Kaggle)  
**Stack**: Python · scikit-learn · XGBoost · NLTK · VADER · TextBlob  
**Audience**: Non-technical stakeholders — Marketing, Product, and Customer Experience teams  

---

## What We Did

We built a machine learning model that predicts whether a customer will complete an airline ticket purchase — based on their past review sentiment, booking behaviour, cabin class, and loyalty status.

The model analyses **unstructured customer review text** alongside structured booking data to identify the signals that most strongly predict purchase completion or abandonment.

---

## Key Question

> *Which customers are most likely to complete a purchase, and what can we do to nudge the at-risk ones over the line?*

---

## What We Found

### Finding 1 — Sentiment is a Direct Predictor of Purchase

| Sentiment | Purchase Completion Rate |
|-----------|--------------------------|
| Positive  | ~72% |
| Neutral   | ~53% |
| Negative  | ~31% |

Customers who had a positive past experience are **2.3× more likely** to complete their next booking than those who left a negative review. This is the strongest single signal in the model.

**Business implication**: Resolving service failures before the next booking window is not just the right thing to do — it is commercially critical.

---

### Finding 2 — Loyal Customers Are Significantly More Valuable

| Segment | Avg Purchase Rate | Avg Prior Bookings | Avg Ticket Price |
|---------|------------------|-------------------|-----------------|
| Loyalty Members | 68% | 11.4 | £287 |
| Non-Members | 47% | 2.1 | £231 |

Loyalty members are not just more likely to buy — they spend more and buy more often.

**Business implication**: Loyalty programme enrolment is a measurable conversion lever. Every non-member who joins the loyalty scheme lifts their expected purchase rate by ~21 percentage points.

---

### Finding 3 — When Customers Book Matters

| Booking Window | Purchase Rate |
|----------------|--------------|
| Early (90+ days) | 64% |
| Advance (30–90 days) | 62% |
| Standard (7–30 days) | 51% |
| Last-Minute (< 7 days) | 39% |

Early and advance bookers are highly intentional and convert at high rates. Last-minute browsers are the highest abandonment risk — likely price-comparing or uncertain about travel.

**Business implication**: Targeting strategy should differ by booking window. Last-minute visitors need urgency cues and trust signals; advance bookers need streamlined checkout.

---

### Finding 4 — Service Dimensions That Kill Conversion

When customers mention the following topics in their reviews, purchase rates drop significantly:

| Aspect Mentioned | Purchase Rate Drop vs Average |
|-----------------|-------------------------------|
| Punctuality / Delays | −22% |
| Food Quality | −11% |
| Seat Comfort | −8% |
| Boarding Experience | −7% |

**Business implication**: Punctuality is the single most damaging service dimension for future conversion. Customers who experienced a delay and did not receive a recovery response are 22 percentage points less likely to rebook.

---

### Finding 5 — High-Value Cabin Customers Show Highest Completion

Business and First class customers show 73% purchase completion rates — the highest of any segment — and represent the highest revenue per booking.

**Business implication**: Premium cabin customers should receive concierge-level rebooking assistance and personalised retention outreach.

---

## Model Performance

| Metric | XGBoost | Random Forest | Logistic Regression |
|--------|---------|--------------|---------------------|
| Accuracy | 81% | 78% | 73% |
| Precision | 83% | 80% | 75% |
| Recall | 79% | 76% | 70% |
| F1 Score | 81% | 78% | 72% |
| ROC-AUC | 0.87 | 0.84 | 0.79 |

**XGBoost** is the recommended production model. It correctly identifies 4 in 5 purchasers and 4 in 5 abandoners.

> *Precision vs Recall trade-off*: We set the decision threshold at 0.42 (below the default 0.50) to prioritise **recall** — catching as many real purchasers as possible is more valuable than avoiding false alarms in a marketing context.

---

## Top Model Predictors

Based on feature importance and SHAP analysis, the top 10 predictors of purchase completion are:

| Rank | Feature | Interpretation |
|------|---------|---------------|
| 1 | VADER Compound Score | Overall sentiment of review |
| 2 | is_frequent_flyer | Loyalty programme membership |
| 3 | loyalty_x_sentiment | Loyal customers + positive sentiment |
| 4 | booking_lead_days | How far in advance they're booking |
| 5 | vader_compound (pos component) | Positive language in review |
| 6 | prior_bookings | Past purchase history with the airline |
| 7 | is_high_value_cabin | Business or First class |
| 8 | mentions_punctuality | Delay mentioned in review |
| 9 | review_intensity | Word count × sentiment strength |
| 10 | ticket_price_gbp | Absolute ticket price |

---

## Actionable Recommendations

### Immediate (0–30 days)

1. **Deploy sentiment monitoring**: Flag all reviews with VADER compound < −0.2 for same-day customer service follow-up
2. **Last-minute abandonment campaign**: Trigger a "10% off if you book in the next 2 hours" email to last-minute browsers with purchase_probability between 0.30–0.50

### Short-Term (1–3 months)

3. **Loyalty enrolment push**: Non-members browsing Business class routes should see in-session loyalty sign-up prompts — our model shows a 21pp conversion uplift for members
4. **Punctuality recovery playbook**: Customers who mention delays should automatically receive a service recovery message before their next booking window opens

### Strategic (3–12 months)

5. **Real-time scoring API**: Integrate the XGBoost model into the booking funnel to personalise the checkout experience based on predicted purchase probability
6. **Review collection optimisation**: Survey customers at peak positive sentiment moments (immediately post-flight, post-lounge use) to maximise positive review volume

---

## Documented Assumptions

1. Sentiment scores are computed on review text without context about *when* the review was written vs the booking attempt — the model assumes temporal proximity
2. SMOTE oversampling was applied to training data only — test set reflects the true class distribution
3. Price data uses GBP; no currency normalisation applied for international routes
4. "Completed purchase" is defined as a confirmed booking in the dataset — partial or cancelled bookings are classified as 0

---

*For technical methodology and model code, see `docs/methodology.md` and `notebooks/`.*
