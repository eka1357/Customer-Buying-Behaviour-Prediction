# Data

## Sources

This project uses two data sources:

### 1. British Airways Customer Reviews
- **URL**: https://www.airlinequality.com/airline-reviews/british-airways
- **Collection**: Web-scraped using `src/scraper.py` (BeautifulSoup)
- **Fields**: review text, rating, seat class, route, date, verified status

### 2. Airline Booking Dataset (Kaggle)
- **URL**: https://www.kaggle.com/datasets/anandshaw2001/airline-customer-satisfaction
- **File**: `airline_booking.csv`
- **Fields**: booking channel, lead days, cabin class, trip type, extras, purchase completion

## Setup

Download both sources and place them in `data/raw/`:

```
data/
├── raw/
│   ├── ba_reviews.csv          ← scraped from AirlineQuality (run scraper.py)
│   └── airline_booking.csv     ← download from Kaggle
└── sample/
    └── sample_300.csv          ← 300-row synthetic sample (committed)
```

## Schema — Combined Dataset

| Column | Type | Description |
|--------|------|-------------|
| customer_id | string | Unique customer identifier |
| origin | string | Departure airport |
| destination | string | Arrival airport |
| route_region | string | Route category (Europe, Transatlantic, etc.) |
| cabin_class | string | Economy / Premium Economy / Business / First |
| booking_channel | string | Direct Website / App / Travel Agent / OTA |
| trip_type | string | Round Trip / One Way / Multi-City |
| booking_lead_days | int | Days between booking and travel |
| num_passengers | int | Number of passengers on booking |
| ticket_price_gbp | float | Ticket price in GBP |
| flight_duration_hrs | float | Flight duration in hours |
| wants_extra_baggage | int | 1 if extra baggage purchased |
| wants_seat_upgrade | int | 1 if seat upgrade purchased |
| is_frequent_flyer | int | 1 if loyalty programme member |
| prior_bookings | int | Number of past bookings with airline |
| review_text | string | Raw customer review (unstructured) |
| sentiment_score | float | VADER compound score (−1 to +1) |
| review_word_count | int | Word count of review |
| completed_purchase | int | **Target variable** — 1 if booking completed |

## Target Variable

`completed_purchase` is the binary target (1 = booked, 0 = abandoned).  
Class distribution: approximately 55% purchased, 45% abandoned.
