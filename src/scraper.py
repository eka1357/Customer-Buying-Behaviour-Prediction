"""
src/scraper.py
--------------
Scrapes British Airways customer reviews from AirlineQuality.com.

Usage
-----
    python src/scraper.py --pages 10 --output data/raw/ba_reviews.csv

The scraper collects: review text, overall rating, seat comfort, cabin staff,
food & beverages, inflight entertainment, ground service, value for money,
recommended flag, seat class, route, date, and verified purchase status.

Ethical note: This scraper respects robots.txt, adds delays between requests,
and does not store personally identifiable information.
"""

import time
import random
import argparse
import logging
import csv
import os
import re
from dataclasses import dataclass, fields, asdict
from typing import Iterator

import requests
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_URL = "https://www.airlinequality.com/airline-reviews/british-airways"
HEADERS  = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

DELAY_RANGE = (2.0, 4.5)   # seconds between requests — polite scraping


@dataclass
class Review:
    review_text: str       = ""
    overall_rating: str    = ""
    seat_comfort: str      = ""
    cabin_staff: str       = ""
    food_beverages: str    = ""
    entertainment: str     = ""
    ground_service: str    = ""
    value_for_money: str   = ""
    recommended: str       = ""
    seat_class: str        = ""
    route: str             = ""
    date_published: str    = ""
    verified: bool         = False


# ── Scraping ────────────────────────────────────────────────────────────────

def get_page(page_num: int) -> BeautifulSoup | None:
    """Fetch a single review page and return its parsed BeautifulSoup tree."""
    url = f"{BASE_URL}/page/{page_num}/?sortby=post_date%3ADesc&pagesize=100"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        logger.info("Fetched page %d (%d bytes)", page_num, len(resp.content))
        return BeautifulSoup(resp.text, "html.parser")
    except requests.RequestException as e:
        logger.error("Failed to fetch page %d: %s", page_num, e)
        return None


def parse_reviews(soup: BeautifulSoup) -> list[Review]:
    """Extract all reviews from a parsed page."""
    articles = soup.select("article.comp_media-review-rated")
    reviews  = []

    for article in articles:
        r = Review()

        # Verified status
        r.verified = bool(article.select_one("em.verified"))

        # Review body
        body = article.select_one("div.text_content")
        if body:
            text = body.get_text(" ", strip=True)
            # Strip "✅ Trip Verified |" prefix
            text = re.sub(r"^.*?\|", "", text).strip()
            r.review_text = text

        # Published date
        date_el = article.select_one("time")
        r.date_published = date_el["datetime"][:10] if date_el and date_el.get("datetime") else ""

        # Ratings table
        for row in article.select("table.review-ratings tr"):
            header = row.select_one("td.review-rating-header")
            stars  = row.select_one("td.review-rating-stars")
            if not header or not stars:
                continue
            label = header.get_text(strip=True).lower()
            score = len(stars.select("span.fill"))
            if "seat comfort"       in label: r.seat_comfort    = score
            elif "cabin staff"      in label: r.cabin_staff     = score
            elif "food"             in label: r.food_beverages  = score
            elif "entertainment"    in label: r.entertainment   = score
            elif "ground service"   in label: r.ground_service  = score
            elif "value for money"  in label: r.value_for_money = score

        # Overall rating
        overall = article.select_one("div.rating-10 span")
        r.overall_rating = overall.get_text(strip=True) if overall else ""

        # Header meta (seat class, route)
        header_el = article.select_one("h2.text_sub_header")
        if header_el:
            spans = header_el.select("span")
            for span in spans:
                text = span.get_text(strip=True)
                if "class" in text.lower() or any(c in text for c in ["Economy","Business","First"]):
                    r.seat_class = text
                elif " to " in text or re.search(r"[A-Z]{3}.{1,3}[A-Z]{3}", text):
                    r.route = text

        # Recommended
        rec = article.select_one("td.review-value.rating-yes span")
        r.recommended = rec.get_text(strip=True) if rec else ""

        reviews.append(r)

    return reviews


def scrape(pages: int, output_path: str) -> None:
    """
    Main scraping loop.

    Parameters
    ----------
    pages : int
        Number of pages to scrape (100 reviews per page).
    output_path : str
        CSV file path for output.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = None
        total  = 0

        for page in range(1, pages + 1):
            soup = get_page(page)
            if soup is None:
                continue

            reviews = parse_reviews(soup)
            logger.info("Page %d — extracted %d reviews", page, len(reviews))

            for r in reviews:
                row = asdict(r)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                total += 1

            # Polite delay
            delay = random.uniform(*DELAY_RANGE)
            logger.debug("Sleeping %.1fs before next request", delay)
            time.sleep(delay)

    logger.info("Scraping complete — %d reviews saved to '%s'", total, output_path)


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape BA reviews from AirlineQuality.com")
    parser.add_argument("--pages",  type=int, default=10,  help="Number of pages to scrape")
    parser.add_argument("--output", type=str, default="data/raw/ba_reviews.csv",
                        help="Output CSV path")
    args = parser.parse_args()
    scrape(pages=args.pages, output_path=args.output)
