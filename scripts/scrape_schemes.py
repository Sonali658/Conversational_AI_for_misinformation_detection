"""Modular web scraper for Indian central government schemes (IBEF)."""

from __future__ import annotations

import argparse
import re
from time import sleep
from typing import Dict, List

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.ibef.org"
MAIN_URL = f"{BASE_URL}/economy/government-schemes"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def extract_years(text: str) -> tuple[str, str]:
    years = re.findall(r"\b(19\d{2}|20\d{2})\b", text)
    if not years:
        return "", ""
    return years[0], years[-1] if len(years) > 1 else ""


def scrape_ibef(delay_sec: float = 0.5) -> pd.DataFrame:
    resp = requests.get(MAIN_URL, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "/economy/government-schemes/" in href and href != "/economy/government-schemes":
            full = href if href.startswith("http") else BASE_URL + href
            if full not in links:
                links.append(full)

    records: List[Dict[str, str]] = []
    for url in links:
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            r.raise_for_status()
            page = BeautifulSoup(r.text, "html.parser")
            title_tag = page.find("h1")
            title = title_tag.get_text(strip=True) if title_tag else ""
            paragraphs = [p.get_text(" ", strip=True) for p in page.find_all("p") if p.get_text(strip=True)]
            desc = " ".join(paragraphs[:3])
            launch_year, end_year = extract_years(desc)
            records.append(
                {
                    "scheme_name": title.lower(),
                    "launch_year": launch_year,
                    "end_year": end_year,
                    "description": desc.lower(),
                    "title": title.lower(),
                    "url": url,
                    "Label": "Genuine",
                }
            )
            sleep(delay_sec)
        except requests.RequestException:
            continue

    return pd.DataFrame(records).drop_duplicates(subset=["scheme_name"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape IBEF government schemes.")
    parser.add_argument("--out", default="data/ibef_schemes.csv", help="Output CSV path.")
    args = parser.parse_args()
    df = scrape_ibef()
    df.to_csv(args.out, index=False)
    print(f"Scraped {len(df)} unique schemes to {args.out}")


if __name__ == "__main__":
    main()
