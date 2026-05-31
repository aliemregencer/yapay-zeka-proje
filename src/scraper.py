import csv
import random
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, List, Optional
import requests
from bs4 import BeautifulSoup

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.6 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:125.0) Gecko/20100101 Firefox/125.0",
]

@dataclass
class CarListing:
    brand: str
    model: str
    year: Optional[int]
    km: Optional[int]
    price: Optional[int]
    city: str
    transmission: str
    fuel: str
    date: str

class ArabamScraper:
    def __init__(
        self,
        base_url_template: str,
        delay_range: tuple[int, int] = (2, 5),
        timeout: int = 15,
    ) -> None:
        self.base_url_template = base_url_template
        self.delay_range = delay_range
        self.timeout = timeout
        self.session = requests.Session()

    def scrape(
        self,
        brand_model_slugs: Iterable[str],
        max_pages: int,
    ) -> List[CarListing]:
        listings: List[CarListing] = []

        for slug in brand_model_slugs:
            brand, model = self._split_slug(slug)

            for page in range(1, max_pages + 1):
                url = self.base_url_template.format(brand_model=slug, n=page)
                print(f"Scraping: {url}")

                html = self._fetch_page(url)
                if not html:
                    continue

                page_listings = self._parse_listings(html, brand, model)
                listings.extend(page_listings)

                self._polite_delay()

        return listings

    def _fetch_page(self, url: str) -> Optional[str]:
        headers = {
            "User-Agent": random.choice(USER_AGENTS),
            "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
        }

        try:
            response = self.session.get(url, headers=headers, timeout=self.timeout)
            response.raise_for_status()
            return response.text
        except requests.RequestException as exc:
            print(f"Network error while fetching {url}: {exc}")
            return None

    def _parse_listings(
        self,
        html: str,
        brand: str,
        model: str,
    ) -> List[CarListing]:
        soup = BeautifulSoup(html, "html.parser")
        rows = soup.select("tr.listing-list-item, tr[id^='listing']")

        listings: List[CarListing] = []

        for row in rows:
            try:
                listing = self._parse_listing_row(row, brand, model)
                if listing:
                    listings.append(listing)
            except Exception as exc:
                print(f"Skipping listing due to parse error: {exc}")

        return listings

    def _parse_listing_row(
        self,
        row,
        brand: str,
        model: str,
    ) -> Optional[CarListing]:
        cells = row.find_all("td")
        if not cells:
            return None

        title_text = self._text(row.select_one(".listing-text-new, .listing-title"))
        price_text = self._text(row.select_one(".listing-price, .price"))
        city_text = self._text(row.select_one(".listing-location, .city"))
        date_text = self._text(row.select_one(".listing-date, .date"))

        cell_texts = [self._text(cell) for cell in cells]

        year = self._first_int_matching(cell_texts, r"\b(19|20)\d{2}\b")
        km = self._first_numeric_value(cell_texts, keywords=["km", "KM"])
        price = self._clean_int(price_text)

        if price is None:
            price = self._first_numeric_value(cell_texts, keywords=["TL", "₺"])

        transmission = self._find_value(
            cell_texts,
            ["Otomatik", "Manuel", "Yarı Otomatik"],
        )
        fuel = self._find_value(
            cell_texts,
            ["Benzin", "Dizel", "LPG", "Hybrid", "Elektrik"],
        )

        if not city_text:
            city_text = self._guess_city(cell_texts)

        if not date_text:
            date_text = self._guess_date(cell_texts)

        if title_text:
            title_brand, title_model = self._infer_brand_model_from_title(title_text)
            brand = title_brand or brand
            model = title_model or model

        return CarListing(
            brand=brand,
            model=model,
            year=year,
            km=km,
            price=price,
            city=city_text,
            transmission=transmission,
            fuel=fuel,
            date=date_text,
        )

    def save_to_csv(self, listings: Iterable[CarListing], output_path: str) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        rows = [asdict(listing) for listing in listings]
        fieldnames = ["brand", "model", "year", "km", "price", "city", "transmission", "fuel", "date"]

        with path.open("w", newline="", encoding="utf-8-sig") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def _polite_delay(self) -> None:
        delay = random.uniform(*self.delay_range)
        time.sleep(delay)

    @staticmethod
    def _split_slug(slug: str) -> tuple[str, str]:
        parts = slug.split("-", 1)
        brand = parts[0].replace("-", " ").title()
        model = parts[1].replace("-", " ").title() if len(parts) > 1 else ""
        return brand, model

    @staticmethod
    def _text(element) -> str:
        if not element:
            return ""
        return element.get_text(" ", strip=True)

    @staticmethod
    def _clean_int(value: str) -> Optional[int]:
        if not value:
            return None
        digits = re.sub(r"[^\d]", "", value)
        return int(digits) if digits else None

    @classmethod
    def _first_numeric_value(cls, values: Iterable[str], keywords: Iterable[str]) -> Optional[int]:
        for value in values:
            if any(keyword in value for keyword in keywords):
                cleaned = cls._clean_int(value)
                if cleaned is not None:
                    return cleaned
        return None

    @staticmethod
    def _first_int_matching(values: Iterable[str], pattern: str) -> Optional[int]:
        regex = re.compile(pattern)
        for value in values:
            match = regex.search(value)
            if match:
                return int(match.group(0))
        return None

    @staticmethod
    def _find_value(values: Iterable[str], candidates: Iterable[str]) -> str:
        for value in values:
            normalized = value.lower()
            for candidate in candidates:
                if candidate.lower() in normalized:
                    return candidate
        return ""

    @staticmethod
    def _guess_city(values: Iterable[str]) -> str:
        common_cities = ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya", "Adana", "Konya", "Gaziantep", "Kocaeli", "Mersin"]
        for value in values:
            for city in common_cities:
                if city.lower() in value.lower():
                    return city
        return ""

    @staticmethod
    def _guess_date(values: Iterable[str]) -> str:
        date_patterns = [r"\b\d{1,2}\s+[A-Za-zÇĞİÖŞÜçğıöşü]+\s+\d{4}\b", r"\b\d{1,2}\.\d{1,2}\.\d{4}\b", r"\b\d{4}-\d{2}-\d{2}\b"]
        for value in values:
            for pattern in date_patterns:
                match = re.search(pattern, value)
                if match:
                    return match.group(0)
        return ""

    @staticmethod
    def _infer_brand_model_from_title(title: str) -> tuple[str, str]:
        words = title.split()
        if len(words) < 2:
            return "", ""
        brand = words[0].title()
        model = words[1].title()
        return brand, model

if __name__ == "__main__":
    BASE_URL_TEMPLATE = "https://www.arabam.com/ikinci-el/otomobil/{brand_model}?take=50&page={n}"
    
    brand_model_slugs = [
    "volkswagen-golf", "volkswagen-passat", "volkswagen-polo",
    "renault-clio", "renault-megane", "renault-symbol",
    "toyota-corolla", "toyota-auris",
    "ford-focus", "ford-fiesta",
    "fiat-egea", "fiat-linea", "fiat-punto",
    "honda-civic", "hyundai-i20", "hyundai-accent-era",
    "dacia-duster", "opel-astra", "opel-corsa", "peugeot-301"
]

    scraper = ArabamScraper(base_url_template=BASE_URL_TEMPLATE)
    listings = scraper.scrape(
        brand_model_slugs=brand_model_slugs,
        max_pages=15,
    )
    scraper.save_to_csv(listings, "data/raw/ilanlar_raw.csv")
    print(f"Saved {len(listings)} listings to data/raw/ilanlar_raw.csv")