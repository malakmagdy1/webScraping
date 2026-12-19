import html as html_lib
import json
import logging
import re
import time
from collections import deque
from dataclasses import dataclass
from urllib.parse import urldefrag, urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx
from lxml import html

from .models import Product

SUPPORTED_HOSTS = {'decathlon.eg', 'www.decathlon.eg'}
CANONICAL_SITE = 'https://www.decathlon.eg/en'
CATEGORY_PATHS = {
    'Jackets': '/en/8517-jackets',
    'Shoes': '/en/8600-shoes',
}
USER_AGENT = 'ProductResearchBot/1.0 (technical-task)'
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
PRODUCT_PATH_PATTERN = re.compile(r'^/en/p/')
PRICE_PATTERN = re.compile(r'Current price\s*(EGP\s*[\d,]+(?:\.\d{1,2})?)', re.IGNORECASE)
RATING_PATTERN = re.compile(r'([0-5](?:\.\d)?)\s+out of 5 stars', re.IGNORECASE)

log = logging.getLogger(__name__)


class CrawlError(Exception):
    """Raised when a page cannot be fetched or parsed safely."""


@dataclass(frozen=True)
class ProductLink:
    category: str
    url: str


def normalize_site_url(url: str) -> str:
    """Normalize accepted Decathlon Egypt homepage forms to one canonical URL."""
    value = url.strip().rstrip('/')
    if not value:
        raise ValueError('Website URL cannot be empty.')

    parsed = urlsplit(value)
    if parsed.scheme != 'https' or parsed.netloc.lower() not in SUPPORTED_HOSTS:
        raise ValueError(f'Unsupported URL. Use Decathlon Egypt: {CANONICAL_SITE}')

    path = parsed.path.rstrip('/')
    if path not in {'', '/en'}:
        raise ValueError(
            'Enter the Decathlon Egypt homepage, not a product/category URL: '
            f'{CANONICAL_SITE}'
        )
    return CANONICAL_SITE


def _clean_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = ' '.join(html_lib.unescape(value).split()).strip()
    return cleaned or None


def _first_text(page, xpath: str) -> str | None:
    values = page.xpath(xpath)
    if not values:
        return None
    value = values[0]
    if hasattr(value, 'text_content'):
        return _clean_text(value.text_content())
    return _clean_text(str(value))


def _first_meta(page, name: str) -> str | None:
    return _first_text(page, f'//meta[translate(@name, "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")="{name.lower()}"]/@content')


def _iter_json_ld(page):
    for raw in page.xpath('//script[@type="application/ld+json"]/text()'):
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue

        if isinstance(payload, list):
            yield from payload
        elif isinstance(payload, dict) and isinstance(payload.get('@graph'), list):
            yield from payload['@graph']
        else:
            yield payload


def _find_product_json_ld(page) -> dict | None:
    for item in _iter_json_ld(page):
        if not isinstance(item, dict):
            continue
        raw_type = item.get('@type')
        types = raw_type if isinstance(raw_type, list) else [raw_type]
        if any(str(value).lower() == 'product' for value in types):
            return item
    return None


def _format_price(value, currency: str | None = None) -> str | None:
    if value in (None, ''):
        return None
    text = _clean_text(str(value))
    if text is None:
        return None
    if currency and currency.upper() == 'EGP' and not text.upper().startswith('EGP'):
        return f'EGP{text}'
    return text


class DecathlonScraper:
    """Scrape Decathlon Egypt Jackets and Shoes without bypassing anti-bot controls."""

    def __init__(self, site_url: str = CANONICAL_SITE, delay: float = 1.0, timeout: float = 25.0):
        self.site_url = normalize_site_url(site_url)
        self.delay = max(0.5, delay)
        self.last_request_at = 0.0
        self.session = httpx.Client(
            timeout=timeout,
            follow_redirects=False,
            headers={
                'User-Agent': USER_AGENT,
                'Accept-Language': 'en-EG,en;q=0.9',
                'Accept': 'text/html,application/xhtml+xml',
            },
        )
        self.robots = RobotFileParser()
        self._load_robots()

    def close(self) -> None:
        self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    @staticmethod
    def _allowed_url(url: str) -> bool:
        parsed = urlsplit(url)
        return parsed.scheme == 'https' and parsed.netloc.lower() in SUPPORTED_HOSTS

    def _respect_delay(self) -> None:
        elapsed = time.monotonic() - self.last_request_at
        time.sleep(max(0.0, self.delay - elapsed))

    def _get(self, url: str) -> httpx.Response:
        if not self._allowed_url(url):
            raise CrawlError(f'Refusing external URL: {url}')

        for attempt in range(3):
            self._respect_delay()
            try:
                response = self.session.get(url)
                self.last_request_at = time.monotonic()

                if response.status_code in RETRYABLE_STATUS_CODES and attempt < 2:
                    retry_after = response.headers.get('Retry-After', '')
                    wait = int(retry_after) if retry_after.isdigit() else 2 ** attempt
                    log.warning('HTTP %s. Retrying in %ss: %s', response.status_code, wait, url)
                    time.sleep(max(1, wait))
                    continue

                if 300 <= response.status_code < 400:
                    raise CrawlError(f'Unexpected redirect (HTTP {response.status_code}): {url}')
                if response.status_code == 403:
                    raise CrawlError(f'Access denied by website (HTTP 403): {url}')
                return response
            except httpx.TransportError as exc:
                self.last_request_at = time.monotonic()
                if attempt == 2:
                    raise CrawlError(f'Network error: {url}') from exc
                time.sleep(2 ** attempt)

        raise CrawlError(f'Retry limit reached: {url}')

    def _load_robots(self) -> None:
        robots_url = 'https://www.decathlon.eg/robots.txt'
        response = self._get(robots_url)
        if response.status_code == 200:
            self.robots.parse(response.text.splitlines())
            crawl_delay = self.robots.crawl_delay(USER_AGENT) or self.robots.crawl_delay('*') or 0
            self.delay = max(self.delay, float(crawl_delay))
            return
        if response.status_code == 404:
            self.robots.parse([])
            return
        raise CrawlError(f'Cannot verify robots.txt (HTTP {response.status_code}).')

    def _page(self, url: str):
        if not self.robots.can_fetch(USER_AGENT, url):
            raise CrawlError(f'robots.txt disallows: {url}')

        response = self._get(url)
        if response.status_code != 200:
            raise CrawlError(f'HTTP {response.status_code}: {url}')

        try:
            return html.fromstring(response.content)
        except (ValueError, html.etree.ParserError) as exc:
            raise CrawlError(f'Invalid HTML: {url}') from exc

    def _category_links(self, category: str, category_url: str) -> list[ProductLink]:
        page = self._page(category_url)
        links: list[ProductLink] = []
        seen: set[str] = set()

        for href in page.xpath('//a[@href]/@href'):
            absolute = urldefrag(urljoin(category_url, str(href))).url
            parsed = urlsplit(absolute)
            if not self._allowed_url(absolute) or not PRODUCT_PATH_PATTERN.match(parsed.path):
                continue
            if absolute in seen:
                continue
            seen.add(absolute)
            links.append(ProductLink(category=category, url=absolute))

        if not links:
            raise CrawlError(f'No product links found in {category}: {category_url}')
        return links

    @staticmethod
    def _round_robin(groups: dict[str, list[ProductLink]]) -> list[ProductLink]:
        queues = {name: deque(items) for name, items in groups.items()}
        result: list[ProductLink] = []
        while any(queues.values()):
            for name in groups:
                queue = queues[name]
                if queue:
                    result.append(queue.popleft())
        return result

    def _parse_product_page(self, link: ProductLink) -> Product:
        page = self._page(link.url)
        schema = _find_product_json_ld(page) or {}
        page_text = _clean_text(page.text_content()) or ''

        name = _clean_text(schema.get('name') if isinstance(schema, dict) else None)
        name = name or _first_text(page, '//h1[1]')
        if not name:
            raise CrawlError(f'Product name not found: {link.url}')

        description = _clean_text(schema.get('description') if isinstance(schema, dict) else None)
        description = description or _first_meta(page, 'description')
        if description and len(description) > 400:
            description = description[:397].rstrip() + '...'

        price = None
        rating = None
        if isinstance(schema, dict):
            offers = schema.get('offers')
            if isinstance(offers, list):
                offers = next((item for item in offers if isinstance(item, dict)), None)
            if isinstance(offers, dict):
                price = _format_price(offers.get('price'), offers.get('priceCurrency'))

            aggregate = schema.get('aggregateRating')
            if isinstance(aggregate, dict):
                try:
                    value = float(aggregate.get('ratingValue'))
                    rating = round(value, 1) if 0 <= value <= 5 else None
                except (TypeError, ValueError):
                    rating = None

        if price is None:
            match = PRICE_PATTERN.search(page_text)
            price = _clean_text(match.group(1)) if match else None

        if rating is None:
            match = RATING_PATTERN.search(page_text)
            rating = float(match.group(1)) if match else None

        return Product(
            name=name,
            price=price,
            url=link.url,
            description=description,
            category=link.category,
            rating=rating,
        )

    def scrape(self, limit: int = 20):
        if limit < 1:
            raise ValueError('limit must be positive')

        groups: dict[str, list[ProductLink]] = {}
        for category, path in CATEGORY_PATHS.items():
            category_url = urljoin(self.site_url, path)
            log.info('Reading %s category: %s', category, category_url)
            groups[category] = self._category_links(category, category_url)

        candidates = self._round_robin(groups)
        seen_products: set[str] = set()
        collected = 0

        for link in candidates:
            if collected >= limit:
                break
            if link.url in seen_products:
                continue
            seen_products.add(link.url)

            try:
                product = self._parse_product_page(link)
            except CrawlError as exc:
                log.warning('Skipping product: %s', exc)
                continue

            collected += 1
            yield product
