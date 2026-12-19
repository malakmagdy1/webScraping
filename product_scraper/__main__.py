import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from .ai import GeminiEnricher
from .models import Product
from .scraper import CANONICAL_SITE, CrawlError, DecathlonScraper
from .storage import save_products, save_raw_products

RAW_OUTPUT = Path('output/raw_products.json')
FINAL_OUTPUT = Path('output/products.json')
DEFAULT_LIMIT = 20
BATCH_SIZE = 5

log = logging.getLogger(__name__)


def print_product(index: int, product: Product) -> None:
    print('\n' + '-' * 88)
    print(f'Product #{index}')
    print(f'Name        : {product.name}')
    print(f'Price       : {product.price or "Not available"}')
    print(f'URL         : {product.url}')
    print(f'Description : {product.description or "Not available"}')
    print(f'Category    : {product.category or "Not available"}')
    print(f'Rating      : {product.rating if product.rating is not None else "Not available"}')


def scrape_products(site_url: str, limit: int = DEFAULT_LIMIT) -> list[Product]:
    products: list[Product] = []
    with DecathlonScraper(site_url) as scraper:
        for index, product in enumerate(scraper.scrape(limit), start=1):
            products.append(product)
            print_product(index, product)
    return products


def enrich_products(products: list[Product], api_key: str, model: str) -> None:
    if not api_key.strip():
        raise ValueError('GEMINI_API_KEY is missing from .env')

    print(f'\nAI enrichment with Gemini model: {model}')
    enricher = GeminiEnricher(api_key, model)
    try:
        for start in range(0, len(products), BATCH_SIZE):
            batch = products[start:start + BATCH_SIZE]
            enricher.enrich_batch(batch)
            ok = sum(item.ai_status == 'ok' for item in batch)
            print(
                f'AI batch {start // BATCH_SIZE + 1}: '
                f'{ok}/{len(batch)} products enriched successfully'
            )
    finally:
        enricher.close()


def main() -> int:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')

    try:
        site_url = CANONICAL_SITE
        print('Decathlon Egypt Product Scraper')
        print(f'Website: {site_url}')
        print('Default categories: Jackets and Shoes')
        print(f'Collecting {DEFAULT_LIMIT} products from Decathlon Egypt...')

        products = scrape_products(site_url, DEFAULT_LIMIT)
        if len(products) < DEFAULT_LIMIT:
            print(f'\nOnly {len(products)} products were collected; expected {DEFAULT_LIMIT}.')
            return 1

        save_raw_products(RAW_OUTPUT, products)
        print(f'\nRaw scraped data saved to: {RAW_OUTPUT}')

        model = os.getenv('GEMINI_MODEL', 'gemini-3.5-flash-lite')
        api_key = os.getenv('GEMINI_API_KEY', '')
        enrich_products(products, api_key, model)

        save_products(FINAL_OUTPUT, products)
        print(f'Final enriched data saved to: {FINAL_OUTPUT}')

        failed = sum(product.ai_status != 'ok' for product in products)
        if failed:
            print(
                f'Warning: Gemini enrichment failed for {failed} product(s). '
                'The raw scraped fields are still saved.'
            )
            return 1

        print('\nDone: 20 scraped products + AI enrichment completed successfully.')
        return 0

    except (ValueError, CrawlError, OSError) as exc:
        log.error('%s', exc)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
