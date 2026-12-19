import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from urllib.robotparser import RobotFileParser

import httpx
from lxml import html

from product_scraper.ai import GeminiEnricher
from product_scraper.models import Product
from product_scraper.scraper import (
    CANONICAL_SITE,
    CATEGORY_PATHS,
    CrawlError,
    DecathlonScraper,
    ProductLink,
    normalize_site_url,
)
from product_scraper.storage import load_products, save_products, save_raw_products


def sample_product(name='Jacket', suffix='1', category='Jackets'):
    return Product(
        name=name,
        price='EGP1,499.00',
        url=f'https://www.decathlon.eg/en/p/{suffix}-sample.html',
        description='Lightweight product for outdoor use.',
        category=category,
        rating=4.7,
    )


def product_page(name='Sample Jacket', price='1499.00', rating='4.7'):
    schema = {
        '@context': 'https://schema.org',
        '@type': 'Product',
        'name': name,
        'description': 'A lightweight product for outdoor use.',
        'offers': {'@type': 'Offer', 'price': price, 'priceCurrency': 'EGP'},
        'aggregateRating': {'@type': 'AggregateRating', 'ratingValue': rating},
    }
    return html.fromstring(
        '<html><head>'
        f'<script type="application/ld+json">{json.dumps(schema)}</script>'
        '</head><body><h1>Fallback name</h1></body></html>'
    )


class UrlValidationTests(unittest.TestCase):
    def test_decathlon_homepage_forms_are_normalized(self):
        self.assertEqual(normalize_site_url('https://www.decathlon.eg/en/'), CANONICAL_SITE)
        self.assertEqual(normalize_site_url('https://decathlon.eg'), CANONICAL_SITE)

    def test_category_or_external_url_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_site_url('https://www.decathlon.eg/en/8517-jackets')
        with self.assertRaises(ValueError):
            normalize_site_url('https://example.com')


class ScraperTests(unittest.TestCase):
    def setUp(self):
        with patch.object(DecathlonScraper, '_load_robots'):
            self.scraper = DecathlonScraper(CANONICAL_SITE, delay=0)
        self.scraper.robots.parse(['User-agent: *', 'Disallow:'])
        self.addCleanup(self.scraper.close)

    def test_default_categories_are_jackets_and_shoes(self):
        self.assertEqual(list(CATEGORY_PATHS), ['Jackets', 'Shoes'])

    def test_robots_denial_prevents_request(self):
        self.scraper.robots = RobotFileParser()
        self.scraper.robots.parse(['User-agent: *', 'Disallow: /en/8517-jackets'])
        with patch.object(self.scraper, '_get') as get:
            with self.assertRaises(CrawlError):
                self.scraper._page('https://www.decathlon.eg/en/8517-jackets')
            get.assert_not_called()

    def test_category_links_are_deduplicated_and_external_links_are_ignored(self):
        page = html.fromstring(
            '<main>'
            '<a href="/en/p/100-jacket.html">A</a>'
            '<a href="/en/p/100-jacket.html#reviews">A duplicate</a>'
            '<a href="https://example.com/en/p/999-fake.html">External</a>'
            '<a href="/en/help">Help</a>'
            '<a href="/en/p/101-jacket.html">B</a>'
            '</main>'
        )
        with patch.object(self.scraper, '_page', return_value=page):
            links = self.scraper._category_links(
                'Jackets',
                'https://www.decathlon.eg/en/8517-jackets',
            )
        self.assertEqual([link.url for link in links], [
            'https://www.decathlon.eg/en/p/100-jacket.html',
            'https://www.decathlon.eg/en/p/101-jacket.html',
        ])

    def test_html_entities_are_unescaped_in_product_fields(self):
        schema = {
            '@context': 'https://schema.org',
            '@type': 'Product',
            'name': 'Men&#039;s Hiking Jacket',
            'description': 'Light &amp; breathable',
            'offers': {'@type': 'Offer', 'price': '999', 'priceCurrency': 'EGP'},
            'aggregateRating': {'@type': 'AggregateRating', 'ratingValue': '4.5'},
        }
        page = html.fromstring(
            '<script type="application/ld+json">' + json.dumps(schema) + '</script>'
        )
        link = ProductLink('Jackets', 'https://www.decathlon.eg/en/p/100-jacket.html')
        with patch.object(self.scraper, '_page', return_value=page):
            product = self.scraper._parse_product_page(link)
        self.assertEqual(product.name, "Men's Hiking Jacket")
        self.assertEqual(product.description, 'Light & breathable')

    def test_json_ld_product_parser(self):
        link = ProductLink('Jackets', 'https://www.decathlon.eg/en/p/100-jacket.html')
        with patch.object(self.scraper, '_page', return_value=product_page()):
            product = self.scraper._parse_product_page(link)
        self.assertEqual(product.name, 'Sample Jacket')
        self.assertEqual(product.price, 'EGP1499.00')
        self.assertEqual(product.description, 'A lightweight product for outdoor use.')
        self.assertEqual(product.category, 'Jackets')
        self.assertEqual(product.rating, 4.7)

    def test_html_fallback_handles_missing_description(self):
        page = html.fromstring(
            '<html><head></head><body>'
            '<h1>Fallback Shoes</h1>'
            '<div>4.5 out of 5 stars from 100 reviews</div>'
            '<div>Current price EGP2,699.00</div>'
            '</body></html>'
        )
        link = ProductLink('Shoes', 'https://www.decathlon.eg/en/p/200-shoes.html')
        with patch.object(self.scraper, '_page', return_value=page):
            product = self.scraper._parse_product_page(link)
        self.assertEqual(product.name, 'Fallback Shoes')
        self.assertEqual(product.price, 'EGP2,699.00')
        self.assertIsNone(product.description)
        self.assertEqual(product.rating, 4.5)

    def test_round_robin_balances_categories(self):
        groups = {
            'Jackets': [ProductLink('Jackets', 'https://www.decathlon.eg/en/p/j1') for _ in range(2)],
            'Shoes': [ProductLink('Shoes', 'https://www.decathlon.eg/en/p/s1') for _ in range(2)],
        }
        result = DecathlonScraper._round_robin(groups)
        self.assertEqual([item.category for item in result], ['Jackets', 'Shoes', 'Jackets', 'Shoes'])

    def test_scrape_builds_category_urls_without_duplicate_en(self):
        groups = {
            'Jackets': [ProductLink('Jackets', 'https://www.decathlon.eg/en/p/1-jacket.html')],
            'Shoes': [ProductLink('Shoes', 'https://www.decathlon.eg/en/p/2-shoe.html')],
        }

        def fake_category_links(category, category_url):
            expected = {
                'Jackets': 'https://www.decathlon.eg/en/8517-jackets',
                'Shoes': 'https://www.decathlon.eg/en/8600-shoes',
            }
            self.assertEqual(category_url, expected[category])
            return groups[category]

        with patch.object(self.scraper, '_category_links', side_effect=fake_category_links), \
             patch.object(self.scraper, '_parse_product_page', side_effect=lambda link: sample_product(category=link.category)):
            products = list(self.scraper.scrape(limit=2))

        self.assertEqual(len(products), 2)

    def test_network_retry_recovers(self):
        replies = [httpx.Response(503), httpx.Response(200, text='OK')]
        with patch.object(self.scraper.session, 'get', side_effect=replies) as get, patch(
            'product_scraper.scraper.time.sleep'
        ):
            response = self.scraper._get('https://www.decathlon.eg/en/8517-jackets')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(get.call_count, 2)


class StorageTests(unittest.TestCase):
    def test_raw_json_has_only_required_fields(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'raw_products.json'
            save_raw_products(path, [sample_product()])
            row = json.loads(path.read_text(encoding='utf-8'))[0]
            self.assertEqual(
                set(row),
                {'name', 'price', 'url', 'description', 'category', 'rating'},
            )

    def test_enriched_round_trip(self):
        original = sample_product()
        original.summary = 'Short summary'
        original.ai_category = 'Outdoor Jacket'
        original.keywords = ['jacket', 'outdoor', 'lightweight']
        original.ai_status = 'ok'
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'products.json'
            save_products(path, [original])
            self.assertEqual(load_products(path), [original])


class GeminiTests(unittest.TestCase):
    def test_batch_matches_results_by_id(self):
        enricher = GeminiEnricher('test-key', 'gemini-test')
        self.addCleanup(enricher.close)
        products = [sample_product('Jacket', '1'), sample_product('Shoes', '2', 'Shoes')]
        response = Mock(status_code=200, headers={})
        response.raise_for_status.return_value = None
        response.json.return_value = {
            'candidates': [{
                'finishReason': 'STOP',
                'content': {'parts': [{'text': json.dumps({'results': [
                    {'id': 1, 'summary': 'Shoe summary', 'category': 'Shoes', 'keywords': ['shoe', 'sports', 'footwear']},
                    {'id': 0, 'summary': 'Jacket summary', 'category': 'Jacket', 'keywords': ['jacket', 'outdoor', 'warm']},
                ]})}]},
            }]
        }
        with patch.object(enricher.session, 'post', return_value=response):
            enricher.enrich_batch(products)
        self.assertEqual(products[0].summary, 'Jacket summary')
        self.assertEqual(products[1].summary, 'Shoe summary')
        self.assertTrue(all(product.ai_status == 'ok' for product in products))

    def test_rate_limit_is_retried(self):
        enricher = GeminiEnricher('test-key', 'gemini-test')
        self.addCleanup(enricher.close)
        rate_limited = Mock(status_code=429, headers={'Retry-After': '1'})
        success = Mock(status_code=200, headers={})
        success.raise_for_status.return_value = None
        success.json.return_value = {
            'candidates': [{
                'finishReason': 'STOP',
                'content': {'parts': [{'text': json.dumps({'results': [
                    {'id': 0, 'summary': 'Summary', 'category': 'Jacket', 'keywords': ['jacket', 'warm', 'outdoor']}
                ]})}]},
            }]
        }
        with patch.object(enricher.session, 'post', side_effect=[rate_limited, success]) as post, patch(
            'product_scraper.ai.time.sleep'
        ):
            enricher.enrich_batch([sample_product()])
        self.assertEqual(post.call_count, 2)


if __name__ == '__main__':
    unittest.main()
