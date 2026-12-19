import json
from pathlib import Path
from urllib.parse import urlsplit

from .models import Product


def _write_json(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    temporary.replace(path)


def save_raw_products(path: Path, products: list[Product]) -> None:
    _write_json(path, [product.raw_dict() for product in products])


def save_products(path: Path, products: list[Product]) -> None:
    _write_json(path, [product.to_dict() for product in products])


def load_products(path: Path) -> list[Product]:
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, list):
        raise ValueError('Expected a JSON array of products')

    products = [Product(**record) for record in data]
    for product in products:
        parsed = urlsplit(product.url) if isinstance(product.url, str) else None
        if (
            not isinstance(product.name, str)
            or not product.name.strip()
            or parsed is None
            or parsed.scheme != 'https'
            or parsed.netloc.lower() not in {'decathlon.eg', 'www.decathlon.eg'}
        ):
            raise ValueError('Invalid product name or Decathlon Egypt URL')

    if len({product.url for product in products}) != len(products):
        raise ValueError('Duplicate product URLs in input')

    return products
