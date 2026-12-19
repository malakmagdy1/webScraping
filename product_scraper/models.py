from dataclasses import asdict, dataclass, field


@dataclass
class Product:
    name: str
    price: str | None
    url: str
    description: str | None = None
    category: str | None = None
    rating: float | None = None
    summary: str | None = None
    ai_category: str | None = None
    keywords: list[str] = field(default_factory=list)
    ai_status: str = 'pending'

    def raw_dict(self) -> dict:
        """Return only the fields required by the scraping part of the task."""
        return {
            'name': self.name,
            'price': self.price,
            'url': self.url,
            'description': self.description,
            'category': self.category,
            'rating': self.rating,
        }

    def to_dict(self) -> dict:
        """Return the complete record, including AI enrichment fields."""
        return asdict(self)
