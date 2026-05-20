"""
Knowledge base builder — multiple sources + on-demand indexing for unknown cities.
Run once to pre-index: python -m src.knowledge_base
Unknown cities are indexed automatically at query time.
"""

import time
import hashlib
from typing import List, Optional
import wikipedia
import requests
import random

from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

from config import settings

CITIES = [
    "Tokyo", "Paris", "Singapore", "London", "New York City",
    "Bangkok", "Bali", "Dubai", "Sydney", "Barcelona",
    "Macau", "Hong Kong", "Kyoto", "Amsterdam", "Rome",
]

WIKI_TOPICS = [
    "{city}",
    "{city} tourism",
    "{city} culture",
    "{city} cuisine",
    "{city} transport",
]

REQUEST_DELAY = 8.0      # seconds between requests
MAX_RETRIES   = 3        # retry failed requests


class KnowledgeBaseBuilder:

    def __init__(self):
        settings.validate()
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=settings.OPENAI_API_KEY,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ". ", " "],
        )
        pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        self.index_name = "travel-knowledge-base"
        existing = [idx.name for idx in pc.list_indexes()]
        if self.index_name not in existing:
            print(f"Creating index: {self.index_name}")
            pc.create_index(
                name=self.index_name,
                dimension=1536,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        self.index = pc.Index(self.index_name)

        # Track which cities are indexed to avoid redundant work
        self._indexed_cities: set = set()

    # ------------------------------------------------------------------ #
    #  Shared helpers                                                       #
    # ------------------------------------------------------------------ #

    def _chunk_and_upsert(self, text: str, metadata: dict):
        """Split text into chunks, embed, and upsert into Pinecone."""
        if not text or not text.strip():
            return 0
        chunks = self.splitter.split_text(text)
        if not chunks:
            return 0

        embeddings = self.embeddings.embed_documents(chunks)
        vectors = []
        for chunk, embedding in zip(chunks, embeddings):
            vec_id = hashlib.md5(
                f"{metadata.get('source','')}{metadata.get('city','')}{chunk[:80]}".encode()
            ).hexdigest()
            vectors.append({
                "id": vec_id,
                "values": embedding,
                "metadata": {**metadata, "text": chunk},
            })

        for i in range(0, len(vectors), 100):
            self.index.upsert(vectors=vectors[i:i+100])

        return len(vectors)

    def is_city_indexed(self, city: str) -> bool:
        """Check whether a city already has vectors in the KB."""
        if city.lower() in self._indexed_cities:
            return True
        try:
            results = self.index.query(
                vector=self.embeddings.embed_query(city),
                filter={"city": city.lower(), "type": "knowledge"},
                top_k=1,
                include_metadata=False,
            )
            indexed = len(results.matches) > 0
            if indexed:
                self._indexed_cities.add(city.lower())
            return indexed
        except Exception:
            return False
        
    def _fetch_with_retry(self, fetch_fn, *args, **kwargs):
        """
        Retry a fetch function up to MAX_RETRIES times with
        exponential backoff. Handles empty response errors.
        """
        for attempt in range(MAX_RETRIES):
            try:
                result = fetch_fn(*args, **kwargs)
                return result
            except Exception as e:
                error_str = str(e)
                if "Expecting value" in error_str or "line 1 column 1" in error_str:
                    wait = REQUEST_DELAY * (2 ** attempt) + random.uniform(0.5, 1.5)
                    print(f"    ⏳ Rate limited — waiting {wait:.1f}s before retry {attempt+1}/{MAX_RETRIES}")
                    time.sleep(wait)
                else:
                    raise   # non-rate-limit error, don't retry
        raise Exception(f"Failed after {MAX_RETRIES} retries")

    # ------------------------------------------------------------------ #
    #  Source 1: Wikipedia                                                  #
    # ------------------------------------------------------------------ #

    def index_wikipedia(self, city: str) -> int:
        """Fetch Wikipedia articles for a city and index them."""
        total = 0
        for template in WIKI_TOPICS:
            topic = template.format(city=city)
            try:
                page = self._fetch_with_retry(wikipedia.page, topic, auto_suggest=False)
                n = self._chunk_and_upsert(page.content, {
                    "source": "wikipedia",
                    "city": city.lower(),
                    "topic": topic,
                    "url": page.url,
                    "type": "knowledge",
                })
                total += n
                print(f"    ✓ Wikipedia: {topic} ({n} chunks)")
                time.sleep(0.3)

            except wikipedia.exceptions.DisambiguationError as e:
                try:
                    page = self._fetch_with_retry(wikipedia.page, e.options[0])
                    n = self._chunk_and_upsert(page.content, {
                        "source": "wikipedia",
                        "city": city.lower(),
                        "topic": topic,
                        "type": "knowledge",
                    })
                    total += n
                    print(f"    ✓ Wikipedia: {topic} → {e.options[0]} ({n} chunks)")
                except Exception:
                    print(f"    ✗ Wikipedia: {topic} — disambiguation failed")

            except wikipedia.exceptions.PageError:
                print(f"    ✗ Wikipedia: {topic} — not found")
            except wikipedia.exceptions.HTTPTimeoutError:
                print(f"    ✗ Wikipedia: {topic} — timed out")
            except Exception as e:
                print(f"    ✗ Wikipedia: {topic} — {e}")

            time.sleep(REQUEST_DELAY)

        return total

    # ------------------------------------------------------------------ #
    #  Source 2: Wikivoyage                                                 #
    # ------------------------------------------------------------------ #

    def index_wikivoyage(self, city: str) -> int:
        """
        Fetch the Wikivoyage article for a city via their API.
        Wikivoyage is specifically written for travellers — practical
        tips, neighbourhood guides, budget advice, local transport.
        Much more useful than Wikipedia for travel planning.
        """
        url = "https://en.wikivoyage.org/w/api.php"
        params = {
            "action": "query",
            "titles": city,
            "prop": "extracts",
            "explaintext": True,
            "exsectionformat": "plain",
            "format": "json",
        }
        headers = {
            "User-Agent": "TravelPlannerBot/1.0 (educational project; contact@example.com)",
            "Accept": "application/json",
        }

        for attempt in range(MAX_RETRIES):
            try:
                time.sleep(REQUEST_DELAY)   # wait before every request
                response = requests.get(url, params=params, headers=headers, timeout=10)

                # Empty body means rate limited — retry with backoff
                if not response.text or not response.text.strip():
                    wait = REQUEST_DELAY * (2 ** attempt) + random.uniform(0.5, 1.5)
                    print(f"    ⏳ Wikivoyage rate limited — waiting {wait:.1f}s")
                    time.sleep(wait)
                    continue

                data = response.json()
                pages = data.get("query", {}).get("pages", {})

                for page_id, page in pages.items():
                    if page_id == "-1":
                        print(f"    ✗ Wikivoyage: {city} — not found")
                        return 0

                    text = page.get("extract", "")
                    if not text:
                        print(f"    ✗ Wikivoyage: {city} — empty content")
                        return 0

                    n = self._chunk_and_upsert(text, {
                        "source": "wikivoyage",
                        "city": city.lower(),
                        "topic": f"{city} travel guide",
                        "url": f"https://en.wikivoyage.org/wiki/{city.replace(' ', '_')}",
                        "type": "knowledge",
                    })
                    print(f"    ✓ Wikivoyage: {city} ({n} chunks)")
                    return n

            except requests.exceptions.Timeout:
                print(f"    ✗ Wikivoyage: {city} — timeout")
                return 0
            except ValueError:
                # response.json() failed — empty response, retry
                wait = REQUEST_DELAY * (2 ** attempt) + random.uniform(0.5, 1.5)
                print(f"    ⏳ Wikivoyage empty response — waiting {wait:.1f}s")
                time.sleep(wait)
            except Exception as e:
                print(f"    ✗ Wikivoyage: {city} — {e}")
                return 0

        print(f"    ✗ Wikivoyage: {city} — failed after {MAX_RETRIES} retries")
        return 0

    # ------------------------------------------------------------------ #
    #  On-demand indexing (called at query time for unknown cities)         #
    # ------------------------------------------------------------------ #

    def index_city_on_demand(self, city: str):
        """
        Index a city that wasn't pre-indexed. Called automatically
        by the RAG engine when it detects a cache miss.
        Runs all three sources and marks the city as indexed.
        """
        if self.is_city_indexed(city):
            return  # already done, nothing to do

        print(f"\n  On-demand indexing: {city}")
        self.index_wikipedia(city)
        self.index_wikivoyage(city)
        self._indexed_cities.add(city.lower())
        print(f"  On-demand indexing complete for {city}")

    # ------------------------------------------------------------------ #
    #  Batch build (run once)                                              #
    # ------------------------------------------------------------------ #

    def build(self, cities: List[str] = None):
        cities = cities or CITIES
        print(f"\nBuilding knowledge base for {len(cities)} cities...")
        for city in cities:
            print(f"\n  {city}")
            self.index_wikipedia(city)
            self.index_wikivoyage(city)
            self._indexed_cities.add(city.lower())

        stats = self.index.describe_index_stats()
        print(f"\nDone. Total vectors: {stats.total_vector_count}")


if __name__ == "__main__":
    builder = KnowledgeBaseBuilder()
    builder.build()