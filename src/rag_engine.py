"""
Multi-hop RAG engine — queries pre-indexed Pinecone KB (Wikipedia + Wikivoyage).
Hop 1: broad retrieval on the original sub-task query.
Hop 2: targeted retrieval on LLM-generated follow-up queries from hop 1 results.
"""

from typing import List
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from pinecone import Pinecone

from config import settings
from src.knowledge_base import KnowledgeBaseBuilder
from src.logger import log


class MultiHopRAGEngine:

    def __init__(self):
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=settings.OPENAI_API_KEY,
        )
        # Deterministic LLM for follow-up query generation
        self.llm = ChatOpenAI(
            model=settings.LLM_MODEL,
            temperature=0,
            openai_api_key=settings.OPENAI_API_KEY,
        )
        pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        self.index = pc.Index("travel-knowledge-base")

        # Shared builder — used only for on-demand indexing of unknown cities
        self.kb_builder = KnowledgeBaseBuilder()

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _retrieve(self, query: str, city: str = None, k: int = 4) -> List[dict]:
        """
        Single retrieval hop against the Pinecone KB.
        Optionally filters by city so results stay relevant.
        Returns list of chunk dicts with text, source, topic, score.
        """
        vector = self.embeddings.embed_query(query)

        filter_clause = {"type": "knowledge"}
        if city:
            filter_clause["city"] = city.lower()

        results = self.index.query(
            vector=vector,
            filter=filter_clause,
            top_k=k,
            include_metadata=True,
        )

        return [
            {
                "text":   match.metadata.get("text", ""),
                "source": match.metadata.get("source", "unknown"),
                "topic":  match.metadata.get("topic", ""),
                "score":  match.score,
            }
            for match in results.matches
            if match.score > 0.3
        ]

    def _generate_followup_queries(
        self, original_query: str, hop1_context: str
    ) -> List[str]:
        """
        Ask the LLM to read hop 1 results and produce 3 specific
        follow-up queries for hop 2. This is the core of multi-hop —
        each hop is informed by what the previous hop found.
        """
        response = self.llm.invoke([
            SystemMessage(content=(
                "You are a travel research assistant. "
                "Given an initial question and context already retrieved "
                "from a travel knowledge base (Wikipedia and Wikivoyage), "
                "generate 3 specific follow-up queries to retrieve more detailed "
                "information from the same knowledge base. "
                "Focus on gaps in the current context — specific neighbourhoods, "
                "attractions, practical tips, or local details not yet covered. "
                "Output ONLY a numbered list, nothing else."
            )),
            HumanMessage(content=(
                f"Original question: {original_query}\n\n"
                f"Context already retrieved:\n{hop1_context}\n\n"
                "Generate 3 specific follow-up queries to fill the gaps:"
            )),
        ])

        return [
            line.split(".", 1)[-1].strip()
            for line in response.content.strip().splitlines()
            if line.strip() and line.strip()[0].isdigit()
        ][:3]

    def _deduplicate(self, chunks: List[dict]) -> List[dict]:
        """Remove near-duplicate chunks using first 120 chars as fingerprint."""
        seen, unique = set(), []
        for chunk in chunks:
            fp = chunk["text"][:120].strip()
            if fp not in seen:
                seen.add(fp)
                unique.append(chunk)
        return unique

    def _format_context(self, chunks: List[dict]) -> str:
        """Format chunks into a prompt-ready string with source labels."""
        sections = []
        for i, chunk in enumerate(chunks, 1):
            label = f"[{chunk['source']} — {chunk['topic']}]"
            sections.append(f"Source {i} {label}:\n{chunk['text']}")
        return "\n\n---\n\n".join(sections)

    # ------------------------------------------------------------------ #
    #  Public method                                                        #
    # ------------------------------------------------------------------ #

    def multi_hop_retrieve(self, query: str, city: str = None) -> str:
        """
        Two-hop retrieval against the pre-indexed KB.

        Hop 1 — broad retrieval on the original query.
        Hop 2 — targeted retrieval on LLM-generated follow-up queries
                 derived from hop 1 results.

        Returns a formatted string ready to inject into the executor prompt,
        or empty string if nothing relevant found (executor falls back
        to tools + LLM knowledge).
        """

        log(f"RAG | query='{query}' | city='{city}'")
        # On-demand indexing: if city not in KB yet, index it now
        if city and not self.kb_builder.is_city_indexed(city):
            print(f"  [RAG] KB miss for '{city}' — indexing on demand...")
            self.kb_builder.index_city_on_demand(city)

        # ----- Hop 1: broad retrieval ---------------------------------- #
        print(f"  [RAG] Hop 1: '{query}'")
        hop1_chunks = self._retrieve(query, city=city, k=4)

        if not hop1_chunks:
            print(f"  [RAG] No results for '{query}' — skipping")
            log(f"RAG | no results — skipping")
            return ""

        log(f"RAG | hop 1 returned {len(hop1_chunks)} chunks")
        hop1_text = "\n\n".join(c["text"] for c in hop1_chunks)

        # ----- Generate follow-up queries ------------------------------ #
        followups = self._generate_followup_queries(query, hop1_text)
        print(f"  [RAG] Follow-ups: {followups}")
        log(f"RAG | hop 2 follow-ups: {followups}")

        # ----- Hop 2: targeted retrieval ------------------------------- #
        hop2_chunks = []
        for fq in followups:
            print(f"  [RAG] Hop 2: '{fq}'")
            chunks = self._retrieve(fq, city=city, k=3)
            log(f"RAG | hop 2 '{fq}' -> {len(chunks)} chunks")
            hop2_chunks.extend(self._retrieve(fq, city=city, k=3))

        # ----- Merge, deduplicate, rank by score ----------------------- #
        all_chunks = self._deduplicate(hop1_chunks + hop2_chunks)
        all_chunks.sort(key=lambda c: c["score"], reverse=True)
        top_chunks = all_chunks[:8]

        log(f"RAG | done — {len(top_chunks)} chunks after dedup")
        return self._format_context(top_chunks)