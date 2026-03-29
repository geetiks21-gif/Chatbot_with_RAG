"""Quick test script for end-to-end RAG query"""
import yaml
import logging

logging.basicConfig(level=logging.INFO)

from core.vector_store import VectorStore
from core.llm_client import LLMClient
from core.rag_engine import RAGEngine

# Load config
with open("config/settings.yaml") as f:
    cfg = yaml.safe_load(f)

# Init components
store = VectorStore(cfg.get("vector_db", {}))
llm = LLMClient(cfg.get("llm", {}))
rag = RAGEngine(llm, store, cfg.get("rag", {}))

# Query
question = "What is the Total Amount Payable?"
print(f"\nQuestion: {question}")
print("=" * 60)

resp = rag.query(question)

print(f"ANSWER: {resp.answer}")
print("=" * 60)
print(f"Confidence: {resp.confidence:.3f}")
print(f"Sources used: {resp.metadata}")
for s in resp.sources:
    src = s.metadata.get("source", "unknown")
    print(f"  - {src} (score: {s.relevance_score:.3f})")
