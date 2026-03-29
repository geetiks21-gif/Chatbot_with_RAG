"""
============================================================
AI Agent MVP - RAG (Retrieval Augmented Generation) Engine
============================================================
Combines Vector Search + LLM for intelligent responses
Supports context-aware question answering
============================================================
"""

import logging
from typing import Optional, Dict, Any, List, Callable
from dataclasses import dataclass, field

from .llm_client import LLMClient, LLMResponse, create_messages
from .vector_store import VectorStore, SearchResult

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    """RAG response with context and metadata"""
    answer: str
    sources: List[SearchResult]
    llm_response: LLMResponse
    context_used: str
    confidence: float  # 0-1 based on source relevance
    metadata: Dict[str, Any] = field(default_factory=dict)


class RAGEngine:
    """
    RAG (Retrieval Augmented Generation) Engine
    
    Combines vector search with LLM generation for:
    - Context-aware question answering
    - Grounded responses with sources
    - Customizable retrieval and generation
    
    Usage:
        rag = RAGEngine(llm_client, vector_store, config)
        response = rag.query("What are the performance metrics?")
        print(response.answer)
        print(f"Sources: {response.sources}")
    """
    
    def __init__(
        self,
        llm_client: LLMClient,
        vector_store: VectorStore,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize RAG Engine
        
        Args:
            llm_client: Configured LLM client
            vector_store: Configured vector store
            config: RAG configuration with:
                - top_k: Number of documents to retrieve (default: 5)
                - min_relevance: Minimum relevance score (default: 0.3)
                - max_context_length: Max context chars (default: 8000)
                - include_sources: Include sources in response (default: True)
        """
        self.llm = llm_client
        self.store = vector_store
        self.config = config or {}
        
        # RAG parameters
        self.top_k = self.config.get("top_k", 5)
        self.min_relevance = self.config.get("min_relevance", 0.3)
        self.max_context_length = self.config.get("max_context_length", 8000)
        self.include_sources = self.config.get("include_sources", True)
        
        # Custom handlers
        self._pre_processors: List[Callable] = []
        self._post_processors: List[Callable] = []
        
        logger.info("Initialized RAG Engine")
    
    def query(
        self,
        question: str,
        system_prompt: Optional[str] = None,
        collection_name: Optional[str] = None,
        metadata_filter: Optional[Dict] = None,
        chat_history: Optional[List[Dict]] = None,
        **kwargs
    ) -> RAGResponse:
        """
        Query the RAG system with a question
        
        Args:
            question: User's question
            system_prompt: Custom system prompt (uses default if not specified)
            collection_name: Vector collection to search
            metadata_filter: Filter documents by metadata
            chat_history: Previous conversation for context
            **kwargs: Additional parameters for LLM
            
        Returns:
            RAGResponse with answer, sources, and metadata
        """
        # Pre-process question
        processed_question = question
        for processor in self._pre_processors:
            processed_question = processor(processed_question)
        
        # 1. Retrieve relevant documents
        sources = self.store.search(
            query=processed_question,
            top_k=self.top_k,
            collection_name=collection_name,
            where=metadata_filter
        )
        
        # Filter by relevance
        relevant_sources = [
            s for s in sources 
            if s.relevance_score >= self.min_relevance
        ]
        
        # 2. Build context from sources
        context = self._build_context(relevant_sources)
        
        # 3. Calculate confidence based on source relevance
        confidence = self._calculate_confidence(relevant_sources)
        
        # 4. Build prompt with context
        if system_prompt is None:
            system_prompt = self._get_default_system_prompt()
        
        if context:
            full_prompt = self._build_rag_prompt(system_prompt, context, processed_question)
        else:
            full_prompt = self._build_no_context_prompt(system_prompt, processed_question)
        
        # 5. Generate response
        messages = create_messages(
            user_input=processed_question,
            system_prompt=full_prompt,
            history=chat_history
        )
        
        llm_response = self.llm.generate(messages, **kwargs)
        
        # 6. Build RAG response
        answer = llm_response.content
        
        # Post-process answer
        for processor in self._post_processors:
            answer = processor(answer)
        
        return RAGResponse(
            answer=answer,
            sources=relevant_sources if self.include_sources else [],
            llm_response=llm_response,
            context_used=context,
            confidence=confidence,
            metadata={
                "total_sources_found": len(sources),
                "relevant_sources_used": len(relevant_sources),
                "collection": collection_name or self.store.default_collection
            }
        )
    
    def _build_context(self, sources: List[SearchResult]) -> str:
        """Build context string from search results"""
        if not sources:
            return ""
        
        context_parts = []
        current_length = 0
        
        for source in sources:
            # Check if we can add more context
            if current_length + len(source.content) > self.max_context_length:
                break
            
            # Format source with metadata
            source_text = f"[Source: {source.metadata.get('source', 'unknown')}]\n{source.content}"
            context_parts.append(source_text)
            current_length += len(source_text)
        
        return "\n\n---\n\n".join(context_parts)
    
    def _calculate_confidence(self, sources: List[SearchResult]) -> float:
        """Calculate confidence score based on source relevance"""
        if not sources:
            return 0.0
        
        # Average relevance of top sources
        avg_relevance = sum(s.relevance_score for s in sources) / len(sources)
        
        # Boost if multiple good sources
        source_count_factor = min(len(sources) / 3, 1.0)
        
        return min(avg_relevance * (0.7 + 0.3 * source_count_factor), 1.0)
    
    def _get_default_system_prompt(self) -> str:
        """Get default system prompt for RAG"""
        return """You are a helpful AI assistant that answers questions using the documents \
provided in the context below.

STRICT RULES:
1. Your answer MUST be grounded in the provided context.  
2. Quote or paraphrase relevant sections directly — do NOT fabricate information.
3. If the context contains the answer, even partially, use it and say which document it came from.
4. If the context truly does not contain enough information for the question, say:
   "I could not find that information in the uploaded documents." — then suggest what the user might look for.
5. Use markdown formatting (bullets, bold, tables) to make the answer easy to read.
6. When the question is about a document (e.g. a PDF), treat every chunk from that document as authoritative."""

    def _build_rag_prompt(self, system_prompt: str, context: str, question: str) -> str:
        """Build the full RAG prompt with context"""
        return f"""{system_prompt}

=== DOCUMENT CONTEXT (retrieved from your knowledge base) ===
{context}
=== END DOCUMENT CONTEXT ===

Using ONLY the document context above, answer the question below accurately and completely.
If you cannot find the answer in the context, say so explicitly.

Question: {question}"""

    def _build_no_context_prompt(self, system_prompt: str, question: str) -> str:
        """Build prompt when no relevant context found"""
        return f"""{system_prompt}

⚠️  No matching content was found in the knowledge base for this question.
Please tell the user exactly this, then offer general guidance if appropriate.

Question: {question}"""
    
    def add_pre_processor(self, processor: Callable[[str], str]):
        """Add a pre-processor for questions"""
        self._pre_processors.append(processor)
    
    def add_post_processor(self, processor: Callable[[str], str]):
        """Add a post-processor for answers"""
        self._post_processors.append(processor)
    
    def index_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
        collection_name: Optional[str] = None
    ) -> int:
        """
        Index documents for RAG retrieval
        
        Args:
            documents: List of text documents
            metadatas: Optional metadata for each document
            collection_name: Target collection
            
        Returns:
            Number of documents indexed
        """
        return self.store.add_documents(
            documents=documents,
            metadatas=metadatas,
            collection_name=collection_name
        )
    
    def index_file(
        self,
        file_path: str,
        chunk_size: int = 1000,
        overlap: int = 200,
        metadata: Optional[Dict] = None,
        collection_name: Optional[str] = None
    ) -> int:
        """
        Index a text file for RAG retrieval
        
        Args:
            file_path: Path to text file
            chunk_size: Size of text chunks
            overlap: Overlap between chunks
            metadata: Metadata to attach to all chunks
            collection_name: Target collection
            
        Returns:
            Number of chunks indexed
        """
        from .vector_store import chunk_text
        
        # Read file
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Chunk the text
        chunks = chunk_text(content, chunk_size, overlap)
        
        # Add source metadata
        base_metadata = metadata or {}
        base_metadata["source"] = file_path
        
        metadatas = [
            {**base_metadata, "chunk_index": i}
            for i in range(len(chunks))
        ]
        
        return self.store.add_documents(
            documents=chunks,
            metadatas=metadatas,
            collection_name=collection_name
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get RAG engine statistics"""
        return {
            "config": {
                "top_k": self.top_k,
                "min_relevance": self.min_relevance,
                "max_context_length": self.max_context_length
            },
            "collections": self.store.list_collections(),
            "llm_info": self.llm.get_info()
        }


# ============================================================
# Convenience Functions
# ============================================================

def create_rag_engine_from_yaml(yaml_path: str) -> RAGEngine:
    """
    Create RAG Engine from YAML configuration file
    
    Args:
        yaml_path: Path to settings.yaml file
        
    Returns:
        Configured RAGEngine instance
    """
    import yaml
    
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    llm = LLMClient(config.get("llm", {}))
    store = VectorStore(config.get("vector_db", {}))
    rag_config = config.get("rag", {})
    
    return RAGEngine(llm, store, rag_config)


class SimpleRAG:
    """
    Simplified RAG interface for quick setup
    
    Usage:
        rag = SimpleRAG.from_yaml("config/settings.yaml")
        rag.add_text("Your knowledge base text here...")
        answer = rag.ask("What is this about?")
    """
    
    def __init__(self, engine: RAGEngine):
        self.engine = engine
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> "SimpleRAG":
        """Create SimpleRAG from YAML config"""
        return cls(create_rag_engine_from_yaml(yaml_path))
    
    def add_text(self, text: str, source: str = "manual") -> int:
        """Add text to knowledge base"""
        from .vector_store import chunk_text
        chunks = chunk_text(text)
        metadatas = [{"source": source} for _ in chunks]
        return self.engine.index_documents(chunks, metadatas)
    
    def add_file(self, file_path: str) -> int:
        """Add file to knowledge base"""
        return self.engine.index_file(file_path)
    
    def ask(self, question: str) -> str:
        """Ask a question and get the answer"""
        response = self.engine.query(question)
        return response.answer
    
    def ask_with_sources(self, question: str) -> RAGResponse:
        """Ask a question and get full response with sources"""
        return self.engine.query(question)
