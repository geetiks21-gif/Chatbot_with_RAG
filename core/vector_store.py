"""
============================================================
AI Agent MVP - Vector Store (ChromaDB)
============================================================
Unified vector database interface for embeddings
Supports local and persistent storage
============================================================
"""

import os
import time
import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Standardized search result object"""
    id: str
    content: str
    metadata: Dict[str, Any]
    distance: float
    relevance_score: float  # 0-1, higher is better


class VectorStore:
    """
    Vector Store using ChromaDB
    
    Features:
    - Local or persistent storage
    - Multiple collections support
    - Automatic embedding generation
    - Similarity search with metadata filtering
    
    Usage:
        store = VectorStore(config)
        store.add_documents(collection, docs, metadatas)
        results = store.search(collection, query, top_k=5)
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Vector Store
        
        Args:
            config: Vector DB configuration with:
                - provider: "chromadb" (default)
                - persist_directory: Path for persistent storage
                - embedding_model: Model for embeddings
                - collection_name: Default collection name
        """
        self.config = config
        self.persist_directory = config.get("persist_directory", "./data/vector_db")
        self.embedding_model = config.get("embedding_model", "all-MiniLM-L6-v2")
        self.default_collection = config.get("collection_name", "default")
        
        # Ensure directory exists
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB
        self._init_chromadb()
        
        logger.info(f"Initialized VectorStore at: {self.persist_directory}")
    
    def _init_chromadb(self):
        """Initialize ChromaDB client and embedding function"""
        import chromadb
        from chromadb.config import Settings
        
        # Create persistent client
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Initialize embedding function
        try:
            from chromadb.utils import embedding_functions
            self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=self.embedding_model
            )
        except Exception as e:
            logger.warning(f"SentenceTransformer not available, using default embeddings: {e}")
            self.embedding_function = None
        
        # Track collections
        self._collections = {}
    
    def get_or_create_collection(self, name: Optional[str] = None) -> Any:
        """
        Get or create a collection
        
        Args:
            name: Collection name (uses default if not specified)
            
        Returns:
            ChromaDB collection object
        """
        collection_name = name or self.default_collection
        
        if collection_name not in self._collections:
            self._collections[collection_name] = self.client.get_or_create_collection(
                name=collection_name,
                embedding_function=self.embedding_function,
                metadata={"created": time.strftime("%Y-%m-%d %H:%M:%S")}
            )
        
        return self._collections[collection_name]
    
    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
        collection_name: Optional[str] = None
    ) -> int:
        """
        Add documents to the vector store
        
        Args:
            documents: List of text documents to add
            metadatas: Optional list of metadata dicts
            ids: Optional list of document IDs
            collection_name: Target collection (uses default if not specified)
            
        Returns:
            Number of documents added
        """
        collection = self.get_or_create_collection(collection_name)
        
        # Generate IDs if not provided
        if ids is None:
            import hashlib
            ids = [
                hashlib.md5(doc.encode()).hexdigest()[:16]
                for doc in documents
            ]
        
        # Ensure metadatas if not provided
        if metadatas is None:
            metadatas = [{"source": "unknown"} for _ in documents]
        
        # Add to collection
        collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        logger.info(f"Added {len(documents)} documents to collection '{collection_name or self.default_collection}'")
        return len(documents)
    
    def add_document(
        self,
        document: str,
        metadata: Optional[Dict] = None,
        doc_id: Optional[str] = None,
        collection_name: Optional[str] = None
    ) -> str:
        """
        Add a single document to the vector store
        
        Args:
            document: Text document to add
            metadata: Optional metadata dict
            doc_id: Optional document ID
            collection_name: Target collection
            
        Returns:
            Document ID
        """
        if doc_id is None:
            import hashlib
            doc_id = hashlib.md5(document.encode()).hexdigest()[:16]
        
        self.add_documents(
            documents=[document],
            metadatas=[metadata or {"source": "unknown"}],
            ids=[doc_id],
            collection_name=collection_name
        )
        
        return doc_id
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        collection_name: Optional[str] = None,
        where: Optional[Dict] = None,
        where_document: Optional[Dict] = None
    ) -> List[SearchResult]:
        """
        Search for similar documents
        
        Args:
            query: Search query text
            top_k: Number of results to return
            collection_name: Collection to search (uses default if not specified)
            where: Metadata filter (e.g., {"category": "reports"})
            where_document: Document content filter
            
        Returns:
            List of SearchResult objects sorted by relevance
        """
        collection = self.get_or_create_collection(collection_name)
        
        # Build query arguments
        query_args = {
            "query_texts": [query],
            "n_results": top_k
        }
        
        if where:
            query_args["where"] = where
        if where_document:
            query_args["where_document"] = where_document
        
        # Execute search
        results = collection.query(**query_args)
        
        # Convert to SearchResult objects
        search_results = []
        
        if results and results.get("documents"):
            documents = results["documents"][0]
            distances = results.get("distances", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            ids = results.get("ids", [[]])[0]
            
            for i, doc in enumerate(documents):
                # Convert distance to relevance score (0-1, higher is better)
                distance = distances[i] if i < len(distances) else 0
                relevance = max(0, 1 - (distance / 2))  # Normalize distance
                
                search_results.append(SearchResult(
                    id=ids[i] if i < len(ids) else f"doc_{i}",
                    content=doc,
                    metadata=metadatas[i] if i < len(metadatas) else {},
                    distance=distance,
                    relevance_score=relevance
                ))
        
        return search_results
    
    def delete_documents(
        self,
        ids: List[str],
        collection_name: Optional[str] = None
    ) -> int:
        """
        Delete documents by ID
        
        Args:
            ids: List of document IDs to delete
            collection_name: Target collection
            
        Returns:
            Number of documents deleted
        """
        collection = self.get_or_create_collection(collection_name)
        collection.delete(ids=ids)
        
        logger.info(f"Deleted {len(ids)} documents from collection '{collection_name or self.default_collection}'")
        return len(ids)
    
    def delete_collection(self, collection_name: str) -> bool:
        """
        Delete an entire collection
        
        Args:
            collection_name: Name of collection to delete
            
        Returns:
            True if successful
        """
        try:
            self.client.delete_collection(collection_name)
            if collection_name in self._collections:
                del self._collections[collection_name]
            logger.info(f"Deleted collection: {collection_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete collection {collection_name}: {e}")
            return False
    
    def get_collection_stats(self, collection_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Get statistics for a collection
        
        Args:
            collection_name: Target collection
            
        Returns:
            Dict with count, metadata, etc.
        """
        collection = self.get_or_create_collection(collection_name)
        
        return {
            "name": collection.name,
            "count": collection.count(),
            "metadata": collection.metadata
        }
    
    def list_collections(self) -> List[str]:
        """
        List all collection names
        
        Returns:
            List of collection names
        """
        collections = self.client.list_collections()
        return [c.name for c in collections]
    
    def update_document(
        self,
        doc_id: str,
        document: Optional[str] = None,
        metadata: Optional[Dict] = None,
        collection_name: Optional[str] = None
    ) -> bool:
        """
        Update an existing document
        
        Args:
            doc_id: Document ID to update
            document: New document text (optional)
            metadata: New metadata (optional)
            collection_name: Target collection
            
        Returns:
            True if successful
        """
        collection = self.get_or_create_collection(collection_name)
        
        update_args = {"ids": [doc_id]}
        if document:
            update_args["documents"] = [document]
        if metadata:
            update_args["metadatas"] = [metadata]
        
        collection.update(**update_args)
        return True
    
    def reset(self) -> bool:
        """
        Reset the entire vector store (delete all data)
        
        Returns:
            True if successful
        """
        try:
            self.client.reset()
            self._collections = {}
            logger.warning("Vector store has been reset - all data deleted")
            return True
        except Exception as e:
            logger.error(f"Failed to reset vector store: {e}")
            return False
    
    def health_check(self) -> bool:
        """Check if vector store is healthy"""
        try:
            self.client.heartbeat()
            return True
        except Exception as e:
            logger.error(f"Vector store health check failed: {e}")
            return False


# ============================================================
# Convenience Functions
# ============================================================

def create_vector_store_from_yaml(yaml_path: str) -> VectorStore:
    """
    Create VectorStore from YAML configuration file
    
    Args:
        yaml_path: Path to settings.yaml file
        
    Returns:
        Configured VectorStore instance
    """
    import yaml
    
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return VectorStore(config.get("vector_db", {}))


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200,
    separator: str = "\n\n"
) -> List[str]:
    """
    Split text into overlapping chunks for embedding
    
    Args:
        text: Text to split
        chunk_size: Target chunk size in characters
        overlap: Overlap between chunks
        separator: Preferred split point
        
    Returns:
        List of text chunks
    """
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        # Find end of chunk
        end = start + chunk_size
        
        if end < len(text):
            # Try to find a good breaking point
            break_point = text.rfind(separator, start, end)
            if break_point > start:
                end = break_point + len(separator)
            else:
                # Fall back to sentence end
                for punct in [". ", "! ", "? ", "\n"]:
                    bp = text.rfind(punct, start, end)
                    if bp > start:
                        end = bp + len(punct)
                        break
        
        chunks.append(text[start:end].strip())
        start = end - overlap
    
    return [c for c in chunks if c]  # Remove empty chunks
