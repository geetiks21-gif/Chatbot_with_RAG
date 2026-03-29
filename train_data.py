#!/usr/bin/env python
"""
============================================================
AI Agent MVP - RAG Data Training Script
============================================================
Train your AI Agent with your own documents!

This script:
1. Loads documents from a folder (PDF, TXT, MD, CSV, JSON)
2. Splits them into optimal chunks
3. Creates embeddings and stores in vector database
4. Makes your documents searchable by the AI

Usage:
    python train_data.py                    # Use default config
    python train_data.py --source ./docs    # Custom source folder
    python train_data.py --collection mydata # Custom collection name
    python train_data.py --reset            # Clear existing data first
    
============================================================
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent))

import yaml

from core.document_loaders import DirectoryLoader, Document, load_document
from core.text_chunker import create_chunker, TextChunk
from core.vector_store import VectorStore
from core.resume_processor import ResumeProcessor, detect_resume

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================
# Default Configuration
# ============================================================

DEFAULT_CONFIG = {
    "source_directory": "./docs",
    "collection_name": "ai_agent_knowledge",
    "chunking": {
        "strategy": "recursive",  # fixed, sentence, recursive, markdown
        "chunk_size": 1500,        # larger chunks preserve more context per retrieval
        "chunk_overlap": 300       # bigger overlap keeps cross-chunk context
    },
    # PDF-specific chunking (overrides above for .pdf files)
    "pdf_chunking": {
        "strategy": "recursive",
        "chunk_size": 2000,        # PDFs benefit from larger windows
        "chunk_overlap": 400
    },
    "vector_db": {
        "persist_directory": "./data/vector_db",
        "embedding_model": "all-MiniLM-L6-v2"
    },
    "file_types": [".txt", ".md", ".pdf", ".csv", ".json", ".docx", ".doc"],
    "exclude_patterns": ["*.tmp", "*.bak", ".*", "__pycache__"]
}


def load_training_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load training configuration from YAML file
    
    Falls back to defaults if file not found.
    """
    config = DEFAULT_CONFIG.copy()
    
    # Try custom config path
    if config_path and Path(config_path).exists():
        with open(config_path, 'r') as f:
            custom_config = yaml.safe_load(f)
            if custom_config:
                config.update(custom_config)
    
    # Try default config locations
    else:
        for path in ["training_config.yaml", "config/training_config.yaml"]:
            if Path(path).exists():
                with open(path, 'r') as f:
                    custom_config = yaml.safe_load(f)
                    if custom_config:
                        config.update(custom_config)
                break
    
    return config


class RAGTrainer:
    """
    RAG Data Trainer
    
    Handles the complete pipeline for training RAG with documents:
    1. Load documents from various sources
    2. Chunk documents into optimal sizes
    3. Generate embeddings and store in vector database
    
    Usage:
        trainer = RAGTrainer(config)
        stats = trainer.train("./my_documents")
        print(f"Trained {stats['documents_processed']} documents!")
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None, resume_mode: bool = False):
        """
        Initialize trainer with configuration
        
        Args:
            config: Training configuration (uses defaults if not provided)
            resume_mode: Enable resume document preprocessing
        """
        self.config = config or load_training_config()
        self.resume_mode = resume_mode
        
        # Initialize vector store
        self.vector_store = VectorStore(self.config.get("vector_db", {}))
        
        # Initialize chunkers (default + PDF-specific)
        chunk_config = self.config.get("chunking", {})
        self.chunker = create_chunker(
            strategy=chunk_config.get("strategy", "recursive"),
            chunk_size=chunk_config.get("chunk_size", 1500),
            chunk_overlap=chunk_config.get("chunk_overlap", 300)
        )
        pdf_chunk_config = self.config.get("pdf_chunking", chunk_config)
        self.pdf_chunker = create_chunker(
            strategy=pdf_chunk_config.get("strategy", "recursive"),
            chunk_size=pdf_chunk_config.get("chunk_size", 2000),
            chunk_overlap=pdf_chunk_config.get("chunk_overlap", 400)
        )
        
        # Initialize resume processor if needed
        self.resume_processor = ResumeProcessor() if resume_mode else None
        
        if resume_mode:
            logger.info("RAG Trainer initialized (RESUME MODE ENABLED)")
        else:
            logger.info("RAG Trainer initialized")
    
    def train(
        self,
        source_path: Optional[str] = None,
        collection_name: Optional[str] = None,
        reset_collection: bool = False
    ) -> Dict[str, Any]:
        """
        Train RAG with documents from source path
        
        Args:
            source_path: Path to documents (file or directory)
            collection_name: Name of vector collection
            reset_collection: Clear existing data before training
            
        Returns:
            Statistics about the training process
        """
        source = source_path or self.config.get("source_directory", "./data/documents")
        collection = collection_name or self.config.get("collection_name", "ai_agent_knowledge")
        
        stats = {
            "start_time": datetime.now().isoformat(),
            "source_path": source,
            "collection_name": collection,
            "files_found": 0,
            "documents_loaded": 0,
            "chunks_created": 0,
            "chunks_stored": 0,
            "errors": []
        }
        
        logger.info("=" * 60)
        logger.info("RAG DATA TRAINING")
        logger.info("=" * 60)
        logger.info(f"Source: {source}")
        logger.info(f"Collection: {collection}")
        
        # Reset collection if requested
        if reset_collection:
            logger.info("Resetting collection...")
            self._reset_collection(collection)
        
        # Load documents
        logger.info("-" * 40)
        logger.info("Step 1: Loading Documents")
        logger.info("-" * 40)
        
        documents = self._load_documents(source, stats)
        stats["documents_loaded"] = len(documents)
        
        if not documents:
            logger.warning("No documents found to process!")
            return stats
        
        logger.info(f"✅ Loaded {len(documents)} documents")
        
        # Chunk documents
        logger.info("-" * 40)
        logger.info("Step 2: Chunking Documents")
        logger.info("-" * 40)

        all_chunks = []
        for doc in documents:
            # Use PDF-specific chunker for PDFs (larger chunks, more overlap)
            if doc.doc_type == "pdf" or doc.source.lower().endswith(".pdf"):
                chunker = self.pdf_chunker
            else:
                chunker = self.chunker
            chunks = chunker.chunk(doc.content, doc.metadata)
            all_chunks.extend(chunks)
            logger.info(f"  {doc.doc_type.upper():6s} | {Path(doc.source).name} → {len(chunks)} chunks")
        
        stats["chunks_created"] = len(all_chunks)
        logger.info(f"✅ Created {len(all_chunks)} chunks")
        
        # Store in vector database
        logger.info("-" * 40)
        logger.info("Step 3: Storing in Vector Database")
        logger.info("-" * 40)
        
        stored_count = self._store_chunks(all_chunks, collection)
        stats["chunks_stored"] = stored_count
        
        logger.info(f"✅ Stored {stored_count} chunks in collection '{collection}'")
        
        # Final summary
        stats["end_time"] = datetime.now().isoformat()
        self._print_summary(stats)
        
        return stats
    
    def _load_documents(self, source: str, stats: Dict) -> List[Document]:
        """Load documents from source"""
        source_path = Path(source)
        
        if source_path.is_file():
            # Single file
            stats["files_found"] = 1
            docs = load_document(str(source_path))
            return self._process_documents_for_resume(docs)
        
        elif source_path.is_dir():
            # Directory of files
            loader = DirectoryLoader(
                directory=str(source_path),
                recursive=True,
                exclude_patterns=self.config.get("exclude_patterns", [])
            )
            
            # Count files first
            files = list(source_path.rglob("*"))
            files = [f for f in files if f.is_file() and f.suffix.lower() in self.config.get("file_types", [])]
            stats["files_found"] = len(files)
            
            docs = loader.load_all()
            return self._process_documents_for_resume(docs)
        
        else:
            logger.error(f"Source path not found: {source}")
            stats["errors"].append(f"Source path not found: {source}")
            return []
    
    def _process_documents_for_resume(self, documents: List[Document]) -> List[Document]:
        """
        Process documents with resume enhancement if enabled.
        
        Detects resume documents and enriches them with:
        - Context headers (name, company, role)
        - Synthetic Q&A pairs for common questions
        """
        if not self.resume_mode or not self.resume_processor:
            return documents
        
        processed_docs = []
        qa_docs_to_add = []
        
        for doc in documents:
            # Check if this looks like a resume
            is_resume = detect_resume(doc.content, doc.metadata.get("file_name", ""))
            
            if is_resume:
                logger.info(f"  📋 Processing resume: {doc.metadata.get('file_name', 'Unknown')}")
                
                # Process the resume
                enriched_content, enriched_metadata, qa_documents = self.resume_processor.process(
                    content=doc.content,
                    source=doc.source,
                    metadata=doc.metadata
                )
                
                # Create enriched document
                enriched_doc = Document(
                    content=enriched_content,
                    metadata=enriched_metadata,
                    source=doc.source,
                    doc_type="resume"
                )
                processed_docs.append(enriched_doc)
                
                # Create Q&A documents
                for qa in qa_documents:
                    qa_doc = Document(
                        content=qa["content"],
                        metadata=qa["metadata"],
                        source=qa["source"],
                        doc_type=qa["doc_type"]
                    )
                    qa_docs_to_add.append(qa_doc)
                
                logger.info(f"    ✅ Created {len(qa_documents)} Q&A pairs")
            else:
                # Not a resume, keep as is
                processed_docs.append(doc)
        
        # Add Q&A documents
        processed_docs.extend(qa_docs_to_add)
        
        if qa_docs_to_add:
            logger.info(f"  📚 Total Q&A documents added: {len(qa_docs_to_add)}")
        
        return processed_docs
    
    def _store_chunks(self, chunks: List[TextChunk], collection: str) -> int:
        """Store chunks in vector database"""
        if not chunks:
            return 0
        
        documents = [chunk.content for chunk in chunks]
        metadatas = [
            {
                **chunk.metadata,
                "chunk_index": chunk.chunk_index,
                "total_chunks": chunk.total_chunks,
                "trained_at": datetime.now().isoformat()
            }
            for chunk in chunks
        ]
        
        # Generate stable, unique IDs based on source path + chunk index
        # Using source ensures the same file always gets the same IDs,
        # so re-training with --reset doesn't leave orphan embeddings.
        import hashlib
        ids = [
            hashlib.md5(
                f"{chunk.metadata.get('source', chunk.content[:30])}::chunk_{chunk.chunk_index}".encode()
            ).hexdigest()[:16]
            for chunk in chunks
        ]
        
        # Store in batches to avoid memory issues
        batch_size = 100
        stored = 0
        
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i+batch_size]
            batch_meta = metadatas[i:i+batch_size]
            batch_ids = ids[i:i+batch_size]
            
            try:
                count = self.vector_store.add_documents(
                    documents=batch_docs,
                    metadatas=batch_meta,
                    ids=batch_ids,
                    collection_name=collection
                )
                stored += count
                logger.info(f"  Batch {i//batch_size + 1}: Stored {count} chunks")
            except Exception as e:
                logger.error(f"  Batch {i//batch_size + 1}: Error - {e}")
        
        return stored
    
    def _reset_collection(self, collection: str):
        """Reset/clear a collection"""
        try:
            self.vector_store.client.delete_collection(collection)
            logger.info(f"  Deleted collection '{collection}'")
        except Exception as e:
            logger.debug(f"  Collection '{collection}' doesn't exist or error: {e}")
    
    def _print_summary(self, stats: Dict):
        """Print training summary"""
        logger.info("")
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETE")
        logger.info("=" * 60)
        logger.info(f"📁 Files found:       {stats['files_found']}")
        logger.info(f"📄 Documents loaded:  {stats['documents_loaded']}")
        logger.info(f"✂️  Chunks created:    {stats['chunks_created']}")
        logger.info(f"💾 Chunks stored:     {stats['chunks_stored']}")
        
        if stats["errors"]:
            logger.info(f"⚠️  Errors:           {len(stats['errors'])}")
            for error in stats["errors"][:5]:
                logger.info(f"     - {error}")
        
        logger.info("=" * 60)
    
    def test_search(self, query: str, collection: Optional[str] = None, top_k: int = 3):
        """
        Test search functionality after training
        
        Args:
            query: Test query string
            collection: Collection to search
            top_k: Number of results to return
        """
        collection = collection or self.config.get("collection_name", "ai_agent_knowledge")
        
        logger.info("")
        logger.info("-" * 40)
        logger.info(f"Test Search: '{query}'")
        logger.info("-" * 40)
        
        results = self.vector_store.search(
            query=query,
            top_k=top_k,
            collection_name=collection
        )
        
        if not results:
            logger.info("No results found.")
            return
        
        for i, result in enumerate(results):
            logger.info(f"\n📌 Result {i+1} (score: {result.relevance_score:.3f})")
            logger.info(f"   Source: {result.metadata.get('source', 'Unknown')}")
            logger.info(f"   Content: {result.content[:200]}...")
    
    def get_collection_info(self, collection: Optional[str] = None) -> Dict[str, Any]:
        """Get information about a collection"""
        collection = collection or self.config.get("collection_name", "ai_agent_knowledge")
        
        try:
            coll = self.vector_store.get_or_create_collection(collection)
            count = coll.count()
            return {
                "collection_name": collection,
                "document_count": count,
                "persist_directory": self.config.get("vector_db", {}).get("persist_directory")
            }
        except Exception as e:
            return {"error": str(e)}


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="Train your AI Agent with documents using RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_data.py                          # Train with default settings
  python train_data.py --source ./my_docs       # Custom document folder
  python train_data.py --collection support     # Custom collection name
  python train_data.py --reset                  # Clear existing data first
  python train_data.py --test "What is X?"      # Test search after training
  python train_data.py --info                   # Show collection info
        """
    )
    
    parser.add_argument(
        "--source", "-s",
        help="Path to documents (file or directory)",
        default=None
    )
    
    parser.add_argument(
        "--collection", "-c",
        help="Name of the vector collection",
        default=None
    )
    
    parser.add_argument(
        "--config",
        help="Path to training config YAML file",
        default=None
    )
    
    parser.add_argument(
        "--reset", "-r",
        action="store_true",
        help="Reset/clear collection before training"
    )
    
    parser.add_argument(
        "--test", "-t",
        help="Test search query after training",
        default=None
    )
    
    parser.add_argument(
        "--info", "-i",
        action="store_true",
        help="Show collection info instead of training"
    )
    
    parser.add_argument(
        "--chunk-size",
        type=int,
        help="Override chunk size",
        default=None
    )
    
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        help="Override chunk overlap",
        default=None
    )
    
    parser.add_argument(
        "--resume-mode",
        action="store_true",
        help="Enable resume document preprocessing (extracts name, company, creates Q&A pairs)"
    )
    
    args = parser.parse_args()
    
    # Load config
    config = load_training_config(args.config)
    
    # Apply CLI overrides
    if args.chunk_size:
        config["chunking"]["chunk_size"] = args.chunk_size
    if args.chunk_overlap:
        config["chunking"]["chunk_overlap"] = args.chunk_overlap
    
    # Create trainer
    trainer = RAGTrainer(config, resume_mode=args.resume_mode)
    
    # Handle info mode
    if args.info:
        info = trainer.get_collection_info(args.collection)
        print("\nCollection Info:")
        for key, value in info.items():
            print(f"  {key}: {value}")
        return
    
    # Run training
    stats = trainer.train(
        source_path=args.source,
        collection_name=args.collection,
        reset_collection=args.reset
    )
    
    # Test search if requested
    if args.test:
        trainer.test_search(args.test, args.collection)
    
    # Exit with error if no documents processed
    if stats["documents_loaded"] == 0:
        print("\n⚠️  No documents were processed!")
        print(f"   Make sure to add files to: {config.get('source_directory', './data/documents')}")
        print(f"   Supported formats: {', '.join(config.get('file_types', []))}")
        sys.exit(1)


if __name__ == "__main__":
    main()
