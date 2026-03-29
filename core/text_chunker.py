"""
============================================================
AI Agent MVP - Text Chunker
============================================================
Split documents into optimal chunks for RAG retrieval
Supports multiple chunking strategies
============================================================
"""

import re
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """Represents a chunk of text with metadata"""
    content: str
    metadata: Dict[str, Any]
    chunk_index: int
    total_chunks: int
    start_char: int
    end_char: int


class BaseChunker(ABC):
    """Base class for text chunkers"""
    
    @abstractmethod
    def chunk(self, text: str, metadata: Optional[Dict] = None) -> List[TextChunk]:
        """Split text into chunks"""
        pass


class FixedSizeChunker(BaseChunker):
    """
    Split text into fixed-size chunks with overlap
    
    This is the most common chunking strategy for RAG.
    
    Args:
        chunk_size: Maximum size of each chunk in characters
        chunk_overlap: Number of overlapping characters between chunks
        separator: Preferred separator for splitting (e.g., "\n\n")
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separator: str = "\n\n",
        strip_whitespace: bool = True
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator
        self.strip_whitespace = strip_whitespace
    
    def chunk(self, text: str, metadata: Optional[Dict] = None) -> List[TextChunk]:
        """
        Split text into fixed-size chunks with overlap
        
        Args:
            text: Text to chunk
            metadata: Metadata to attach to each chunk
            
        Returns:
            List of TextChunk objects
        """
        if not text:
            return []
        
        metadata = metadata or {}
        chunks = []
        
        # First, split by separator
        if self.separator and self.separator in text:
            segments = text.split(self.separator)
        else:
            segments = [text]
        
        current_chunk = ""
        current_start = 0
        
        for segment in segments:
            segment = segment.strip() if self.strip_whitespace else segment
            
            if not segment:
                continue
            
            # If adding this segment exceeds chunk_size, save current and start new
            if len(current_chunk) + len(segment) + len(self.separator) > self.chunk_size:
                if current_chunk:
                    chunks.append(self._create_chunk(
                        content=current_chunk,
                        metadata=metadata,
                        chunk_index=len(chunks),
                        start_char=current_start
                    ))
                
                # Start new chunk with overlap from previous
                if self.chunk_overlap > 0 and current_chunk:
                    overlap_text = current_chunk[-self.chunk_overlap:]
                    current_chunk = overlap_text + self.separator + segment
                    current_start = max(0, current_start + len(current_chunk) - self.chunk_overlap - len(segment) - len(self.separator))
                else:
                    current_chunk = segment
                    current_start += len(current_chunk) if chunks else 0
            else:
                if current_chunk:
                    current_chunk += self.separator + segment
                else:
                    current_chunk = segment
        
        # Add final chunk
        if current_chunk:
            chunks.append(self._create_chunk(
                content=current_chunk,
                metadata=metadata,
                chunk_index=len(chunks),
                start_char=current_start
            ))
        
        # Update total_chunks in all chunks
        for chunk in chunks:
            chunk.total_chunks = len(chunks)
        
        return chunks
    
    def _create_chunk(
        self,
        content: str,
        metadata: Dict,
        chunk_index: int,
        start_char: int
    ) -> TextChunk:
        """Create a TextChunk object"""
        if self.strip_whitespace:
            content = content.strip()
        
        return TextChunk(
            content=content,
            metadata={
                **metadata,
                "chunk_size": len(content),
                "chunker": "fixed_size"
            },
            chunk_index=chunk_index,
            total_chunks=0,  # Will be updated later
            start_char=start_char,
            end_char=start_char + len(content)
        )


class SentenceChunker(BaseChunker):
    """
    Split text by sentences, grouping into chunks
    
    Better for preserving semantic meaning.
    """
    
    def __init__(
        self,
        max_sentences_per_chunk: int = 10,
        min_chunk_size: int = 100,
        max_chunk_size: int = 2000
    ):
        self.max_sentences = max_sentences_per_chunk
        self.min_size = min_chunk_size
        self.max_size = max_chunk_size
    
    def chunk(self, text: str, metadata: Optional[Dict] = None) -> List[TextChunk]:
        """Split text by sentences into chunks"""
        if not text:
            return []
        
        metadata = metadata or {}
        
        # Split into sentences
        sentences = self._split_sentences(text)
        
        chunks = []
        current_sentences = []
        current_size = 0
        current_start = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Check if adding sentence exceeds limits
            new_size = current_size + len(sentence) + 1
            
            if (len(current_sentences) >= self.max_sentences or 
                new_size > self.max_size):
                
                if current_sentences:
                    chunk_content = " ".join(current_sentences)
                    chunks.append(TextChunk(
                        content=chunk_content,
                        metadata={
                            **metadata,
                            "sentence_count": len(current_sentences),
                            "chunker": "sentence"
                        },
                        chunk_index=len(chunks),
                        total_chunks=0,
                        start_char=current_start,
                        end_char=current_start + len(chunk_content)
                    ))
                    current_start += len(chunk_content) + 1
                
                current_sentences = [sentence]
                current_size = len(sentence)
            else:
                current_sentences.append(sentence)
                current_size = new_size
        
        # Add final chunk
        if current_sentences:
            chunk_content = " ".join(current_sentences)
            chunks.append(TextChunk(
                content=chunk_content,
                metadata={
                    **metadata,
                    "sentence_count": len(current_sentences),
                    "chunker": "sentence"
                },
                chunk_index=len(chunks),
                total_chunks=0,
                start_char=current_start,
                end_char=current_start + len(chunk_content)
            ))
        
        # Update total_chunks
        for chunk in chunks:
            chunk.total_chunks = len(chunks)
        
        return chunks
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Simple sentence splitting (works for most cases)
        # For better results, consider using nltk or spacy
        sentence_endings = r'(?<=[.!?])\s+'
        sentences = re.split(sentence_endings, text)
        return sentences


class RecursiveChunker(BaseChunker):
    """
    Recursively split text using multiple separators
    
    Tries to split at natural boundaries (paragraphs, sentences, etc.)
    before falling back to character-level splitting.
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Optional[List[str]] = None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]
    
    def chunk(self, text: str, metadata: Optional[Dict] = None) -> List[TextChunk]:
        """Recursively chunk text"""
        if not text:
            return []
        
        metadata = metadata or {}
        final_chunks = []
        
        self._recursive_split(text, self.separators, final_chunks, metadata, 0)
        
        # Update indices and totals
        for i, chunk in enumerate(final_chunks):
            chunk.chunk_index = i
            chunk.total_chunks = len(final_chunks)
        
        return final_chunks
    
    def _recursive_split(
        self,
        text: str,
        separators: List[str],
        results: List[TextChunk],
        metadata: Dict,
        char_offset: int
    ):
        """Recursively split text using separators"""
        if len(text) <= self.chunk_size:
            results.append(TextChunk(
                content=text.strip(),
                metadata={**metadata, "chunker": "recursive"},
                chunk_index=0,
                total_chunks=0,
                start_char=char_offset,
                end_char=char_offset + len(text)
            ))
            return
        
        if not separators:
            # Force split at chunk_size
            for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
                end = min(i + self.chunk_size, len(text))
                results.append(TextChunk(
                    content=text[i:end].strip(),
                    metadata={**metadata, "chunker": "recursive"},
                    chunk_index=0,
                    total_chunks=0,
                    start_char=char_offset + i,
                    end_char=char_offset + end
                ))
            return
        
        separator = separators[0]
        
        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)
        
        current_chunk = ""
        current_offset = char_offset
        
        for i, split in enumerate(splits):
            test_chunk = current_chunk + (separator if current_chunk else "") + split
            
            if len(test_chunk) > self.chunk_size:
                if current_chunk:
                    if len(current_chunk) <= self.chunk_size:
                        results.append(TextChunk(
                            content=current_chunk.strip(),
                            metadata={**metadata, "chunker": "recursive"},
                            chunk_index=0,
                            total_chunks=0,
                            start_char=current_offset,
                            end_char=current_offset + len(current_chunk)
                        ))
                    else:
                        self._recursive_split(
                            current_chunk, separators[1:], results, metadata, current_offset
                        )
                    current_offset += len(current_chunk) + len(separator)
                
                current_chunk = split
            else:
                current_chunk = test_chunk
        
        if current_chunk:
            if len(current_chunk) <= self.chunk_size:
                results.append(TextChunk(
                    content=current_chunk.strip(),
                    metadata={**metadata, "chunker": "recursive"},
                    chunk_index=0,
                    total_chunks=0,
                    start_char=current_offset,
                    end_char=current_offset + len(current_chunk)
                ))
            else:
                self._recursive_split(
                    current_chunk, separators[1:], results, metadata, current_offset
                )


class MarkdownChunker(BaseChunker):
    """
    Chunk Markdown documents by headers
    
    Preserves document structure by chunking at header boundaries.
    """
    
    def __init__(
        self,
        max_chunk_size: int = 2000,
        include_header_in_chunks: bool = True
    ):
        self.max_size = max_chunk_size
        self.include_header = include_header_in_chunks
    
    def chunk(self, text: str, metadata: Optional[Dict] = None) -> List[TextChunk]:
        """Chunk Markdown by headers"""
        if not text:
            return []
        
        metadata = metadata or {}
        
        # Split by headers (# ## ### etc.)
        header_pattern = r'^(#{1,6})\s+(.+)$'
        lines = text.split('\n')
        
        chunks = []
        current_content = []
        current_header = None
        current_start = 0
        char_pos = 0
        
        for line in lines:
            header_match = re.match(header_pattern, line)
            
            if header_match:
                # Save previous section
                if current_content or current_header:
                    content = '\n'.join(current_content).strip()
                    if self.include_header and current_header:
                        content = current_header + '\n\n' + content
                    
                    if content:
                        chunks.append(TextChunk(
                            content=content,
                            metadata={
                                **metadata,
                                "header": current_header,
                                "chunker": "markdown"
                            },
                            chunk_index=len(chunks),
                            total_chunks=0,
                            start_char=current_start,
                            end_char=current_start + len(content)
                        ))
                    current_start = char_pos
                
                current_header = line
                current_content = []
            else:
                current_content.append(line)
            
            char_pos += len(line) + 1  # +1 for newline
        
        # Add final section
        if current_content or current_header:
            content = '\n'.join(current_content).strip()
            if self.include_header and current_header:
                content = current_header + '\n\n' + content
            
            if content:
                chunks.append(TextChunk(
                    content=content,
                    metadata={
                        **metadata,
                        "header": current_header,
                        "chunker": "markdown"
                    },
                    chunk_index=len(chunks),
                    total_chunks=0,
                    start_char=current_start,
                    end_char=current_start + len(content)
                ))
        
        # Update total_chunks
        for chunk in chunks:
            chunk.total_chunks = len(chunks)
        
        # If any chunk exceeds max_size, recursively chunk it
        final_chunks = []
        fallback_chunker = FixedSizeChunker(chunk_size=self.max_size)
        
        for chunk in chunks:
            if len(chunk.content) > self.max_size:
                sub_chunks = fallback_chunker.chunk(chunk.content, chunk.metadata)
                final_chunks.extend(sub_chunks)
            else:
                final_chunks.append(chunk)
        
        # Re-index
        for i, chunk in enumerate(final_chunks):
            chunk.chunk_index = i
            chunk.total_chunks = len(final_chunks)
        
        return final_chunks


def create_chunker(
    strategy: str = "fixed",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    **kwargs
) -> BaseChunker:
    """
    Factory function to create a chunker
    
    Args:
        strategy: Chunking strategy ("fixed", "sentence", "recursive", "markdown")
        chunk_size: Target chunk size
        chunk_overlap: Overlap between chunks
        **kwargs: Additional strategy-specific parameters
        
    Returns:
        Configured chunker instance
    """
    chunkers = {
        "fixed": lambda: FixedSizeChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separator=kwargs.get("separator", "\n\n")
        ),
        "sentence": lambda: SentenceChunker(
            max_sentences_per_chunk=kwargs.get("max_sentences", 10),
            max_chunk_size=chunk_size
        ),
        "recursive": lambda: RecursiveChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=kwargs.get("separators")
        ),
        "markdown": lambda: MarkdownChunker(
            max_chunk_size=chunk_size,
            include_header_in_chunks=kwargs.get("include_headers", True)
        )
    }
    
    if strategy not in chunkers:
        logger.warning(f"Unknown chunking strategy '{strategy}', using 'fixed'")
        strategy = "fixed"
    
    return chunkers[strategy]()
