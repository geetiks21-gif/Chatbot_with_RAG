"""
============================================================
AI Agent MVP - Document Loaders
============================================================
Load documents from various file formats for RAG training
Supports: TXT, PDF, Markdown, CSV, JSON, and more
============================================================
"""

import os
import csv
import json
import logging
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict, Any, Optional, Generator, Union
from dataclasses import dataclass

logger = logging.getLogger(__name__)


def sanitize_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sanitize metadata for ChromaDB compatibility.
    ChromaDB only accepts: str, int, float, bool values.
    """
    sanitized = {}
    for key, value in metadata.items():
        # Skip None values
        if value is None:
            continue
        # Skip empty strings
        if isinstance(value, str) and not value.strip():
            continue
        # Convert lists/dicts to JSON strings
        if isinstance(value, (list, dict)):
            sanitized[key] = json.dumps(value)
        # Keep valid types
        elif isinstance(value, (str, int, float, bool)):
            # Truncate very long strings
            if isinstance(value, str) and len(value) > 500:
                sanitized[key] = value[:500] + "..."
            else:
                sanitized[key] = value
        # Convert other types to strings
        else:
            sanitized[key] = str(value)
    return sanitized


@dataclass
class Document:
    """Represents a loaded document"""
    content: str
    metadata: Dict[str, Any]
    source: str
    doc_type: str
    
    def __post_init__(self):
        """Ensure metadata has required fields and sanitize"""
        if "source" not in self.metadata:
            self.metadata["source"] = self.source
        if "doc_type" not in self.metadata:
            self.metadata["doc_type"] = self.doc_type
        # Sanitize metadata for ChromaDB
        self.metadata = sanitize_metadata(self.metadata)


class BaseLoader(ABC):
    """Base class for document loaders"""
    
    supported_extensions: List[str] = []
    
    @abstractmethod
    def load(self, file_path: str) -> List[Document]:
        """Load documents from a file"""
        pass
    
    @classmethod
    def can_handle(cls, file_path: str) -> bool:
        """Check if this loader can handle the file"""
        ext = Path(file_path).suffix.lower()
        return ext in cls.supported_extensions


class TextLoader(BaseLoader):
    """Load plain text files"""
    
    supported_extensions = ['.txt']
    
    def load(self, file_path: str) -> List[Document]:
        """Load a text file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            return [Document(
                content=content,
                metadata={
                    "file_name": Path(file_path).name,
                    "file_size": len(content),
                    "encoding": "utf-8"
                },
                source=str(file_path),
                doc_type="text"
            )]
        except Exception as e:
            logger.error(f"Error loading text file {file_path}: {e}")
            return []


class MarkdownLoader(BaseLoader):
    """Load Markdown files"""
    
    supported_extensions = ['.md', '.markdown']
    
    def load(self, file_path: str) -> List[Document]:
        """Load a Markdown file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Extract title from first heading if present
            title = Path(file_path).stem
            lines = content.split('\n')
            for line in lines:
                if line.startswith('# '):
                    title = line[2:].strip()
                    break
            
            return [Document(
                content=content,
                metadata={
                    "file_name": Path(file_path).name,
                    "title": title,
                    "file_size": len(content)
                },
                source=str(file_path),
                doc_type="markdown"
            )]
        except Exception as e:
            logger.error(f"Error loading Markdown file {file_path}: {e}")
            return []


class WordLoader(BaseLoader):
    """Load Word documents (.docx) - requires python-docx"""
    
    supported_extensions = ['.docx', '.doc']
    
    def load(self, file_path: str) -> List[Document]:
        """Load a Word document"""
        try:
            from docx import Document as DocxDocument
        except ImportError:
            logger.warning("python-docx not installed. Install with: pip install python-docx")
            return []
        
        try:
            doc = DocxDocument(file_path)
            
            # Extract all paragraphs
            paragraphs = []
            for para in doc.paragraphs:
                if para.text.strip():
                    paragraphs.append(para.text)
            
            # Also extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join([cell.text.strip() for cell in row.cells if cell.text.strip()])
                    if row_text:
                        paragraphs.append(row_text)
            
            content = "\n\n".join(paragraphs)
            
            if content.strip():
                logger.info(f"Loaded Word document: {file_path}")
                return [Document(
                    content=content,
                    metadata={
                        "file_name": Path(file_path).name,
                        "paragraph_count": len(paragraphs),
                        "file_size": os.path.getsize(file_path)
                    },
                    source=str(file_path),
                    doc_type="word"
                )]
            return []
            
        except Exception as e:
            logger.error(f"Error loading Word file {file_path}: {e}")
            return []


class PDFLoader(BaseLoader):
    """
    Load PDF files - tries pdfplumber first (better layout), falls back to pypdf.

    All pages are merged into ONE document so cross-page context is preserved.
    Text is cleaned to fix hypenation, normalise whitespace, and strip headers/footers.
    """

    supported_extensions = ['.pdf']

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def load(self, file_path: str) -> List[Document]:
        """Load a PDF file and return a single combined Document."""
        # Try pdfplumber first - much better layout-aware extraction
        docs = self._load_with_pdfplumber(file_path)
        if docs:
            return docs

        # Fallback to pypdf
        docs = self._load_with_pypdf(file_path)
        if docs:
            return docs

        logger.error(f"All PDF loaders failed for: {file_path}")
        return []

    # ------------------------------------------------------------------ #
    #  Loader implementations                                              #
    # ------------------------------------------------------------------ #

    def _load_with_pdfplumber(self, file_path: str) -> List[Document]:
        """Primary: use pdfplumber for layout-aware text extraction."""
        try:
            import pdfplumber
        except ImportError:
            logger.debug("pdfplumber not available, falling back to pypdf. "
                         "Install with: pip install pdfplumber")
            return []

        try:
            page_texts = []
            metadata_info = {}

            with pdfplumber.open(file_path) as pdf:
                total_pages = len(pdf.pages)
                metadata_info = {
                    "total_pages": total_pages,
                    "file_name": Path(file_path).name,
                    "file_size": os.path.getsize(file_path),
                    "loader": "pdfplumber",
                }

                for page in pdf.pages:
                    text = page.extract_text(x_tolerance=3, y_tolerance=3)
                    if text:
                        page_texts.append(text)

            if not page_texts:
                logger.warning(f"pdfplumber extracted no text from {file_path}")
                return []

            combined = self._clean_pdf_text("\n\n".join(page_texts))
            if not combined.strip():
                return []

            logger.info(f"[pdfplumber] Loaded {total_pages} pages → 1 document: {file_path}")
            return [Document(
                content=combined,
                metadata=metadata_info,
                source=str(file_path),
                doc_type="pdf",
            )]

        except Exception as e:
            logger.warning(f"pdfplumber failed for {file_path}: {e}")
            return []

    def _load_with_pypdf(self, file_path: str) -> List[Document]:
        """Fallback: use pypdf."""
        try:
            from pypdf import PdfReader
        except ImportError:
            logger.warning("pypdf not installed. Install with: pip install pypdf")
            return []

        try:
            reader = PdfReader(file_path)
            page_texts = []

            for page in reader.pages:
                text = page.extract_text() or ""
                if text.strip():
                    page_texts.append(text)

            if not page_texts:
                logger.warning(f"pypdf extracted no text from {file_path}")
                return []

            combined = self._clean_pdf_text("\n\n".join(page_texts))
            if not combined.strip():
                return []

            logger.info(f"[pypdf] Loaded {len(reader.pages)} pages → 1 document: {file_path}")
            return [Document(
                content=combined,
                metadata={
                    "file_name": Path(file_path).name,
                    "total_pages": len(reader.pages),
                    "file_size": os.path.getsize(file_path),
                    "loader": "pypdf",
                },
                source=str(file_path),
                doc_type="pdf",
            )]

        except Exception as e:
            logger.error(f"pypdf failed for {file_path}: {e}")
            return []

    # ------------------------------------------------------------------ #
    #  Text cleaning                                                       #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _clean_pdf_text(text: str) -> str:
        """
        Clean raw PDF-extracted text:
        - Fix soft-hyphen line breaks  (word-\\n  →  word)
        - Remove hard-hyphen line breaks where the word continues (heuris.)
        - Collapse multiple blank lines to a single blank line
        - Normalise horizontal whitespace (tabs, multiple spaces)
        - Strip leading/trailing whitespace per line
        """
        if not text:
            return text

        # 1. Fix soft-hyphen continuations: "perfor-\nmance" → "performance"
        text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)

        # 2. Join lines that are mid-sentence (no punctuation at end of line)
        #    but keep paragraph breaks (double newlines) intact
        text = re.sub(r'(?<![.\?!:;])\n(?=[a-z])', ' ', text)

        # 3. Normalise multiple spaces / tabs on the same line
        text = re.sub(r'[ \t]{2,}', ' ', text)

        # 4. Collapse 3+ consecutive newlines to 2
        text = re.sub(r'\n{3,}', '\n\n', text)

        # 5. Strip each line
        lines = [l.rstrip() for l in text.splitlines()]
        text = '\n'.join(lines)

        return text.strip()


class CSVLoader(BaseLoader):
    """Load CSV files - each row becomes a document"""
    
    supported_extensions = ['.csv']
    
    def __init__(self, content_columns: Optional[List[str]] = None, delimiter: str = ','):
        """
        Args:
            content_columns: Columns to use as content (all if None)
            delimiter: CSV delimiter
        """
        self.content_columns = content_columns
        self.delimiter = delimiter
    
    def load(self, file_path: str) -> List[Document]:
        """Load a CSV file"""
        try:
            documents = []
            
            with open(file_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f, delimiter=self.delimiter)
                
                for row_num, row in enumerate(reader):
                    # Build content from specified columns or all columns
                    if self.content_columns:
                        content_parts = [
                            f"{col}: {row.get(col, '')}"
                            for col in self.content_columns
                            if row.get(col)
                        ]
                    else:
                        content_parts = [
                            f"{k}: {v}" for k, v in row.items() if v
                        ]
                    
                    content = "\n".join(content_parts)
                    
                    if content.strip():
                        # Keep metadata simple - just file info and row number
                        # Content already contains all row data
                        documents.append(Document(
                            content=content,
                            metadata={
                                "file_name": Path(file_path).name,
                                "row_number": row_num + 1
                            },
                            source=str(file_path),
                            doc_type="csv"
                        ))
            
            logger.info(f"Loaded {len(documents)} rows from CSV: {file_path}")
            return documents
            
        except Exception as e:
            logger.error(f"Error loading CSV file {file_path}: {e}")
            return []


class JSONLoader(BaseLoader):
    """Load JSON files"""
    
    supported_extensions = ['.json']
    
    def __init__(self, content_key: Optional[str] = None, jq_filter: Optional[str] = None):
        """
        Args:
            content_key: Key containing the content (for nested JSON)
            jq_filter: JQ-style filter for complex JSON (future feature)
        """
        self.content_key = content_key
        self.jq_filter = jq_filter
    
    def load(self, file_path: str) -> List[Document]:
        """Load a JSON file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            documents = []
            
            # Handle list of objects
            if isinstance(data, list):
                for i, item in enumerate(data):
                    doc = self._process_item(item, file_path, i)
                    if doc:
                        documents.append(doc)
            
            # Handle single object
            elif isinstance(data, dict):
                doc = self._process_item(data, file_path, 0)
                if doc:
                    documents.append(doc)
            
            logger.info(f"Loaded {len(documents)} documents from JSON: {file_path}")
            return documents
            
        except Exception as e:
            logger.error(f"Error loading JSON file {file_path}: {e}")
            return []
    
    def _process_item(self, item: Any, file_path: str, index: int) -> Optional[Document]:
        """Process a single JSON item into a document"""
        if isinstance(item, str):
            content = item
            metadata = {"item_index": index}
        elif isinstance(item, dict):
            if self.content_key and self.content_key in item:
                content = str(item[self.content_key])
                metadata = {k: v for k, v in item.items() if k != self.content_key}
            else:
                # Convert entire dict to readable format
                content = "\n".join([f"{k}: {v}" for k, v in item.items()])
                metadata = {"item_index": index}
        else:
            content = str(item)
            metadata = {"item_index": index}
        
        if content.strip():
            metadata["file_name"] = Path(file_path).name
            return Document(
                content=content,
                metadata=metadata,
                source=str(file_path),
                doc_type="json"
            )
        return None


class DirectoryLoader:
    """
    Load all documents from a directory
    
    Automatically selects the appropriate loader based on file extension.
    
    Usage:
        loader = DirectoryLoader("./data/documents")
        documents = loader.load_all()
    """
    
    def __init__(
        self,
        directory: str,
        recursive: bool = True,
        exclude_patterns: Optional[List[str]] = None,
        loaders: Optional[Dict[str, BaseLoader]] = None
    ):
        """
        Args:
            directory: Path to directory containing documents
            recursive: Whether to search subdirectories
            exclude_patterns: File patterns to exclude (e.g., ["*.tmp", "*.bak"])
            loaders: Custom loaders for specific extensions
        """
        self.directory = Path(directory)
        self.recursive = recursive
        self.exclude_patterns = exclude_patterns or []
        
        # Default loaders
        self.loaders: Dict[str, BaseLoader] = {
            '.txt': TextLoader(),
            '.md': MarkdownLoader(),
            '.markdown': MarkdownLoader(),
            '.pdf': PDFLoader(),
            '.csv': CSVLoader(),
            '.json': JSONLoader(),
            '.docx': WordLoader(),
            '.doc': WordLoader(),
        }
        
        # Add/override with custom loaders
        if loaders:
            self.loaders.update(loaders)
    
    def load_all(self) -> List[Document]:
        """
        Load all documents from the directory
        
        Returns:
            List of all loaded documents
        """
        all_documents = []
        
        if not self.directory.exists():
            logger.warning(f"Directory not found: {self.directory}")
            return all_documents
        
        # Get all files
        if self.recursive:
            files = list(self.directory.rglob("*"))
        else:
            files = list(self.directory.glob("*"))
        
        # Filter to files only
        files = [f for f in files if f.is_file()]
        
        # Exclude patterns
        for pattern in self.exclude_patterns:
            files = [f for f in files if not f.match(pattern)]
        
        logger.info(f"Found {len(files)} files in {self.directory}")
        
        # Load each file
        for file_path in files:
            ext = file_path.suffix.lower()
            
            if ext in self.loaders:
                try:
                    docs = self.loaders[ext].load(str(file_path))
                    all_documents.extend(docs)
                except Exception as e:
                    logger.error(f"Error loading {file_path}: {e}")
            else:
                logger.debug(f"No loader for extension: {ext}")
        
        logger.info(f"Total documents loaded: {len(all_documents)}")
        return all_documents
    
    def get_supported_extensions(self) -> List[str]:
        """Get list of supported file extensions"""
        return list(self.loaders.keys())


# Convenience function for loading single files
def load_document(file_path: str) -> List[Document]:
    """
    Load a single document file
    
    Args:
        file_path: Path to the document file
        
    Returns:
        List of documents (may be multiple for PDFs, CSVs, etc.)
    """
    ext = Path(file_path).suffix.lower()
    
    loaders = {
        '.txt': TextLoader(),
        '.md': MarkdownLoader(),
        '.markdown': MarkdownLoader(),
        '.pdf': PDFLoader(),
        '.csv': CSVLoader(),
        '.json': JSONLoader(),
        '.docx': WordLoader(),
        '.doc': WordLoader(),
    }
    
    if ext in loaders:
        return loaders[ext].load(file_path)
    else:
        logger.warning(f"Unsupported file extension: {ext}")
        return []


# ============================================================
# FILE CONVERTER UTILITY
# ============================================================
# Use this to convert complex files to simpler formats

def convert_file_to_text(input_path: str, output_path: Optional[str] = None) -> str:
    """
    Convert any supported file to plain text format.
    
    Useful for converting complex files (Word, PDF, CSV) to simple
    text files that are easier to process.
    
    Args:
        input_path: Path to the input file
        output_path: Path for output text file (optional, creates .txt if not specified)
        
    Returns:
        Path to the created text file
        
    Usage:
        # Convert Word to text
        convert_file_to_text("resume.docx", "resume.txt")
        
        # Convert PDF to text (auto-generates output path)
        output = convert_file_to_text("manual.pdf")
    """
    # Load the document
    documents = load_document(input_path)
    
    if not documents:
        raise ValueError(f"Could not load file: {input_path}")
    
    # Combine all content
    combined_content = "\n\n---\n\n".join([doc.content for doc in documents])
    
    # Generate output path if not provided
    if output_path is None:
        input_file = Path(input_path)
        output_path = str(input_file.with_suffix('.txt'))
    
    # Write to text file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(combined_content)
    
    logger.info(f"Converted {input_path} to {output_path}")
    return output_path


def convert_csv_to_text(csv_path: str, output_path: Optional[str] = None, 
                        include_headers: bool = True) -> str:
    """
    Convert a CSV file to a readable text format.
    
    This is useful for complex CSVs that have many columns or
    special characters that might cause issues.
    
    Args:
        csv_path: Path to the CSV file
        output_path: Path for output text file (optional)
        include_headers: Whether to include column headers in output
        
    Returns:
        Path to the created text file
        
    Usage:
        convert_csv_to_text("data.csv", "data_readable.txt")
    """
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            rows = list(reader)
        
        if not rows:
            raise ValueError("CSV file is empty")
        
        # Generate output path if not provided
        if output_path is None:
            input_file = Path(csv_path)
            output_path = str(input_file.with_name(input_file.stem + "_readable.txt"))
        
        with open(output_path, 'w', encoding='utf-8') as f:
            if include_headers and len(rows) > 0:
                headers = rows[0]
                f.write(f"Headers: {', '.join(headers)}\n\n")
                data_rows = rows[1:]
            else:
                headers = [f"Column_{i}" for i in range(len(rows[0]))]
                data_rows = rows
            
            for i, row in enumerate(data_rows):
                f.write(f"--- Row {i + 1} ---\n")
                for j, value in enumerate(row):
                    if value.strip():  # Only include non-empty values
                        header = headers[j] if j < len(headers) else f"Column_{j}"
                        f.write(f"{header}: {value}\n")
                f.write("\n")
        
        logger.info(f"Converted CSV {csv_path} to {output_path}")
        return output_path
        
    except Exception as e:
        logger.error(f"Error converting CSV: {e}")
        raise
