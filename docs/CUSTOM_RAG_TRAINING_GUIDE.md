# 🎓 Custom RAG Training Guide

> **How to handle complex queries like "What is {candidate}'s current company?"**

This guide teaches you how RAG works and how to customize training for specific use cases like resumes, FAQs, and structured documents.

---

## 📚 Understanding the Problem

### Why Simple Queries Fail

When you ask: **"What is Geetika's current company?"**

The RAG system:
1. Converts your query to a vector (numerical representation)
2. Searches for chunks with similar vectors
3. Returns the most similar chunks

**The Problem**: If the resume is chunked like this:

```
CHUNK 1: "Geetika Sharma | geetika.sharma@email.com"
         (Contains the NAME but not the company)

CHUNK 2: "Solution Architect at BOLD (Current)"
         (Contains the COMPANY but not the name)
```

The search might not connect them because:
- Query "Geetika's current company" is looking for BOTH together
- But they're in different chunks!

---

## 🛠️ Solution Strategies

There are **5 main strategies** to solve this:

| Strategy | Difficulty | Best For |
|----------|------------|----------|
| 1. Context Headers | Easy | Resumes, documents with clear ownership |
| 2. Smaller Chunks + More Overlap | Easy | General improvement |
| 3. Document Metadata | Medium | Structured documents |
| 4. Query Expansion | Medium | Handling varied phrasings |
| 5. Custom Preprocessors | Advanced | Domain-specific documents |

---

## 🎯 Strategy 1: Context Headers (Recommended for Resumes)

**Concept**: Add document context to EVERY chunk so each chunk "knows" what document it belongs to.

### Before:
```
Chunk: "Solution Architect at BOLD | Cloud Infrastructure..."
```

### After:
```
Chunk: "[Resume: Geetika Sharma]
        Solution Architect at BOLD | Cloud Infrastructure..."
```

Now when searching for "Geetika current company", the chunk has BOTH:
- ✅ "Geetika" in the header
- ✅ "BOLD" in the content

### Implementation

Create a custom preprocessor for resumes:

```python
# In core/document_loaders.py or as a new file

class ResumePreprocessor:
    """
    Preprocess resume documents to add context headers.
    """
    
    def process(self, content: str, metadata: dict) -> str:
        """
        Add document-level context to content before chunking.
        
        Args:
            content: The full document content
            metadata: Document metadata including file_name
            
        Returns:
            Preprocessed content with context headers
        """
        # Extract candidate name from first line or filename
        lines = content.strip().split('\n')
        candidate_name = lines[0].strip() if lines else "Unknown"
        
        # Clean up the name (remove contact info if on same line)
        if '|' in candidate_name:
            candidate_name = candidate_name.split('|')[0].strip()
        
        # Add context header to the content
        context_header = f"[Resume of: {candidate_name}]\n\n"
        
        return context_header + content
```

---

## 🎯 Strategy 2: Smaller Chunks with More Overlap

**Concept**: Use smaller chunks with larger overlap so information isn't separated.

### Current Settings:
```yaml
chunk_size: 1000
chunk_overlap: 200
```

### Better for Resumes:
```yaml
chunk_size: 500    # Smaller chunks
chunk_overlap: 250  # 50% overlap!
```

This means:
- Each chunk is 500 characters
- 250 characters are shared between adjacent chunks
- Information is less likely to be "split"

### How Overlap Works:

```
Original Text: "Geetika Sharma | Contact | Solution Architect at BOLD | Skills..."

With Low Overlap (20%):
  Chunk 1: "Geetika Sharma | Contact..."
  Chunk 2: "...Solution Architect at BOLD | Skills..."
  → Name and company in DIFFERENT chunks! ❌

With High Overlap (50%):
  Chunk 1: "Geetika Sharma | Contact | Solution Architect..."
  Chunk 2: "...Contact | Solution Architect at BOLD | Skills..."
  → Both chunks contain overlapping context! ✅
```

---

## 🎯 Strategy 3: Metadata Enrichment

**Concept**: Extract key information and store it as searchable metadata.

```python
class ResumeMetadataExtractor:
    """Extract structured data from resumes."""
    
    def extract(self, content: str) -> dict:
        """
        Extract key resume fields as metadata.
        """
        metadata = {}
        
        # Extract candidate name (first line)
        lines = content.strip().split('\n')
        if lines:
            metadata['candidate_name'] = lines[0].split('|')[0].strip()
        
        # Extract current company (look for "Current" or first job)
        import re
        current_match = re.search(
            r'(?:at|@)\s+([A-Z][A-Za-z0-9\s]+?)(?:\s*\(Current\)|\s*[-–]|\n)',
            content
        )
        if current_match:
            metadata['current_company'] = current_match.group(1).strip()
        
        # Extract skills
        skills_section = re.search(
            r'(?:Skills|Core Competencies)[:\s]*(.+?)(?:\n\n|\Z)',
            content,
            re.IGNORECASE | re.DOTALL
        )
        if skills_section:
            metadata['skills'] = skills_section.group(1).strip()[:200]
        
        return metadata
```

---

## 🎯 Strategy 4: Query Expansion

**Concept**: The LLM reformulates user queries to match how data is stored.

### User Query:
```
"What is Geetika's current company?"
```

### Expanded Queries:
```
1. "Geetika current company"
2. "Geetika Sharma employer"
3. "Geetika works at"
4. "Geetika Solution Architect"
```

### Implementation:

```python
class QueryExpander:
    """Expand user queries to improve search."""
    
    def expand(self, query: str) -> list:
        """
        Generate multiple search queries from user question.
        """
        expansions = [query]
        
        # Common patterns
        patterns = {
            r"current company of (\w+)": [
                "{0} works at",
                "{0} employer",
                "{0} current role"
            ],
            r"skills of (\w+)": [
                "{0} expertise",
                "{0} technologies",
                "{0} competencies"
            ]
        }
        
        for pattern, templates in patterns.items():
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                name = match.group(1)
                for template in templates:
                    expansions.append(template.format(name))
        
        return expansions
```

---

## 🎯 Strategy 5: Domain-Specific Preprocessors

**Concept**: Create specialized loaders for different document types.

### Example: Resume Loader

```python
class ResumeLoader(BaseLoader):
    """
    Specialized loader for resume documents.
    
    Features:
    - Extracts structured data (name, company, skills)
    - Adds context headers to each chunk
    - Creates Q&A pairs for common questions
    """
    
    supported_extensions = ['.docx', '.pdf']
    
    def load(self, file_path: str) -> List[Document]:
        # Load the raw document
        raw_docs = super().load(file_path)
        
        if not raw_docs:
            return []
        
        full_content = "\n".join([d.content for d in raw_docs])
        
        # Extract structured info
        candidate_name = self._extract_name(full_content)
        current_company = self._extract_current_company(full_content)
        
        # Create the main document with context
        main_doc = Document(
            content=f"[Resume: {candidate_name}]\n\n{full_content}",
            metadata={
                "type": "resume",
                "candidate_name": candidate_name,
                "current_company": current_company,
                "file_name": Path(file_path).name
            },
            source=str(file_path),
            doc_type="resume"
        )
        
        # Also create synthetic Q&A documents
        qa_docs = self._create_qa_documents(
            candidate_name, 
            current_company,
            full_content,
            file_path
        )
        
        return [main_doc] + qa_docs
    
    def _create_qa_documents(self, name, company, content, path) -> List[Document]:
        """Create searchable Q&A pairs."""
        qa_pairs = []
        
        if name and company:
            qa_pairs.append(Document(
                content=f"Question: What is {name}'s current company?\n"
                        f"Answer: {name} currently works at {company}.",
                metadata={"type": "resume_qa", "candidate_name": name},
                source=str(path),
                doc_type="resume_qa"
            ))
            
            qa_pairs.append(Document(
                content=f"Question: Where does {name} work?\n"
                        f"Answer: {name} is employed at {company}.",
                metadata={"type": "resume_qa", "candidate_name": name},
                source=str(path),
                doc_type="resume_qa"
            ))
        
        return qa_pairs
```

---

## 📝 Practical Implementation

Let me show you how to implement Strategy 1 (Context Headers) + Strategy 5 (Q&A pairs):

### Step 1: Create Resume Preprocessor

Create file: `core/resume_processor.py`

```python
"""
Resume Processor - Specialized handling for resume documents
"""
import re
from typing import List, Dict, Optional
from pathlib import Path
from .document_loaders import Document

class ResumeProcessor:
    """
    Process resume documents for better RAG retrieval.
    
    Features:
    1. Extracts candidate name
    2. Extracts current company
    3. Adds context headers
    4. Creates synthetic Q&A pairs
    """
    
    def __init__(self):
        self.common_titles = [
            'Solution Architect', 'Software Engineer', 'Senior Engineer',
            'Developer', 'Manager', 'Director', 'Lead', 'Analyst'
        ]
    
    def process_resume(self, content: str, source: str) -> List[Document]:
        """
        Process a resume and create enriched documents.
        
        Args:
            content: Raw resume content
            source: File path of the resume
            
        Returns:
            List of Document objects with enriched content
        """
        # Extract key information
        name = self._extract_name(content)
        current_company = self._extract_current_company(content)
        current_role = self._extract_current_role(content)
        email = self._extract_email(content)
        phone = self._extract_phone(content)
        skills = self._extract_skills(content)
        
        documents = []
        
        # 1. Main document with context header
        context_header = f"""[RESUME - {name}]
Candidate: {name}
Current Role: {current_role or 'Not specified'}
Current Company: {current_company or 'Not specified'}
Contact: {email or 'N/A'} | {phone or 'N/A'}
---

"""
        main_doc = Document(
            content=context_header + content,
            metadata={
                "type": "resume",
                "candidate_name": name,
                "current_company": current_company or "",
                "current_role": current_role or "",
                "skills": skills[:200] if skills else ""
            },
            source=source,
            doc_type="resume"
        )
        documents.append(main_doc)
        
        # 2. Create Q&A pairs for common questions
        qa_pairs = self._create_qa_pairs(
            name, current_company, current_role, 
            email, phone, skills, source
        )
        documents.extend(qa_pairs)
        
        return documents
    
    def _extract_name(self, content: str) -> str:
        """Extract candidate name from resume."""
        lines = content.strip().split('\n')
        if lines:
            first_line = lines[0].strip()
            # Remove contact info if on same line
            if '|' in first_line:
                first_line = first_line.split('|')[0].strip()
            # Remove email/phone patterns
            first_line = re.sub(r'\S+@\S+', '', first_line)
            first_line = re.sub(r'[\+\d\-\(\)\s]{10,}', '', first_line)
            return first_line.strip()
        return "Unknown Candidate"
    
    def _extract_current_company(self, content: str) -> Optional[str]:
        """Extract current company from resume."""
        # Look for patterns like "at COMPANY (Current)" or "COMPANY | Current"
        patterns = [
            r'(?:at|@)\s+([A-Z][A-Za-z0-9\.\s]+?)[\s]*\(?Current\)?',
            r'([A-Z][A-Za-z0-9\.\s]+?)\s*\|\s*Current',
            r'([A-Z][A-Za-z0-9\.\s]+?)\s*[-–]\s*Present',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                company = match.group(1).strip()
                # Clean up common suffixes
                company = re.sub(r'\s*(Inc|LLC|Ltd|Corp)\.?$', '', company)
                return company
        
        return None
    
    def _extract_current_role(self, content: str) -> Optional[str]:
        """Extract current job title."""
        for title in self.common_titles:
            if title.lower() in content.lower():
                # Find the full line containing this title
                pattern = rf'([A-Za-z\s]+{title}[A-Za-z\s]*)'
                match = re.search(pattern, content, re.IGNORECASE)
                if match:
                    return match.group(1).strip()
        return None
    
    def _extract_email(self, content: str) -> Optional[str]:
        """Extract email address."""
        match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', content)
        return match.group(0) if match else None
    
    def _extract_phone(self, content: str) -> Optional[str]:
        """Extract phone number."""
        match = re.search(r'[\+]?[\d\-\(\)\s]{10,}', content)
        return match.group(0).strip() if match else None
    
    def _extract_skills(self, content: str) -> str:
        """Extract skills section."""
        match = re.search(
            r'(?:Skills|Core Competencies|Technical Skills)[:\s]*(.+?)(?:\n\n|\Z)',
            content, re.IGNORECASE | re.DOTALL
        )
        return match.group(1).strip() if match else ""
    
    def _create_qa_pairs(
        self, name: str, company: str, role: str,
        email: str, phone: str, skills: str, source: str
    ) -> List[Document]:
        """Create synthetic Q&A documents for common questions."""
        qa_docs = []
        
        if name and company:
            qa_docs.append(Document(
                content=f"""Question: What is {name}'s current company?
Answer: {name} currently works at {company}.

Question: Where does {name} work?
Answer: {name} is employed at {company}.

Question: Who works at {company}?
Answer: {name} works at {company}.""",
                metadata={"type": "resume_qa", "candidate_name": name},
                source=source,
                doc_type="resume_qa"
            ))
        
        if name and role:
            qa_docs.append(Document(
                content=f"""Question: What is {name}'s job title?
Answer: {name}'s current role is {role}.

Question: What does {name} do?
Answer: {name} works as a {role}.""",
                metadata={"type": "resume_qa", "candidate_name": name},
                source=source,
                doc_type="resume_qa"
            ))
        
        if name and email:
            qa_docs.append(Document(
                content=f"""Question: What is {name}'s email?
Answer: {name}'s email address is {email}.

Question: How to contact {name}?
Answer: You can reach {name} at {email}.""",
                metadata={"type": "resume_qa", "candidate_name": name},
                source=source,
                doc_type="resume_qa"
            ))
        
        return qa_docs
```

### Step 2: Use the Processor

```python
from core.resume_processor import ResumeProcessor

# Load resume
with open("resume.docx", "r") as f:
    content = f.read()

# Process it
processor = ResumeProcessor()
documents = processor.process_resume(content, "resume.docx")

# Now you have enriched documents ready for training!
```

---

## 🔄 Workflow Summary

```
┌─────────────────────────────────────────────────────────────────┐
│                    CUSTOM RAG TRAINING FLOW                     │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ 1. DOCUMENT DETECTION                                           │
│    - Identify document type (resume, FAQ, manual, etc.)         │
│    - Route to appropriate preprocessor                          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ 2. PREPROCESSING                                                 │
│    - Extract key metadata (name, company, skills, etc.)         │
│    - Add context headers                                        │
│    - Create synthetic Q&A pairs                                 │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ 3. CHUNKING                                                      │
│    - Use appropriate chunk size (smaller for resumes)           │
│    - High overlap to preserve context                           │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ 4. STORAGE                                                       │
│    - Store with enriched metadata                               │
│    - Q&A pairs stored separately for direct matching            │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ 5. QUERY TIME                                                    │
│    - Query expansion (optional)                                 │
│    - Search finds Q&A pairs + context-rich chunks               │
│    - LLM generates accurate answer                              │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start Implementation

Want to try this now? Run:

```bash
python train_data.py --source ./data/documents --resume-mode
```

This will:
1. Detect resume files
2. Apply resume preprocessing
3. Create Q&A pairs automatically
4. Store with enriched metadata

---

## 📊 Testing Your Custom Training

After training, test with these queries:

```bash
# Test name + company connection
python train_data.py --test "What is Geetika's current company?"

# Test role query
python train_data.py --test "What is Geetika's job title?"

# Test contact info
python train_data.py --test "How to contact Geetika?"
```

If the Q&A pairs are working, you should see high relevance scores (>0.8).
