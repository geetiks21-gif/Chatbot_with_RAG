# 📚 RAG Training Guide - AI Agent MVP

> **Train your AI Agent with your own documents in minutes!**

This guide explains how to use RAG (Retrieval-Augmented Generation) to make your AI Agent knowledgeable about your specific documents, data, and domain.

---

## 🎯 What is RAG Training?

RAG Training is the process of:
1. **Loading** your documents (PDF, TXT, MD, CSV, JSON)
2. **Chunking** them into optimal pieces
3. **Embedding** them as vectors (numerical representations)
4. **Storing** them in a searchable database

Once trained, your AI Agent can:
- Answer questions about your documents
- Find relevant information quickly
- Provide context-aware responses

---

## 🚀 Quick Start (5 Minutes)

### Step 1: Add Your Documents

Place your documents in the `data/documents` folder:

```
ai_agent_mvp/
├── data/
│   └── documents/           ← Put your files here!
│       ├── manual.pdf
│       ├── faq.txt
│       ├── guide.md
│       └── data.csv
```

### Step 2: Run Training

```bash
cd ai_agent_mvp
python train_data.py
```

### Step 3: Test Your AI

Start the app and ask questions about your documents:

```bash
streamlit run app.py
```

**That's it!** Your AI Agent now knows about your documents.

---

## 📁 Supported File Types

| Format | Extension | Best For | Library Required |
|--------|-----------|----------|------------------|
| Text | `.txt` | Plain text documents | Built-in |
| Markdown | `.md`, `.markdown` | Documentation, READMEs | Built-in |
| PDF | `.pdf` | Reports, manuals, papers | `pypdf` |
| **Word** | `.docx`, `.doc` | Resumes, reports, documents | `python-docx` |
| CSV | `.csv` | Structured data, tables | Built-in |
| JSON | `.json` | API data, configurations | Built-in |

### Installing Required Libraries

```bash
# For PDF support
pip install pypdf

# For Word document support  
pip install python-docx
```

---

## 🔧 Converting Complex Files

If you have complex files that aren't loading properly, you can convert them to simpler formats:

### Using Python

```python
from core.document_loaders import convert_file_to_text, convert_csv_to_text

# Convert any supported file to plain text
convert_file_to_text("resume.docx", "resume.txt")
convert_file_to_text("manual.pdf", "manual.txt")

# Convert complex CSV to readable text format
convert_csv_to_text("data.csv", "data_readable.txt")
```

### Tips for Complex Files

1. **Large CSVs**: Only include relevant columns, remove empty rows
2. **Scanned PDFs**: Convert to text using OCR tools first
3. **Complex Word docs**: May need to extract key content manually
4. **Excel files**: Save as CSV first, then import

---

## ⚙️ Configuration Options

### Basic Configuration

Edit `config/training_config.yaml`:

```yaml
# Where your documents are
source_directory: "./data/documents"

# Name for this knowledge base
collection_name: "my_knowledge"

# How to split documents
chunking:
  strategy: "recursive"    # recommended
  chunk_size: 1000         # characters per chunk
  chunk_overlap: 200       # overlap between chunks
```

### Chunking Strategies

| Strategy | Description | Best For |
|----------|-------------|----------|
| `fixed` | Fixed character count | Simple, reliable |
| `sentence` | Split by sentences | Q&A, FAQs |
| `recursive` | Smart splitting at natural boundaries | General use (recommended) |
| `markdown` | Split by headers | Documentation |

### Chunk Size Guidelines

| Content Type | Recommended Size | Overlap |
|-------------|------------------|---------|
| FAQ/Q&A | 300-500 | 50-100 |
| Documentation | 800-1200 | 150-200 |
| Technical manuals | 1000-1500 | 200-300 |
| Long-form content | 1500-2000 | 300-400 |

---

## 💻 Command Line Options

```bash
# Basic training
python train_data.py

# Custom source folder
python train_data.py --source ./my_docs

# Custom collection name (for multiple knowledge bases)
python train_data.py --collection support_docs

# Clear existing data before training
python train_data.py --reset

# Test search after training
python train_data.py --test "What is the return policy?"

# Show collection info
python train_data.py --info

# Custom chunk size
python train_data.py --chunk-size 500 --chunk-overlap 100

# Use custom config file
python train_data.py --config ./my_config.yaml
```

---

## 📊 Multiple Knowledge Bases

You can create separate knowledge bases for different topics:

```bash
# Train support documents
python train_data.py --source ./docs/support --collection support_kb

# Train product documentation
python train_data.py --source ./docs/products --collection products_kb

# Train FAQ
python train_data.py --source ./docs/faq --collection faq_kb
```

Then configure your AI to use specific collections for different queries.

---

## 🔧 Advanced: Custom Document Loaders

### Loading CSV with Specific Columns

```python
from core.document_loaders import CSVLoader

# Only use certain columns as content
loader = CSVLoader(
    content_columns=["question", "answer"],
    delimiter=","
)
documents = loader.load("./data/faq.csv")
```

### Loading JSON with Custom Structure

```python
from core.document_loaders import JSONLoader

# Extract content from a specific key
loader = JSONLoader(content_key="description")
documents = loader.load("./data/products.json")
```

### Custom Chunking

```python
from core.text_chunker import create_chunker

# Sentence-based chunking for Q&A
chunker = create_chunker(
    strategy="sentence",
    max_sentences=5,
    max_chunk_size=500
)

# Markdown chunking for documentation
chunker = create_chunker(
    strategy="markdown",
    chunk_size=1500,
    include_headers=True
)
```

---

## 📈 Training Best Practices

### 1. Quality Over Quantity
- Remove duplicate content
- Fix typos and formatting issues
- Remove irrelevant sections

### 2. Organize Your Data
```
data/documents/
├── category1/
│   ├── doc1.pdf
│   └── doc2.md
├── category2/
│   ├── data.csv
│   └── guide.txt
```

### 3. Test Incrementally
```bash
# Train a small batch first
python train_data.py --source ./test_docs --collection test

# Test with queries
python train_data.py --info --collection test
python train_data.py --test "my question" --collection test

# If satisfied, train full dataset
python train_data.py --source ./all_docs --collection production
```

### 4. Monitor Chunk Quality
- Chunks should be self-contained
- Avoid breaking mid-sentence
- Overlap helps preserve context

---

## 🐛 Troubleshooting

### "No documents found"
- Check the source directory path
- Verify file extensions are supported
- Check exclude patterns in config

### "ChromaDB error"
```bash
# Reset the vector database
python train_data.py --reset
```

### "Out of memory"
- Reduce batch_size in config
- Process fewer files at once
- Use smaller embedding model

### "PDF not loading"
```bash
# Install PDF support
pip install pypdf
```

### "Slow training"
- Use smaller embedding model (`all-MiniLM-L6-v2`)
- Increase chunk_size (fewer chunks)
- Process in batches

---

## 📋 Complete Example

### 1. Prepare Documents

Create a folder structure:
```
data/documents/
├── products/
│   ├── product_catalog.pdf
│   └── pricing.csv
├── support/
│   ├── faq.md
│   └── troubleshooting.txt
└── policies/
    └── return_policy.pdf
```

### 2. Configure Training

Edit `config/training_config.yaml`:
```yaml
source_directory: "./data/documents"
collection_name: "company_knowledge"

chunking:
  strategy: "recursive"
  chunk_size: 800
  chunk_overlap: 150

file_types:
  - ".pdf"
  - ".md"
  - ".txt"
  - ".csv"
```

### 3. Run Training

```bash
# Train the documents
python train_data.py

# Expected output:
# ============================================================
# RAG DATA TRAINING
# ============================================================
# Source: ./data/documents
# Collection: company_knowledge
# ----------------------------------------
# Step 1: Loading Documents
# ----------------------------------------
# Found 5 files in ./data/documents
# ✅ Loaded 5 documents
# ----------------------------------------
# Step 2: Chunking Documents
# ----------------------------------------
# ✅ Created 47 chunks
# ----------------------------------------
# Step 3: Storing in Vector Database
# ----------------------------------------
#   Batch 1: Stored 47 chunks
# ✅ Stored 47 chunks in collection 'company_knowledge'
# 
# ============================================================
# TRAINING COMPLETE
# ============================================================
# 📁 Files found:       5
# 📄 Documents loaded:  5
# ✂️  Chunks created:    47
# 💾 Chunks stored:     47
# ============================================================
```

### 4. Test It

```bash
# Test search
python train_data.py --test "What is the return policy?"

# Or start the app
streamlit run app.py
```

---

## 🎉 You're Ready!

Your AI Agent is now trained with your documents. It can:

✅ Answer questions about your content  
✅ Find relevant information quickly  
✅ Provide contextual responses  
✅ Cite sources when appropriate  

**Need help?** Check the logs in the terminal for detailed information about what's happening during training.

---

## 📚 Additional Resources

- **ChromaDB Documentation**: https://docs.trychroma.com/
- **Sentence Transformers**: https://www.sbert.net/
- **RAG Best Practices**: Research papers on retrieval-augmented generation

---

*Happy Training! 🚀*
