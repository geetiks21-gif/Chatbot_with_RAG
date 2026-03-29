# 🤖 AI Agent MVP Platform

A modular, open-source AI Agent platform with RAG (Retrieval Augmented Generation), document chunking, embeddings, and ChromaDB vector search.

## ✨ Features

- **🔌 Pluggable LLM Support**: Azure OpenAI, OpenAI, Ollama (local)
- **📊 RAG (Retrieval Augmented Generation)**: Context-aware responses from your data
- **🗄️ Vector Database**: ChromaDB for semantic search
- **☁️ Azure Storage Integration**: Sync data from Azure Blob Storage
- **🔧 Customizable Handlers**: Create domain-specific query handlers
- **🔒 Security Built-in**: Rate limiting, input validation, API key auth
- **🎨 Streamlit UI**: Modern, responsive chat interface

---

## 🚀 Quick Start (Windows)

### Option 1: One-Click Start
```batch
# Double-click start.bat or run:
start.bat
```

### Option 2: Manual Setup

```powershell
# 1. Navigate to the MVP folder
cd ai_agent_mvp

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set environment variables (or edit config/settings.yaml)
$env:OPENAI_API_KEY = "your-key"

# 5. Run the app
streamlit run app.py
```

### Option 3: Python Quick Start
```bash
python quick_start.py
```

---

## ⚙️ Configuration

### 1. LLM Settings (`config/settings.yaml`)

**OpenAI (Default):**
```yaml
llm:
  provider: "openai"
  openai:
    api_key: "YOUR_KEY"           # Or use env: OPENAI_API_KEY
    model: "gpt-4-turbo-preview"
```

**Azure OpenAI:**
```yaml
llm:
  provider: "azure"
  azure:
    api_key: "YOUR_KEY"          # Or use env: AZURE_OPENAI_API_KEY
    endpoint: "YOUR_ENDPOINT"    # Or use env: AZURE_OPENAI_ENDPOINT
    deployment_name: "gpt-4o"
```

### 2. Azure Storage (`config/storage.yaml`)

```yaml
azure_blob:
  connection_string: "YOUR_CONNECTION_STRING"
  container_name: "your-container"
```

### 3. System Prompts (`config/prompts.yaml`)

```yaml
system_prompt: |
  You are {agent_name}, an intelligent AI assistant...
```

---

## 🧪 Running Tests

```powershell
# Activate venv first
venv\Scripts\activate

# Run tests
pytest tests/ -v
```

---

## 📁 Project Structure

```
ai_agent_mvp/
├── app.py                     # 🚀 Main Streamlit application
├── quick_start.py             # Quick start helper script
├── start.bat                  # Windows one-click launcher
├── requirements.txt           # Python dependencies
├── README.md                  # This file
│
├── config/                    # ⚙️ Configuration files
│   ├── settings.yaml          # Main settings (LLM, handlers, UI)
│   ├── storage.yaml           # Azure Storage credentials
│   └── prompts.yaml           # System prompts (customizable)
│
├── core/                      # 🔧 Core components
│   ├── __init__.py
│   ├── llm_client.py          # Universal LLM client (Azure/OpenAI/Ollama)
│   ├── vector_store.py        # VectorDB (ChromaDB) management
│   ├── rag_engine.py          # RAG query engine
│   └── security.py            # Rate limiting, validation, auth
│
├── storage/                   # 💾 Data storage integration
│   ├── __init__.py
│   ├── azure_connector.py     # Azure Blob Storage connector
│   └── data_loader.py         # Data loading utilities (JSON, CSV, TXT)
│
├── handlers/                  # 🎯 Query handlers (CUSTOMIZE THESE)
│   ├── __init__.py
│   ├── base_handler.py        # Base handler class & registry
│   └── (add custom handlers here)
│
├── data/                      # 📊 Local data storage
│   └── .gitkeep
│
└── tests/                     # 🧪 Test suite
    ├── __init__.py
    └── test_components.py
```

---

## 🔧 Customization Guide

### Creating Custom Handlers

1. **Create a new handler** by extending `BaseHandler`:

```python
# handlers/my_custom_handler.py
from handlers.base_handler import BaseHandler, HandlerResult, HandlerPriority

class MyCustomHandler(BaseHandler):
    name = "my_custom_handler"
    description = "Handles my specific use case"
    priority = HandlerPriority.HIGH
    
    # Regex patterns that trigger this handler
    patterns = [
        r"my\s*specific\s*query",
        r"(custom|special)\s*request"
    ]
    
    # Keywords that trigger this handler
    keywords = ["custom", "special", "my data"]
    
    def handle(self, query, context=None):
        # Your custom logic here
        response = "Custom response based on your data"
        
        return HandlerResult(
            handled=True,
            response=response,
            metadata={"handler": self.name}
        )
```

2. **Register in `handlers/__init__.py`**:
```python
from .my_custom_handler import MyCustomHandler
```

3. **Enable in `config/settings.yaml`**:
```yaml
handlers:
  my_custom:
    enabled: true
```

---

## 🔒 Security Features

- **Rate Limiting**: Configurable per-minute/per-hour limits
- **Input Validation**: SQL injection, XSS prevention
- **API Key Auth**: Optional API key authentication
- **Audit Logging**: Track all queries and responses

Configure in `config/settings.yaml`:
```yaml
security:
  rate_limit:
    requests_per_minute: 30
    requests_per_hour: 500
  validation:
    max_input_length: 5000
```

---

## 📈 Adding Data to RAG

### Index Documents for Semantic Search

```python
from core import VectorStore, RAGEngine
from core.llm_client import LLMClient

# Initialize components
llm = LLMClient(config["llm"])
store = VectorStore(config["vector_db"])
rag = RAGEngine(llm, store)

# Add documents
rag.index_file("data/my_document.txt")
rag.index_documents(
    ["Document 1 content", "Document 2 content"],
    metadatas=[{"source": "doc1"}, {"source": "doc2"}]
)

# Query
response = rag.query("What does document 1 say?")
print(response.answer)
```

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| "Module not found" | Run `pip install -r requirements.txt` |
| "Azure API error" | Check `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_ENDPOINT` |
| "Rate limited" | Wait or increase limits in settings.yaml |
| "No response" | Check LLM configuration and API connectivity |

---

## 📝 License

Internal use only. Contact the Performance Engineering team for distribution.

### Azure App Service
See `deployment/azure-deploy.md` for detailed instructions.

---

**Version:** 1.0.0  
**License:** MIT
