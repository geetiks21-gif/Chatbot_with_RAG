# AI Agent MVP - Sample Documentation

Welcome to the AI Agent MVP! This document explains how to use the AI Agent.

## Getting Started

The AI Agent MVP is a customizable chatbot that can answer questions based on your documents. It uses RAG (Retrieval-Augmented Generation) to provide accurate, context-aware responses.

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)
- At least 2GB of RAM

### Installation

1. Clone or download the ai_agent_mvp folder
2. Install dependencies: `pip install -r requirements.txt`
3. Run the app: `streamlit run app.py`

## Features

### 1. Document Training

You can train the AI with your own documents:
- Place documents in `data/documents/`
- Run `python train_data.py`
- The AI will learn from your content

Supported file types:
- PDF files (.pdf)
- Text files (.txt)
- Markdown files (.md)
- CSV files (.csv)
- JSON files (.json)

### 2. Customizable Responses

Configure the AI's behavior in `config/settings.yaml`:
- Change the agent name
- Adjust response temperature
- Set token limits

### 3. Multiple Data Sources

Create separate knowledge bases for different topics:
- Support documentation
- Product information
- FAQs and troubleshooting

## Configuration

### Basic Settings

Edit `config/settings.yaml`:

```yaml
agent:
  name: "My AI Assistant"
  
llm:
  provider: "openai"
  parameters:
    temperature: 0.3
```

### Training Settings

Edit `config/training_config.yaml`:

```yaml
chunking:
  strategy: "recursive"
  chunk_size: 1000
```

## Troubleshooting

### Common Issues

**Q: The AI doesn't know about my documents**
A: Make sure you ran `python train_data.py` after adding documents.

**Q: Responses are too slow**
A: Try reducing max_tokens in settings.yaml.

**Q: Getting "rate limited" errors**
A: Wait a moment and try again, or check your API configuration.

## Support

For help and updates, check the project documentation or contact support.

---

*Last updated: February 2026*
