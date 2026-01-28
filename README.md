# PrivacyAuditor

Privacy-First Document Auditor built with Streamlit, LangChain, ChromaDB, and Ollama.

## Stack
- **Streamlit** - Web UI framework
- **LangChain** - LLM orchestration and document processing
- **ChromaDB** - Vector database for document embeddings
- **Ollama** - Local LLM inference (DeepSeek R1 + nomic-embed-text)

## Features
- 🔒 **Privacy-First**: All processing happens locally
- 📄 **PDF Processing**: Extract and chunk documents with error handling
- 🧠 **AI Analysis**: DeepSeek R1 reasoning with visible thought process
- 🏥 **Specialized Audits**: Legal and Medical document analysis
- 💾 **Persistent Storage**: ChromaDB vector database
- 🎯 **Risk Scoring**: 1-5 scale risk assessment

## Quickstart

### 1. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Install and run Ollama

- **Install**: Download from https://ollama.com/download
- **Start**: The service usually starts automatically after installation
- **Verify**: Ensure it's running at http://localhost:11434

### 4. Pull required models with Ollama

```bash
# Pull DeepSeek R1 7B reasoning model (required for analysis)
ollama pull deepseek-r1:7b

# Pull nomic embed text model (required for embeddings)
ollama pull nomic-embed-text
```

**Note**: These models are large (~4GB each). Ensure you have sufficient disk space and a stable internet connection.

### 5. Run the application

```bash
streamlit run app.py
```

The app will open in your browser at http://localhost:8501

## Project Structure
```
PrivacyAuditor/
├── app.py                 # Main Streamlit application
├── utils/
│   ├── __init__.py       # Package initialization
│   ├── processor.py      # PDF processing and ChromaDB operations
│   └── auditor.py        # Privacy audit logic and DeepSeek integration
├── requirements.txt      # Python dependencies
├── setup.py             # Package setup configuration
├── README.md            # This file
├── .chroma/             # ChromaDB persistence directory (auto-created)
└── _uploads/            # Temporary PDF storage (auto-created)
```

## Usage

1. **Upload Document**: Use the sidebar file uploader to upload a PDF
2. **Process**: The system will automatically extract text and create embeddings
3. **Select Category**: Choose "Legal" or "Medical" audit type
4. **Run Audit**: Click "Start Audit" to analyze the document
5. **Review Results**: 
   - View AI reasoning in the "🧠 AI Thought Process" expander
   - See findings and risk scores in the main report

## Environment Requirements

- **Python**: >= 3.9
- **Ollama**: Running locally at http://localhost:11434
- **Models**: deepseek-r1:7b and nomic-embed-text
- **Storage**: ChromaDB persistence in `./.chroma`
- **Memory**: ~8GB RAM recommended for DeepSeek R1

## Error Handling

- **Password-protected PDFs**: Gracefully handled with clear error messages
- **Empty PDFs**: Detected and reported to user
- **Missing models**: Automatic detection with pull instructions
- **Ollama connectivity**: Status checking with troubleshooting guidance

## Technical Details

### Document Processing
- **Text Extraction**: PyPDFLoader with error handling
- **Chunking**: 1000 characters with 200-character overlap
- **Embeddings**: nomic-embed-text via Ollama
- **Storage**: Persistent ChromaDB collection named `document_vault`

### Privacy Analysis
- **Legal Audits**: Terms of Service, Privacy Policies, contracts
  - Data sharing clauses, opt-out defaults, arbitration terms
  - Tracking consent, retention policies, third-party integrations
- **Medical Audits**: HIPAA forms, consent forms, health policies
  - PHI handling, de-identification, emergency exceptions
  - Patient rights, storage durations, compliance requirements

### AI Reasoning
- **Model**: DeepSeek R1 7B with reasoning capabilities
- **Thinking Process**: Visible step-by-step analysis
- **Output Format**: Structured markdown with risk scores
- **Temperature**: 0.1 for consistent analysis

## Troubleshooting

### Ollama Issues
```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Restart Ollama service (varies by OS)
# Windows: Check Services or restart from Start Menu
# macOS: brew services restart ollama
# Linux: systemctl restart ollama
```

### Model Issues
```bash
# List installed models
ollama list

# Re-pull models if needed
ollama pull deepseek-r1:7b
ollama pull nomic-embed-text
```

### ChromaDB Issues
- Delete `.chroma` directory to reset the database
- Re-upload and process documents

## License

MIT License - see LICENSE file for details

## Contributing

Contributions welcome! Please read contributing guidelines and submit pull requests.

---

**Note**: This tool is designed for privacy analysis and should not replace professional legal or compliance review.
