# Document to Embeddings Converter

A comprehensive Python tool for converting documents into embeddings using various LLM providers including OpenAI, Groq, Ollama, and HuggingFace.

## Features

### Core Features
- ✅ **Multiple LLM Provider Support**: OpenAI, Groq, Ollama, HuggingFace
- ✅ **Various Model Options**: GPT-4, Llama 3.3, Mistral, and more
- ✅ **Document Format Support**: PDF, TXT, DOCX, MD, CSV, JSON
- ✅ **Multiple Output Formats**: NumPy, JSON, Pickle, Parquet, HDF5
- ✅ **Batch Processing**: Process single files or entire directories
- ✅ **Configurable Chunking**: Customizable chunk size and overlap

### Additional Features (Not Originally Mentioned)
- 📊 **Progress Tracking**: Real-time progress bars for embedding generation
- 🔄 **Retry Mechanism**: Automatic retries for failed API calls
- 💾 **Caching Support**: Cache embeddings to avoid reprocessing
- 📝 **Comprehensive Metadata**: Track processing details and document hashes
- 🔍 **Document Deduplication**: Detect and skip already processed documents
- ⚡ **Batch Processing**: Efficient batch processing for large documents
- 🛡️ **Error Handling**: Robust error handling and logging
- 🔧 **Configuration Files**: YAML-based configuration support
- 📈 **Vector Store Integration**: Optional integration with vector databases
- 🎯 **Quality Checks**: Validate chunk sizes and embedding dimensions

## Installation

### Basic Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/doc-embeddings-converter.git
cd doc-embeddings-converter

# Install required dependencies
pip install -r requirements.txt
```

### Provider-Specific Setup

#### OpenAI
```bash
export OPENAI_API_KEY="your-api-key-here"
```

#### Groq
```bash
export GROQ_API_KEY="your-groq-api-key-here"
```

#### Ollama
```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Pull a model
ollama pull llama3.3
ollama pull nomic-embed-text
```

#### HuggingFace
No API key required for local models. Models will be downloaded automatically on first use.

## Usage

### Basic Usage

```bash
# Convert a single PDF using OpenAI
python main.py \
  --provider openai \
  --model text-embedding-3-small \
  --input app/Understanding_Climate_Change.pdf \
  --output embeddings.npz \
  --format numpy

# Convert using Ollama (local)
python main.py \
  --provider ollama \
  --model nomic-embed-text \
  --input app/Understanding_Climate_Change.pdf \
  --output embeddings.json \
  --format json

# Convert using Groq
python app/main.py \
  --provider groq \
  --model llama-3.3-70b-versatile \
  --input app/Understanding_Climate_Change.pdf \
  --output embeddings.parquet \
  --format parquet \
  --api-key "your-groq-key"
```

### Advanced Usage

```bash
# Process entire directory with custom chunking
python main.py \
  --provider huggingface \
  --model sentence-transformers/all-mpnet-base-v2 \
  --input ./documents/ \
  --output ./embeddings/output \
  --format hdf5 \
  --chunk-size 500 \
  --chunk-overlap 50 \
  --batch-size 32

# List available models for a provider
python main.py --provider openai --list-models

# Enable verbose logging and caching
python main.py \
  --provider openai \
  --model text-embedding-3-large \
  --input document.pdf \
  --output embeddings.npz \
  --format numpy \
  --cache \
  --verbose
```

### Python API Usage

```python
from main import EmbeddingConfig, DocumentProcessor, EmbeddingSaver

# Configure the embedding generation
config = EmbeddingConfig(
    provider='openai',
    model_name='text-embedding-3-small',
    chunk_size=1000,
    chunk_overlap=200,
    api_key='your-api-key'
)

# Create processor
processor = DocumentProcessor(config)

# Process document
embeddings, texts, metadata = processor.process_document('document.pdf')

# Save embeddings
EmbeddingSaver.save(
    embeddings=embeddings,
    texts=texts,
    metadata=metadata,
    output_path='embeddings.npz',
    format='numpy'
)
```

## Supported Formats

### Input Document Formats
- **PDF** (.pdf)
- **Text** (.txt)
- **Word** (.docx, .doc)
- **Markdown** (.md)
- **CSV** (.csv)
- **JSON** (.json)

### Output Embedding Formats

| Format | Extension | Use Case | Pros | Cons |
|--------|-----------|----------|------|------|
| NumPy | .npz | Scientific computing | Compressed, fast loading | Python-specific |
| JSON | .json | Web APIs, JavaScript | Human-readable, universal | Large file size |
| Pickle | .pkl | Python applications | Preserves Python objects | Python-specific, version issues |
| Parquet | .parquet | Big data, analytics | Columnar, compressed | Requires pandas |
| HDF5 | .h5 | Large datasets | Hierarchical, metadata | Requires h5py |

## Configuration

Create a `config.yaml` file to customize settings:

```yaml
providers:
  openai:
    api_key: ${OPENAI_API_KEY}
    default_model: text-embedding-3-small

processing:
  chunk_size: 1000
  chunk_overlap: 200
  batch_size: 100

storage:
  default_format: numpy
  cache:
    enabled: true
    directory: ./.cache/embeddings
```

## Model Selection Guide

### OpenAI Models
- **text-embedding-3-small**: Fast, cost-effective, 1536 dimensions
- **text-embedding-3-large**: Higher quality, 3072 dimensions
- **text-embedding-ada-002**: Legacy model, 1536 dimensions

### Ollama Models
- **nomic-embed-text**: Optimized for embeddings, 768 dimensions
- **llama3.3**: Latest Llama model
- **mistral**: Efficient 7B model

### HuggingFace Models
- **all-MiniLM-L6-v2**: Fast, lightweight, 384 dimensions
- **all-mpnet-base-v2**: Balanced performance, 768 dimensions
- **bge-large-en-v1.5**: State-of-the-art, 1024 dimensions

## Performance Optimization

### Tips for Large Documents
1. **Adjust Batch Size**: Larger batches for GPU, smaller for CPU
2. **Use Caching**: Enable caching to avoid reprocessing
3. **Parallel Processing**: Process multiple files concurrently
4. **Optimize Chunk Size**: Balance between context and processing time

### Memory Management
```bash
# For large documents, use streaming mode
python main.py \
  --provider huggingface \
  --model all-MiniLM-L6-v2 \
  --input large_document.pdf \
  --output embeddings.npz \
  --batch-size 10 \
  --chunk-size 500
```

## Troubleshooting

### Common Issues

1. **Out of Memory**
   - Reduce batch size
   - Use smaller models
   - Process in chunks

2. **API Rate Limits**
   - Add delays between requests
   - Use local models (Ollama, HuggingFace)
   - Implement exponential backoff

3. **Unsupported Document Format**
   - Convert to supported format
   - Check file encoding
   - Ensure file is not corrupted

## API Reference

### EmbeddingConfig
```python
config = EmbeddingConfig(
    provider='openai',           # LLM provider
    model_name='model-name',     # Specific model
    chunk_size=1000,             # Characters per chunk
    chunk_overlap=200,           # Overlap between chunks
    batch_size=100,              # Embeddings per batch
    api_key=None,                # API key (optional)
    api_base=None,               # Custom endpoint (optional)
)
```

### DocumentProcessor
```python
processor = DocumentProcessor(