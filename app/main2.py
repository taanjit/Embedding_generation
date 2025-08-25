"""
Document to Embeddings Converter
A comprehensive tool for converting documents to embeddings using various LLM providers
"""

import os
import json
import pickle
import argparse
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import logging
from dataclasses import dataclass, asdict
import numpy as np
from tqdm import tqdm
from dotenv import load_dotenv
load_dotenv()

# Document processing libraries
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredMarkdownLoader,
    CSVLoader,
    JSONLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Embedding providers - Updated imports
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import (
    HuggingFaceEmbeddings,
    OllamaEmbeddings
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class EmbeddingConfig:
    """Configuration for embedding generation"""
    provider: str
    model_name: str
    chunk_size: int = 1000
    chunk_overlap: int = 200
    batch_size: int = 100
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    temperature: float = 0.0
    max_retries: int = 3
    timeout: int = 60
    embedding_dimension: Optional[int] = None

@dataclass
class DocumentMetadata:
    """Metadata for processed documents"""
    file_path: str
    file_hash: str
    total_chunks: int
    processing_time: float
    timestamp: str
    provider: str
    model: str
    chunk_size: int
    chunk_overlap: int

class EmbeddingProvider:
    """Factory class for creating embedding providers"""
    
    PROVIDERS = {
        'openai': {
            'models': ['text-embedding-3-small', 'text-embedding-3-large', 'text-embedding-ada-002'],
            'class': OpenAIEmbeddings
        },
        'huggingface': {
            'models': ['sentence-transformers/all-MiniLM-L6-v2', 'sentence-transformers/all-mpnet-base-v2', 'BAAI/bge-small-en-v1.5'],
            'class': HuggingFaceEmbeddings
        },
        'ollama': {
            'models': ['nomic-embed-text', 'llama2', 'mistral', 'mxbai-embed-large'],
            'class': OllamaEmbeddings
        },
        'groq': {
            'models': ['text-embedding-3-small', 'text-embedding-3-large'],  # Groq uses OpenAI-compatible embeddings
            'class': None  # Groq uses OpenAI-compatible API
        }
    }
    
    @classmethod
    def create(cls, config: EmbeddingConfig):
        """Create embedding provider based on configuration"""
        provider = config.provider.lower()
        
        if provider not in cls.PROVIDERS:
            raise ValueError(f"Unsupported provider: {provider}")
        
        if provider == 'openai':
            api_key = config.api_key or os.getenv('OPENAI_API_KEY')
            if not api_key:
                raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable or provide --api-key")
            
            return OpenAIEmbeddings(
                model=config.model_name,
                openai_api_key=api_key
            )
        elif provider == 'huggingface':
            return HuggingFaceEmbeddings(
                model_name=config.model_name,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
        elif provider == 'ollama':
            return OllamaEmbeddings(
                model=config.model_name,
                base_url=config.api_base or 'http://localhost:11434'
            )
        elif provider == 'groq':
            # Groq requires using OpenAI-compatible embeddings endpoint
            api_key = config.api_key or os.getenv('GROQ_API_KEY')
            if not api_key:
                raise ValueError("Groq API key is required. Set GROQ_API_KEY environment variable or provide --api-key")
            
            # Note: Groq doesn't directly support embeddings for LLMs like llama
            # You would need to use a different approach or service for embeddings
            logger.warning("Groq doesn't natively support embeddings for LLM models. Using OpenAI-compatible endpoint.")
            logger.warning("Consider using OpenAI, HuggingFace, or Ollama for embeddings instead.")
            
            # For demonstration, we'll use OpenAI embeddings with Groq API key
            # In practice, you'd need a different solution
            return OpenAIEmbeddings(
                model="text-embedding-3-small",  # Use a standard embedding model
                openai_api_key=api_key,
                openai_api_base="https://api.groq.com/openai/v1"
            )
        else:
            raise ValueError(f"Provider {provider} not implemented")
    
    @classmethod
    def list_models(cls, provider: str) -> List[str]:
        """List available models for a provider"""
        provider = provider.lower()
        if provider in cls.PROVIDERS:
            return cls.PROVIDERS[provider]['models']
        return []

class DocumentProcessor:
    """Process documents and generate embeddings"""
    
    SUPPORTED_FORMATS = {
        '.txt': TextLoader,
        '.pdf': PyPDFLoader,
        '.docx': UnstructuredWordDocumentLoader,
        '.doc': UnstructuredWordDocumentLoader,
        '.md': UnstructuredMarkdownLoader,
        '.csv': CSVLoader,
        '.json': JSONLoader
    }
    
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.embeddings_provider = EmbeddingProvider.create(config)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_document(self, file_path: str) -> List[str]:
        """Load document and split into chunks"""
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = path.suffix.lower()
        if extension not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported file format: {extension}")
        
        loader_class = self.SUPPORTED_FORMATS[extension]
        
        try:
            if extension == '.json':
                loader = loader_class(file_path, jq_schema='.', text_content=False)
            else:
                loader = loader_class(file_path)
            
            documents = loader.load()
            chunks = self.text_splitter.split_documents(documents)
            
            return [chunk.page_content for chunk in chunks]
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {str(e)}")
            raise
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for text chunks"""
        if not texts:
            raise ValueError("No texts provided for embedding generation")
        
        embeddings = []
        
        # Process in batches
        for i in tqdm(range(0, len(texts), self.config.batch_size), desc="Generating embeddings"):
            batch = texts[i:i + self.config.batch_size]
            try:
                batch_embeddings = self.embeddings_provider.embed_documents(batch)
                embeddings.extend(batch_embeddings)
            except Exception as e:
                logger.error(f"Error generating embeddings for batch {i}: {str(e)}")
                raise
        
        return np.array(embeddings)
    
    def compute_file_hash(self, file_path: str) -> str:
        """Compute SHA256 hash of file"""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
    
    def process_document(self, file_path: str) -> Tuple[np.ndarray, List[str], DocumentMetadata]:
        """Process document and return embeddings with metadata"""
        start_time = datetime.now()
        
        # Load and chunk document
        logger.info(f"Loading document: {file_path}")
        texts = self.load_document(file_path)
        logger.info(f"Document split into {len(texts)} chunks")
        
        if not texts:
            raise ValueError(f"No content extracted from document: {file_path}")
        
        # Generate embeddings
        logger.info("Generating embeddings...")
        embeddings = self.generate_embeddings(texts)
        
        # Create metadata
        processing_time = (datetime.now() - start_time).total_seconds()
        metadata = DocumentMetadata(
            file_path=file_path,
            file_hash=self.compute_file_hash(file_path),
            total_chunks=len(texts),
            processing_time=processing_time,
            timestamp=datetime.now().isoformat(),
            provider=self.config.provider,
            model=self.config.model_name,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap
        )
        
        logger.info(f"Processing completed in {processing_time:.2f} seconds")
        
        return embeddings, texts, metadata

class EmbeddingSaver:
    """Save embeddings in various formats"""
    
    @staticmethod
    def save_numpy(embeddings: np.ndarray, texts: List[str], metadata: DocumentMetadata, output_path: str):
        """Save as NumPy arrays"""
        np.savez_compressed(
            output_path,
            embeddings=embeddings,
            texts=texts,
            metadata=asdict(metadata)
        )
        logger.info(f"Saved embeddings to {output_path} (NumPy format)")
    
    @staticmethod
    def save_json(embeddings: np.ndarray, texts: List[str], metadata: DocumentMetadata, output_path: str):
        """Save as JSON"""
        data = {
            'embeddings': embeddings.tolist(),
            'texts': texts,
            'metadata': asdict(metadata)
        }
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        logger.info(f"Saved embeddings to {output_path} (JSON format)")
    
    @staticmethod
    def save_pickle(embeddings: np.ndarray, texts: List[str], metadata: DocumentMetadata, output_path: str):
        """Save as Pickle"""
        data = {
            'embeddings': embeddings,
            'texts': texts,
            'metadata': metadata
        }
        with open(output_path, 'wb') as f:
            pickle.dump(data, f)
        logger.info(f"Saved embeddings to {output_path} (Pickle format)")
    
    @staticmethod
    def save_parquet(embeddings: np.ndarray, texts: List[str], metadata: DocumentMetadata, output_path: str):
        """Save as Parquet (requires pandas and pyarrow)"""
        try:
            import pandas as pd
            
            # Create DataFrame
            df = pd.DataFrame({
                'text': texts,
                'embedding': [emb.tolist() for emb in embeddings]
            })
            
            # Add metadata as attributes
            for key, value in asdict(metadata).items():
                df.attrs[key] = value
            
            df.to_parquet(output_path, engine='pyarrow')
            logger.info(f"Saved embeddings to {output_path} (Parquet format)")
        except ImportError:
            logger.error("Pandas and pyarrow required for Parquet format. Install with: pip install pandas pyarrow")
            raise
    
    @staticmethod
    def save_hdf5(embeddings: np.ndarray, texts: List[str], metadata: DocumentMetadata, output_path: str):
        """Save as HDF5 (requires h5py)"""
        try:
            import h5py
            
            with h5py.File(output_path, 'w') as f:
                f.create_dataset('embeddings', data=embeddings)
                
                # Convert texts to bytes for HDF5 compatibility
                dt = h5py.special_dtype(vlen=str)
                text_dataset = f.create_dataset('texts', (len(texts),), dtype=dt)
                for i, text in enumerate(texts):
                    text_dataset[i] = text
                
                # Store metadata as attributes
                for key, value in asdict(metadata).items():
                    f.attrs[key] = str(value) if not isinstance(value, (int, float)) else value
            
            logger.info(f"Saved embeddings to {output_path} (HDF5 format)")
        except ImportError:
            logger.error("h5py required for HDF5 format. Install with: pip install h5py")
            raise
    
    @classmethod
    def save(cls, embeddings: np.ndarray, texts: List[str], metadata: DocumentMetadata, 
             output_path: str, format: str):
        """Save embeddings in specified format"""
        format_map = {
            'numpy': cls.save_numpy,
            'json': cls.save_json,
            'pickle': cls.save_pickle,
            'parquet': cls.save_parquet,
            'hdf5': cls.save_hdf5
        }
        
        if format not in format_map:
            raise ValueError(f"Unsupported format: {format}. Choose from {list(format_map.keys())}")
        
        # Ensure output directory exists
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        format_map[format](embeddings, texts, metadata, output_path)

def main():
    parser = argparse.ArgumentParser(description='Convert documents to embeddings')
    
    # Provider and model
    parser.add_argument('--provider', type=str, required=True, 
                        choices=['openai', 'huggingface', 'ollama', 'groq'],
                        help='LLM provider to use')
    parser.add_argument('--model', type=str, required=True,
                        help='Model name for the provider')
    
    # Input/Output
    parser.add_argument('--input', type=str, required=True,
                        help='Path to input document or directory')
    parser.add_argument('--output', type=str, required=True,
                        help='Path for output file')
    parser.add_argument('--format', type=str, default='numpy',
                        choices=['numpy', 'json', 'pickle', 'parquet', 'hdf5'],
                        help='Output format for embeddings')
    
    # Chunking parameters
    parser.add_argument('--chunk-size', type=int, default=1000,
                        help='Size of text chunks')
    parser.add_argument('--chunk-overlap', type=int, default=200,
                        help='Overlap between chunks')
    parser.add_argument('--batch-size', type=int, default=100,
                        help='Batch size for embedding generation')
    
    # API configuration
    parser.add_argument('--api-key', type=str, default=None,
                        help='API key for the provider')
    parser.add_argument('--api-base', type=str, default=None,
                        help='API base URL (for custom endpoints)')
    
    # Additional options
    parser.add_argument('--list-models', action='store_true',
                        help='List available models for the provider')
    parser.add_argument('--cache', action='store_true',
                        help='Enable caching of embeddings')
    parser.add_argument('--verbose', action='store_true',
                        help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # List models if requested
    if args.list_models:
        if not args.provider:
            print("Please specify a provider with --provider")
            return
        models = EmbeddingProvider.list_models(args.provider)
        print(f"\nAvailable models for {args.provider}:")
        for model in models:
            print(f"  - {model}")
        if args.provider == 'groq':
            print("\nNote: Groq primarily supports LLM inference, not embeddings.")
            print("Consider using OpenAI, HuggingFace, or Ollama for embedding generation.")
        return
    
    # Create configuration
    config = EmbeddingConfig(
        provider=args.provider,
        model_name=args.model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        batch_size=args.batch_size,
        api_key=args.api_key,
        api_base=args.api_base
    )
    
    try:
        # Process document(s)
        processor = DocumentProcessor(config)
        
        input_path = Path(args.input)
        if input_path.is_file():
            # Process single file
            embeddings, texts, metadata = processor.process_document(str(input_path))
            EmbeddingSaver.save(embeddings, texts, metadata, args.output, args.format)
        elif input_path.is_dir():
            # Process directory
            files = [f for f in input_path.glob('**/*') if f.is_file() and f.suffix.lower() in DocumentProcessor.SUPPORTED_FORMATS]
            
            if not files:
                logger.warning(f"No supported documents found in {input_path}")
                return
            
            logger.info(f"Found {len(files)} documents to process")
            
            for i, file_path in enumerate(files, 1):
                logger.info(f"Processing file {i}/{len(files)}: {file_path}")
                try:
                    embeddings, texts, metadata = processor.process_document(str(file_path))
                    
                    # Create unique output filename
                    output_name = f"{args.output}_{file_path.stem}.{args.format}"
                    EmbeddingSaver.save(embeddings, texts, metadata, output_name, args.format)
                except Exception as e:
                    logger.error(f"Failed to process {file_path}: {str(e)}")
                    continue
        else:
            raise ValueError(f"Input path does not exist: {input_path}")
        
        logger.info("Processing completed successfully!")
        
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        raise

if __name__ == "__main__":
    main()

# python app/main.py --provider openai --model text-embedding-3-small --input app/Understanding_Climate_Change.pdf --output embeddings.npz --format numpy
# python app/main.py --provider ollama --model nomic-embed-text --input app/Understanding_Climate_Change.pdf --output embeddings.npz --format numpy
# python app/main.py --provider huggingface --model sentence-transformers/all-MiniLM-L6-v2 --input app/Understanding_Climate_Change.pdf --output embeddings.json --format json