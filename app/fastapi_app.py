# fastapi_app.py
import uvicorn
from fastapi import FastAPI, UploadFile, Form, HTTPException
from pathlib import Path
import shutil
import tempfile
from enum import Enum
from main import EmbeddingConfig, DocumentProcessor, EmbeddingSaver, EmbeddingProvider
from dotenv import load_dotenv
import json
from fastapi.middleware.cors import CORSMiddleware

# class ProviderList(str, Enum):
#     openai = "openai"
#     huggingface = "huggingface"
#     ollama = "ollama"


origins = [
    "http://localhost:4200",   # Angular dev server
    "http://127.0.0.1:4200",   # sometimes Angular runs here
    "http://192.168.3.82:4200" # if you open Angular from another device on LAN
]




PROVIDERSMODEL = {
    'openai': {
        'models': ['text-embedding-3-small', 'text-embedding-3-large', 'text-embedding-ada-002'],
        'output_format': ['numpy', 'json', 'parquet','pickle','hdf5'],
        
    },
    'huggingface': {
        'models': ['sentence-transformers/all-MiniLM-L6-v2', 'sentence-transformers/all-mpnet-base-v2', 'BAAI/bge-small-en-v1.5'],
        'output_format': ['numpy', 'json', 'parquet','pickle','hdf5'],
        
    }
    # ,
    # 'ollama': {
    #     'models': ['nomic-embed-text', 'mxbai-embed-large'],
    #     'output_format': ['numpy', 'json', 'parquet','pickle','hdf5'],
    # }
}    


app = FastAPI(title="Document to Embeddings API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,        # restrict to your frontend(s)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/providers")
async def get_providers():
    """
    Get the list of available embedding providers and their models.
    """
    # print(PROVIDERSMODEL.items())
    # return
    return {provider_data for provider_data, details in PROVIDERSMODEL.items()}

@app.get("/models/{provider}")
async def get_models(provider: str):
    """
    Get the list of available models for the specified provider.
    """
    return PROVIDERSMODEL[provider]['models']

@app.get("/output_format/{provider}")
async def get_output_format(provider: str):
    """
    Get the list of available models for the specified provider.
    """
    return PROVIDERSMODEL[provider]['output_format']


@app.post("/api-key/{provider}")
async def set_api_key(provider: str, api_key: str = Form(...)):
    """
    Save the API key for the specified provider into the .env file.
    """
    # Map provider to environment variable name
    env_var_map = {
        "openai": "OPENAI_API_KEY",
        "huggingface": "HUGGINGFACE_API_KEY"
        # "ollama": "OLLAMA_API_KEY"
    }
    env_var = env_var_map[provider]

    env_file = Path("app/.env")
    # Load existing .env content
    env_data = {}
    if env_file.exists():
        with open(env_file, "r") as f:
            for line in f:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    env_data[k] = v

    # Update or add the key
    env_data[env_var] = api_key

    # Write back to .env
    with open(env_file, "w") as f:
        for k, v in env_data.items():
            f.write(f"{k}=\"{v}\"\n")

    # Reload environment variables so it's available immediately
    load_dotenv(override=True)

    return {"message": f"API key set for {provider}", "env_var": env_var}



@app.post("/generate_embeddings")
async def generate_embeddings(
    provider: str = Form(...),
    model: str = Form(...),
    upload_folder: str = Form(...),
    output_format: str = Form("numpy"),
    chunk_size: int = Form(1000),
    chunk_overlap: int = Form(200),
    batch_size: int = Form(100),
    api_key: str = Form(None),
    api_base: str = Form(None),
    file: UploadFile = None
):
    if file is None:
        return {"error": "No file uploaded"}

    # Save uploaded file to a temp path
    upload_folder = Path("Embedding_Source_data/"+upload_folder)
    upload_folder.mkdir(parents=True, exist_ok=True) 

    # temp_dir = tempfile.mkdtemp()
    temp_file_path = Path(upload_folder) / file.filename
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Prepare output file path
    output_path = Path(upload_folder) / f"embeddings.{output_format}"
    metadata_path = Path(upload_folder) / f"embeddings_metadata.json"

    # Configure and process
    config = EmbeddingConfig(
        provider=provider,
        model_name=model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        batch_size=batch_size,
        api_key=api_key,
        api_base=api_base
    )

    try:
        processor = DocumentProcessor(config)
        embeddings, texts, metadata = processor.process_document(str(temp_file_path))
        EmbeddingSaver.save(embeddings, texts, metadata, str(output_path), output_format)


        # Save metadata as JSON
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata.__dict__, f, indent=2)

        # Return success and metadata (not the embeddings file itself here)
        return {
            "status": "success",
            "metadata": metadata.__dict__,
            "output_file": str(output_path)
        }
    except Exception as e:
        return {"error": str(e)}
    

@app.post("/check_metadata")
async def check_metadata(folder: str = Form(...)):
    """
    Check if embeddings_metadata.json exists in the given folder.
    If it exists, return its contents.
    """
    folder_path = Path("Embedding_Source_data/"+folder)
    if not folder_path.exists() or not folder_path.is_dir():
        raise HTTPException(status_code=400, detail="Invalid folder path")

    metadata_file = folder_path / "embeddings_metadata.json"
    if not metadata_file.exists():
        return {"status": "not_found", "message": "No embeddings_metadata.json file found"}

    try:
        with open(metadata_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return {"status": "success", "metadata": metadata}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading metadata file: {str(e)}")
    
# Extensions to hide
HIDDEN_EXTENSIONS = {".npy", ".json", ".pkl", ".parquet", ".h5", ".hdf5"}

@app.post("/list_files")
async def list_files(folder: str = Form(...), full_path: bool = False):
    """
    Get the list of files inside the given folder.
    Filters out embedding/storage formats like numpy, json, pickle, parquet, hdf5.
    """
    folder_path = Path("Embedding_Source_data/"+folder)
    if not folder_path.exists() or not folder_path.is_dir():
        raise HTTPException(status_code=400, detail="Invalid folder path")

    files = []
    for f in folder_path.iterdir():
        if f.is_file() and f.suffix.lower() not in HIDDEN_EXTENSIONS:
            files.append(str(f) if full_path else f.name)

    return {"folder": str(folder_path), "files": files}

@app.get("/list_folders")
async def list_folders() -> dict:
    """
    Get the list of subfolders inside the default 'Embedding_Source_data/' folder.
    """
    parent_folder = Path("Embedding_Source_data")

    if not parent_folder.exists() or not parent_folder.is_dir():
        raise HTTPException(status_code=400, detail="Folder 'Embedding_Source_data/' not found")

    # Get only directories
    folders: List[str] = [f.name for f in parent_folder.iterdir() if f.is_dir()]

    return {"parent_folder": str(parent_folder), "folders": folders}

from typing import List

@app.post("/delete_files")
async def delete_files(folder: str = Form(...), files: str = Form(...)):
    """
    Delete one or more files from the given folder.
    - `folder`: path to the folder
    - `files`: comma-separated file names to delete
    """
    folder_path = Path("Embedding_Source_data/"+folder)
    if not folder_path.exists() or not folder_path.is_dir():
        raise HTTPException(status_code=400, detail="Invalid folder path")

    file_list: List[str] = [f.strip() for f in files.split(",")]
    deleted, not_found = [], []

    for file_name in file_list:
        target = folder_path / file_name
        if target.exists() and target.is_file():
            target.unlink()
            deleted.append(file_name)
        else:
            not_found.append(file_name)

    return {
        "folder": str(folder_path),
        "deleted": deleted,
        "not_found": not_found
    }


if __name__ == "__main__":
    uvicorn.run("fastapi_app:app", host="0.0.0.0", port=8000, reload=True)


# # To run the FastAPI app, use the command:
# python app/fastapi_app.py