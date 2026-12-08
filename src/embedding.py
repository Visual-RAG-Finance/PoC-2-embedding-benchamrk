
import json
import logging
from pathlib import Path

import numpy as np
import requests


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "data" / "chunks.json"

OUTPUT_DIR = PROJECT_DIR / "data"

EMBEDDINGS_FILE = OUTPUT_DIR / "embeddings.npy"
METADATA_FILE = OUTPUT_DIR / "embedding_metadata.json"

OLLAMA_URL = "http://localhost:11434/api/embed"

MODEL_NAME = "bge-m3:latest"

BATCH_SIZE = 16

REQUEST_TIMEOUT = 180

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)


# ==========================================
# LOAD CHUNKS
# ==========================================

def load_chunks() -> list:
    """Load chunks from chunks.json."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {INPUT_FILE}"
        )

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list) or not chunks:
        raise ValueError("No chunks found in chunks.json")

    return chunks


# ==========================================
# CHECK OLLAMA CONNECTION
# ==========================================

def check_ollama():
    """Check whether Ollama is running and the model exists."""

    try:
        response = requests.get(
            "http://localhost:11434/api/tags",
            timeout=10
        )

        response.raise_for_status()

        models = response.json().get("models", [])

        available_models = [
            model["name"] for model in models
        ]

        if MODEL_NAME not in available_models:
            raise RuntimeError(
                f"{MODEL_NAME} is not installed. "
                f"Available models: {available_models}"
            )

        logging.info(f"Ollama connected. Model: {MODEL_NAME}")

    except requests.RequestException as error:
        raise ConnectionError(
            "Cannot connect to Ollama at localhost:11434. "
            "Make sure Ollama is running."
        ) from error


# ==========================================
# GENERATE EMBEDDINGS
# ==========================================

def generate_embeddings(texts: list) -> list:
    """Generate embeddings for a batch of text using Ollama."""

    payload = {
        "model": MODEL_NAME,
        "input": texts
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    result = response.json()

    embeddings = result.get("embeddings")

    if embeddings is None:
        raise ValueError(
            "Ollama response does not contain embeddings."
        )

    if len(embeddings) != len(texts):
        raise ValueError(
            "Number of embeddings does not match input texts."
        )

    return embeddings


# ==========================================
# PREPARE METADATA
# ==========================================

def prepare_metadata(chunks: list) -> list:
    """Keep chunk information aligned with embedding vectors."""

    metadata = []

    for chunk in chunks:

        metadata.append({
            "chunk_id": chunk.get("chunk_id"),
            "company": chunk.get("company"),
            "document": chunk.get("document"),
            "page": chunk.get("page"),
            "content_type": chunk.get("content_type"),
            "table_id": chunk.get("table_id"),
            "char_count": chunk.get("char_count")
        })

    return metadata


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    logging.info("=" * 50)
    logging.info("BGE-M3 EMBEDDING GENERATION")
    logging.info("=" * 50)

    # 1. Check Ollama
    check_ollama()

    # 2. Load chunks
    chunks = load_chunks()

    logging.info(f"Loaded {len(chunks)} chunks.")

    # 3. Prepare text and metadata
    texts = []

    for chunk in chunks:

        content = chunk.get("content", "").strip()

        if not content:
            raise ValueError(
                f"Empty content found: {chunk.get('chunk_id')}"
            )

        texts.append(content)

    metadata = prepare_metadata(chunks)

    # 4. Generate embeddings in batches
    all_embeddings = []

    total_batches = (
        len(texts) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for batch_index in range(total_batches):

        start = batch_index * BATCH_SIZE
        end = min(start + BATCH_SIZE, len(texts))

        batch_texts = texts[start:end]

        logging.info(
            f"Processing batch {batch_index + 1}/{total_batches} "
            f"({start + 1}-{end} of {len(texts)})"
        )

        try:

            batch_embeddings = generate_embeddings(batch_texts)

            all_embeddings.extend(batch_embeddings)

        except Exception as error:

            raise RuntimeError(
                f"Failed at batch {batch_index + 1}: {error}"
            ) from error

    # 5. Convert to NumPy array
    embeddings_array = np.asarray(
        all_embeddings,
        dtype=np.float32
    )

    # 6. Validate embedding dimensions
    if embeddings_array.ndim != 2:
        raise ValueError(
            "Invalid embedding array dimensions."
        )

    if embeddings_array.shape[0] != len(chunks):
        raise ValueError(
            "Embedding count does not match chunk count."
        )

    # 7. Save embedding vectors
    np.save(
        EMBEDDINGS_FILE,
        embeddings_array
    )

    # 8. Save metadata in matching order
    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4
        )

    # 9. Display summary
    logging.info("=" * 50)
    logging.info("EMBEDDING GENERATION COMPLETED")
    logging.info(f"Total chunks: {len(chunks)}")
    logging.info(f"Vector shape: {embeddings_array.shape}")
    logging.info(f"Vector dimensions: {embeddings_array.shape[1]}")
    logging.info(f"Model: {MODEL_NAME}")
    logging.info(f"Embeddings: {EMBEDDINGS_FILE}")
    logging.info(f"Metadata: {METADATA_FILE}")
    logging.info("=" * 50)


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
