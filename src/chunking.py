
import json
import logging
import re
from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_DIR / "data" / "extracted"
OUTPUT_FILE = PROJECT_DIR / "data" / "chunks.json"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)


# ==========================================
# GET COMPANY NAME
# ==========================================

def get_company_name(filename: str) -> str:
    """Identify company from the PDF filename."""

    name = filename.lower()

    companies = {
        "nvidia": "NVIDIA",
        "alphabet": "Alphabet",
        "amazon": "Amazon",
        "apple": "Apple",
        "microsoft": "Microsoft",
        "walmart": "Walmart"
    }

    for key, company in companies.items():
        if key in name:
            return company

    return "Unknown"


# ==========================================
# CLEAN TEXT
# ==========================================

def clean_text(text: str) -> str:
    """Clean unnecessary whitespace."""

    if not text:
        return ""

    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ==========================================
# SPLIT TEXT INTO CHUNKS
# ==========================================

def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> list:
    """
    Split text into overlapping chunks.

    Prefer paragraph or word boundaries
    instead of cutting randomly.
    """

    text = clean_text(text)

    if not text:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size"
        )

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        # If this is not the last chunk,
        # find a better place to split.
        if end < len(text):

            # Prefer paragraph boundary
            boundary = text.rfind("\n", start, end)

            # Otherwise prefer word boundary
            if boundary <= start:
                boundary = text.rfind(" ", start, end)

            # Avoid making a very small chunk
            if boundary > start + chunk_size // 2:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        # Move forward while keeping overlap
        next_start = max(end - overlap, start + 1)

        # Avoid starting in the middle of a word
        while (
            next_start < end
            and text[next_start].isspace()
        ):
            next_start += 1

        start = next_start

    return chunks


# ==========================================
# CREATE CHUNKS FROM ONE DOCUMENT
# ==========================================

def process_document(json_path: Path) -> list:
    """Read one extracted document and create chunks."""

    logging.info(f"Chunking: {json_path.name}")

    with open(json_path, "r", encoding="utf-8") as file:
        document_data = json.load(file)

    document_name = document_data["document"]

    company = get_company_name(document_name)

    document_chunks = []

    for page_data in document_data["pages"]:

        page_number = page_data["page"]

        # ----------------------------------
        # 1. CHUNK NORMAL TEXT
        # ----------------------------------

        text = page_data.get("text", "")

        text_parts = split_text(text)

        for index, content in enumerate(text_parts, start=1):

            document_chunks.append({

                "chunk_id": (
                    f"{json_path.stem}_p{page_number}_text_{index}"
                ),

                "company": company,

                "document": document_name,

                "page": page_number,

                "content_type": "text",

                "table_id": None,

                "content": content,

                "char_count": len(content)

            })

        # ----------------------------------
        # 2. CHUNK FINANCIAL TABLES
        # ----------------------------------

        tables = page_data.get("tables", [])

        for table in tables:

            table_id = table["table_id"]

            content = clean_text(table["content"])

            if not content:
                continue

            # Keep each table together to preserve
            # its headers and row relationships.
            document_chunks.append({

                "chunk_id": (
                    f"{json_path.stem}_p{page_number}_table_{table_id}"
                ),

                "company": company,

                "document": document_name,

                "page": page_number,

                "content_type": "table",

                "table_id": table_id,

                "content": content,

                "char_count": len(content)

            })

    logging.info(
        f"  Created {len(document_chunks)} chunks"
    )

    return document_chunks


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    if not INPUT_DIR.exists():

        logging.error(
            f"Input folder not found: {INPUT_DIR}"
        )

        return

    json_files = sorted(INPUT_DIR.glob("*.json"))

    if not json_files:

        logging.warning("No extracted JSON files found.")

        return

    logging.info("=" * 50)
    logging.info(f"Found {len(json_files)} extracted documents")
    logging.info("=" * 50)

    all_chunks = []

    successful = 0
    failed = 0

    for json_path in json_files:

        try:

            chunks = process_document(json_path)

            all_chunks.extend(chunks)

            successful += 1

        except Exception as error:

            logging.exception(
                f"Failed to process {json_path.name}: {error}"
            )

            failed += 1

    # ----------------------------------
    # SAVE ALL CHUNKS
    # ----------------------------------

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    # ----------------------------------
    # SUMMARY
    # ----------------------------------

    text_count = sum(
        1 for chunk in all_chunks
        if chunk["content_type"] == "text"
    )

    table_count = sum(
        1 for chunk in all_chunks
        if chunk["content_type"] == "table"
    )

    logging.info("=" * 50)
    logging.info("CHUNKING COMPLETED")
    logging.info(f"Documents successful: {successful}")
    logging.info(f"Documents failed: {failed}")
    logging.info(f"Total chunks: {len(all_chunks)}")
    logging.info(f"Text chunks: {text_count}")
    logging.info(f"Table chunks: {table_count}")
    logging.info(f"Output: {OUTPUT_FILE}")
    logging.info("=" * 50)


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
