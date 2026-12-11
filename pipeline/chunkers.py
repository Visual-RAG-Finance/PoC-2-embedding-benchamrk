"""
Stage 1: Swappable Chunking Strategies

Competitors:
  - fixed_v1       : 1000-char sliding window, 150 overlap, no header, raw whole tables
  - recursive_500t : ~500-token (~2000-char) recursive split, 15% overlap, contextual header,
                     junk-table filter (<60 chars), row-split oversized tables (>2400 chars)
  - semantic       : Sentence-similarity semantic chunking (splits on cosine similarity drop)
  - page_level     : 1 full PDF page = 1 chunk (with contextual header)
"""

import json
import re
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
EXTRACTED_DIR = PROJECT_DIR / "data" / "extracted"
CACHE_DIR = PROJECT_DIR / "data" / "cache"


def get_company_name(filename: str) -> str:
    name = filename.lower()
    mapping = {
        "2025032701037": "BeiGene",
        "2024-annual-comprehensive-financial-report": "City of El Paso Employees Retirement Trust",
        "annual-audit-report-2023-2024": "Management and Development Foundation (MDF)",
        "fy24_q4_consolidated_financial_statements": "Apple",
        "msci 2024 annual report": "MSCI",
        "msc_general_investor_presentation": "MSC Industrial Direct",
        "p1648071cc8a050af18c651fbf05a712e93": "Rwanda PFM Reform Project",
        # Legacy dataset fallbacks
        "nvidia": "NVIDIA",
        "alphabet": "Alphabet",
        "amazon": "Amazon",
        "apple": "Apple",
        "microsoft": "Microsoft",
        "walmart": "Walmart",
    }
    for key, company in mapping.items():
        if key in name:
            return company
    return Path(filename).stem


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def make_header(company: str, document: str, page: int, content_type: str) -> str:
    return f"[Company: {company} | Document: {document} | Page: {page} | Type: {content_type}]\n"


# ==========================================
# 1. FIXED_V1 (ORIGINAL BASELINE)
# ==========================================

def _split_fixed(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind("\n", start, end)
            if boundary <= start:
                boundary = text.rfind(" ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        while next_start < end and text[next_start].isspace():
            next_start += 1
        start = next_start
    return chunks


def chunk_fixed_v1(doc_data: dict, stem: str) -> list[dict]:
    doc_name = doc_data["document"]
    company = get_company_name(doc_name)
    out = []
    for page_data in doc_data["pages"]:
        page = page_data["page"]
        for i, part in enumerate(_split_fixed(page_data.get("text", "")), start=1):
            out.append({
                "chunk_id": f"{stem}_p{page}_text_{i}",
                "company": company,
                "document": doc_name,
                "page": page,
                "content_type": "text",
                "content": part,
                "char_count": len(part),
            })
        for tbl in page_data.get("tables", []):
            content = clean_text(tbl["content"])
            if not content:
                continue
            out.append({
                "chunk_id": f"{stem}_p{page}_table_{tbl['table_id']}",
                "company": company,
                "document": doc_name,
                "page": page,
                "content_type": "table",
                "content": content,
                "char_count": len(content),
            })
    return out


# ==========================================
# 2. RECURSIVE_500T (TARGET PRODUCTION-STYLE)
# ==========================================

def _split_recursive(
    text: str,
    chunk_size: int = 2000,
    overlap: int = 300,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " "),
) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # Pick the highest-priority separator present in text
    sep = ""
    for candidate in separators:
        if candidate in text:
            sep = candidate
            break

    units = text.split(sep) if sep else [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    pieces: list[str] = []
    current = ""

    for unit in units:
        piece = unit if not current else current + sep + unit
        if len(piece) <= chunk_size:
            current = piece
        else:
            if current:
                pieces.append(current.strip())
            if len(unit) > chunk_size and sep:
                next_seps = separators[separators.index(sep) + 1 :]
                pieces.extend(_split_recursive(unit, chunk_size, overlap, next_seps))
                current = ""
            else:
                # Carry tail overlap from previous chunk when starting fresh
                tail = current[-overlap:].strip() if (current and overlap > 0) else ""
                current = (tail + " " + unit).strip() if tail and len(tail) + len(unit) + 1 <= chunk_size else unit

    if current.strip():
        pieces.append(current.strip())
    return [p for p in pieces if p]


def _split_markdown_table(table_md: str, max_chars: int = 2400) -> list[str]:
    """Filter junk tables (<60 chars or <2 data rows) and split oversized tables repeating headers."""
    cleaned = clean_text(table_md)
    if len(cleaned) < 60:
        return []

    lines = [ln for ln in cleaned.splitlines() if ln.strip()]
    if len(lines) < 3:
        return []

    header_block = "\n".join(lines[:2])
    data_rows = lines[2:]
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks, current_rows = [], []
    current_len = len(header_block)
    for row in data_rows:
        if current_rows and current_len + len(row) + 1 > max_chars:
            chunks.append(header_block + "\n" + "\n".join(current_rows))
            current_rows = [row]
            current_len = len(header_block) + len(row) + 1
        else:
            current_rows.append(row)
            current_len += len(row) + 1
    if current_rows:
        chunks.append(header_block + "\n" + "\n".join(current_rows))
    return chunks


def chunk_recursive_500t(doc_data: dict, stem: str) -> list[dict]:
    doc_name = doc_data["document"]
    company = get_company_name(doc_name)
    out = []
    for page_data in doc_data["pages"]:
        page = page_data["page"]
        text_hdr = make_header(company, doc_name, page, "text")
        for i, part in enumerate(_split_recursive(page_data.get("text", ""), 2000, 300), start=1):
            content = text_hdr + part
            out.append({
                "chunk_id": f"{stem}_p{page}_text_{i}",
                "company": company,
                "document": doc_name,
                "page": page,
                "content_type": "text",
                "content": content,
                "char_count": len(content),
            })

        tbl_hdr = make_header(company, doc_name, page, "table")
        for tbl in page_data.get("tables", []):
            sub_tables = _split_markdown_table(tbl["content"], max_chars=2400)
            for j, sub in enumerate(sub_tables, start=1):
                content = tbl_hdr + sub
                out.append({
                    "chunk_id": f"{stem}_p{page}_table_{tbl['table_id']}_{j}",
                    "company": company,
                    "document": doc_name,
                    "page": page,
                    "content_type": "table",
                    "content": content,
                    "char_count": len(content),
                })
    return out


# ==========================================
# 3. SEMANTIC (SENTENCE-SIMILARITY SPLITTER)
# ==========================================

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_SEMANTIC_MODEL = None


def _get_semantic_model():
    global _SEMANTIC_MODEL
    if _SEMANTIC_MODEL is None:
        from sentence_transformers import SentenceTransformer
        _SEMANTIC_MODEL = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    return _SEMANTIC_MODEL


def _split_semantic(text: str, max_chars: int = 2200, sim_threshold: float = 0.65) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 2:
        return [text]

    model = _get_semantic_model()
    embs = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
    chunks, current = [], [sentences[0]]
    current_len = len(sentences[0])

    for i in range(1, len(sentences)):
        sim = float(np.dot(embs[i - 1], embs[i]))
        sent = sentences[i]
        if (sim < sim_threshold and current_len >= 300) or (current_len + len(sent) > max_chars):
            chunks.append(" ".join(current))
            current = [sent]
            current_len = len(sent)
        else:
            current.append(sent)
            current_len += len(sent) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_semantic(doc_data: dict, stem: str) -> list[dict]:
    doc_name = doc_data["document"]
    company = get_company_name(doc_name)
    out = []
    for page_data in doc_data["pages"]:
        page = page_data["page"]
        text_hdr = make_header(company, doc_name, page, "text")
        for i, part in enumerate(_split_semantic(page_data.get("text", "")), start=1):
            content = text_hdr + part
            out.append({
                "chunk_id": f"{stem}_p{page}_sem_{i}",
                "company": company,
                "document": doc_name,
                "page": page,
                "content_type": "text",
                "content": content,
                "char_count": len(content),
            })

        tbl_hdr = make_header(company, doc_name, page, "table")
        for tbl in page_data.get("tables", []):
            for j, sub in enumerate(_split_markdown_table(tbl["content"], max_chars=2400), start=1):
                content = tbl_hdr + sub
                out.append({
                    "chunk_id": f"{stem}_p{page}_table_{tbl['table_id']}_{j}",
                    "company": company,
                    "document": doc_name,
                    "page": page,
                    "content_type": "table",
                    "content": content,
                    "char_count": len(content),
                })
    return out


# ==========================================
# 4. PAGE_LEVEL (1 PAGE = 1 CHUNK)
# ==========================================

def chunk_page_level(doc_data: dict, stem: str) -> list[dict]:
    doc_name = doc_data["document"]
    company = get_company_name(doc_name)
    out = []
    for page_data in doc_data["pages"]:
        page = page_data["page"]
        body = clean_text(page_data.get("text", ""))
        if not body:
            continue
        content = make_header(company, doc_name, page, "page") + body
        out.append({
            "chunk_id": f"{stem}_p{page}_full",
            "company": company,
            "document": doc_name,
            "page": page,
            "content_type": "page",
            "content": content,
            "char_count": len(content),
        })
    return out


CHUNKER_REGISTRY = {
    "fixed_v1": chunk_fixed_v1,
    "recursive_500t": chunk_recursive_500t,
    "semantic": chunk_semantic,
    "page_level": chunk_page_level,
}


def load_or_build_chunks_with_meta(
    chunker_name: str,
    force_rebuild: bool = False,
    extracted_dir: Path | None = None,
    cache_dir: Path | None = None,
    pdf_dir: Path | None = None,
) -> tuple[list[dict], dict]:
    """
    Load corpus-verified cached chunks for chunker_name, or build from extracted JSONs.

    Caches are keyed and validated by a SHA-256 corpus fingerprint so a changed
    corpus can never silently reuse stale chunks.
    """
    from pipeline.provenance import compute_chunks_fingerprint, compute_corpus_fingerprint

    if chunker_name not in CHUNKER_REGISTRY:
        raise ValueError(f"Unknown chunker '{chunker_name}'. Choices: {list(CHUNKER_REGISTRY)}")

    active_extracted = extracted_dir or EXTRACTED_DIR
    active_cache = cache_dir or CACHE_DIR
    active_pdf = pdf_dir if pdf_dir is not None else (PROJECT_DIR / "data" / "raw_pdfs")

    corpus_fp, _ = compute_corpus_fingerprint(active_extracted, active_pdf)
    fp12 = corpus_fp[:12]

    active_cache.mkdir(parents=True, exist_ok=True)
    cache_file = active_cache / f"chunks_{chunker_name}__{fp12}.json"
    meta_file = active_cache / f"chunks_{chunker_name}__{fp12}.meta.json"

    if cache_file.exists() and meta_file.exists() and not force_rebuild:
        saved_meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if (
            saved_meta.get("corpus_fingerprint") == corpus_fp
            and saved_meta.get("chunker") == chunker_name
        ):
            chunks = json.loads(cache_file.read_text(encoding="utf-8"))
            if compute_chunks_fingerprint(chunks) == saved_meta.get("chunks_fingerprint"):
                return chunks, {
                    "cached": True,
                    "source": str(cache_file),
                    "corpus_fingerprint": corpus_fp,
                    "chunks_fingerprint": saved_meta["chunks_fingerprint"],
                    "n_chunks": len(chunks),
                }

    fn = CHUNKER_REGISTRY[chunker_name]
    all_chunks: list[dict] = []
    for json_path in sorted(active_extracted.glob("*.json")):
        doc_data = json.loads(json_path.read_text(encoding="utf-8"))
        all_chunks.extend(fn(doc_data, json_path.stem))

    chunks_fp = compute_chunks_fingerprint(all_chunks)
    meta_payload = {
        "chunker": chunker_name,
        "corpus_fingerprint": corpus_fp,
        "chunks_fingerprint": chunks_fp,
        "n_chunks": len(all_chunks),
        "source": str(cache_file),
    }
    cache_file.write_text(json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    meta_file.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return all_chunks, {
        "cached": False,
        "source": str(cache_file),
        "corpus_fingerprint": corpus_fp,
        "chunks_fingerprint": chunks_fp,
        "n_chunks": len(all_chunks),
    }


def load_or_build_chunks(
    chunker_name: str,
    force_rebuild: bool = False,
    extracted_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> list[dict]:
    """Load corpus-verified cached chunks for chunker_name, or build from extracted JSONs."""
    chunks, _ = load_or_build_chunks_with_meta(
        chunker_name,
        force_rebuild=force_rebuild,
        extracted_dir=extracted_dir,
        cache_dir=cache_dir,
    )
    return chunks
