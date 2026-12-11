"""
Run provenance and deterministic corpus fingerprinting utilities.

Ensures every benchmark run records verifiable inputs (git commit, CLI command,
package/model versions, PDF SHA-256 hashes & page counts, question-file SHA-256,
and cache hit/miss status) and prevents caches from silently reusing artifacts
from a different corpus.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pdfplumber",
    "psutil",
    "rank-bm25",
    "requests",
    "sentence-transformers",
    "sqlite-vec",
    "torch",
    "transformers",
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _count_pdf_pages(pdf_path: Path) -> tuple[int | None, str | None]:
    """Return (page_count, method) using available local PDF library, else (None, reason)."""
    try:
        import pdfplumber

        with pdfplumber.open(pdf_path) as pdf:
            return len(pdf.pages), "pdfplumber"
    except ImportError:
        pass
    except Exception as exc:
        return None, f"pdfplumber_error:{type(exc).__name__}"

    try:
        import fitz  # PyMuPDF

        with fitz.open(pdf_path) as doc:
            return len(doc), "pymupdf"
    except ImportError:
        pass
    except Exception as exc:
        return None, f"pymupdf_error:{type(exc).__name__}"

    return None, "no_pdf_library_installed"


def collect_pdf_provenance(pdf_dir: Path) -> dict[str, Any]:
    """Hash all PDFs in pdf_dir and record their page counts when readable."""
    pdf_files = sorted(pdf_dir.glob("*.pdf")) if pdf_dir.exists() else []
    if not pdf_files:
        return {
            "status": "raw_pdfs_missing",
            "pdf_dir": str(pdf_dir),
            "count": 0,
            "total_pages": None,
            "files": [],
        }

    records: list[dict[str, Any]] = []
    total_pages = 0
    all_pages_known = True
    for pdf_path in pdf_files:
        page_count, method = _count_pdf_pages(pdf_path)
        if page_count is None:
            all_pages_known = False
        else:
            total_pages += page_count
        records.append({
            "filename": pdf_path.name,
            "sha256": sha256_file(pdf_path),
            "bytes": pdf_path.stat().st_size,
            "page_count": page_count,
            "page_count_method": method,
        })

    return {
        "status": "verified" if all_pages_known else "hashed_pages_unverified",
        "pdf_dir": str(pdf_dir),
        "count": len(records),
        "total_pages": total_pages if all_pages_known else None,
        "files": records,
    }


def collect_extracted_provenance(extracted_dir: Path) -> dict[str, Any]:
    """Hash all extracted JSON documents and count pages/non-empty pages."""
    json_files = sorted(extracted_dir.glob("*.json")) if extracted_dir.exists() else []
    records: list[dict[str, Any]] = []
    total_pages = 0
    total_non_empty_pages = 0

    for json_path in json_files:
        file_hash = sha256_file(json_path)
        data = json.loads(json_path.read_text(encoding="utf-8"))
        pages = data.get("pages", [])
        n_pages = len(pages)
        n_non_empty = sum(
            1
            for p in pages
            if (p.get("text") or "").strip() or any(t for t in p.get("tables", []))
        )
        total_pages += n_pages
        total_non_empty_pages += n_non_empty
        records.append({
            "filename": json_path.name,
            "document": data.get("document", json_path.stem),
            "sha256": file_hash,
            "bytes": json_path.stat().st_size,
            "page_count": n_pages,
            "non_empty_pages": n_non_empty,
            "source_pdf_sha256": data.get("source_pdf_sha256"),
        })

    return {
        "extracted_dir": str(extracted_dir),
        "count": len(records),
        "total_pages": total_pages,
        "total_non_empty_pages": total_non_empty_pages,
        "files": records,
    }


def compute_corpus_fingerprint(
    extracted_dir: Path,
    pdf_dir: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """
    Compute a deterministic SHA-256 fingerprint over the active corpus.

    Changes to any extracted JSON (or raw PDF, when present) change the
    fingerprint and automatically invalidate downstream chunk/embedding/store caches.
    """
    extracted_prov = collect_extracted_provenance(extracted_dir)
    pdf_prov = collect_pdf_provenance(pdf_dir) if pdf_dir is not None else None

    canonical_payload: dict[str, Any] = {
        "extracted": [
            {"filename": f["filename"], "sha256": f["sha256"]}
            for f in extracted_prov["files"]
        ],
    }
    if pdf_prov and pdf_prov["files"]:
        canonical_payload["raw_pdfs"] = [
            {"filename": f["filename"], "sha256": f["sha256"]}
            for f in pdf_prov["files"]
        ]

    fingerprint = sha256_bytes(
        json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    return fingerprint, {
        "corpus_fingerprint": fingerprint,
        "extracted": extracted_prov,
        "raw_pdfs": pdf_prov,
    }


def compute_chunks_fingerprint(chunks: list[dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 fingerprint over chunk IDs and contents."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(str(chunk.get("chunk_id", "")).encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(chunk.get("content", "")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def collect_questions_provenance(queries_file: Path) -> dict[str, Any]:
    """Hash the benchmark question file and count answerable vs. OOS queries."""
    queries = json.loads(queries_file.read_text(encoding="utf-8"))
    answerable = sum(
        1
        for q in queries
        if q.get("expected_page_ids") or (q.get("expected_document") and q.get("expected_pages"))
    )
    return {
        "path": str(queries_file),
        "filename": queries_file.name,
        "sha256": sha256_file(queries_file),
        "total_questions": len(queries),
        "answerable_count": answerable,
        "unanswerable_count": len(queries) - answerable,
    }


def collect_git_provenance(repo_dir: Path) -> dict[str, Any]:
    """Capture current git commit, branch, and working-tree dirty state."""
    def _run_git(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
        return None

    commit = _run_git("rev-parse", "HEAD")
    short_commit = _run_git("rev-parse", "--short", "HEAD")
    branch = _run_git("rev-parse", "--abbrev-ref", "HEAD")
    status = _run_git("status", "--porcelain")
    return {
        "commit": commit,
        "short_commit": short_commit,
        "branch": branch,
        "dirty": bool(status) if status is not None else None,
    }


def collect_package_versions(
    packages: tuple[str, ...] = DEFAULT_TRACKED_PACKAGES,
) -> dict[str, str | None]:
    """Return installed versions for tracked Python packages."""
    versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def collect_run_provenance(
    repo_dir: Path,
    extracted_dir: Path,
    pdf_dir: Path,
    queries_file: Path,
    models: dict[str, Any],
    cache_status: dict[str, Any],
    command: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble full run provenance metadata for a reproducible benchmark output."""
    corpus_fp, corpus_details = compute_corpus_fingerprint(extracted_dir, pdf_dir)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": collect_git_provenance(repo_dir),
        "command": command if command is not None else list(sys.argv),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": collect_package_versions(),
        "models": models,
        "corpus_fingerprint": corpus_fp,
        "corpus": corpus_details,
        "questions": collect_questions_provenance(queries_file),
        "cache_status": cache_status,
    }
