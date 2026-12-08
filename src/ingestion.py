
import json
import logging
from pathlib import Path

import pdfplumber


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

PDF_DIR = PROJECT_DIR / "data" / "raw_pdfs"
OUTPUT_DIR = PROJECT_DIR / "data" / "extracted"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)


# ==========================================
# CLEAN EXTRACTED TEXT
# ==========================================

def clean_text(text: str) -> str:
    """Remove unnecessary whitespace from extracted text."""

    if not text:
        return ""

    lines = []

    for line in text.splitlines():
        line = " ".join(line.split())

        if line:
            lines.append(line)

    return "\n".join(lines)


# ==========================================
# CONVERT TABLE TO MARKDOWN
# ==========================================

def table_to_markdown(table: list) -> str:
    """Convert an extracted PDF table into Markdown format."""

    if not table:
        return ""

    cleaned_rows = []

    for row in table:

        cleaned_row = [
            str(cell).strip().replace("\n", " ")
            if cell is not None else ""
            for cell in row
        ]

        cleaned_rows.append(cleaned_row)

    # Determine maximum column count
    max_columns = max(len(row) for row in cleaned_rows)

    # Make all rows have equal columns
    for row in cleaned_rows:
        row.extend([""] * (max_columns - len(row)))

    # Create Markdown header
    header = cleaned_rows[0]

    markdown = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * max_columns) + " |"
    ]

    # Add remaining rows
    for row in cleaned_rows[1:]:
        markdown.append("| " + " | ".join(row) + " |")

    return "\n".join(markdown)


# ==========================================
# PROCESS ONE PDF
# ==========================================

def process_pdf(pdf_path: Path) -> dict:
    """
    Extract text and tables from every page
    using pdfplumber.
    """

    logging.info(f"Processing: {pdf_path.name}")

    pages_data = []

    try:

        with pdfplumber.open(pdf_path) as pdf:

            total_pages = len(pdf.pages)

            for page_index, page in enumerate(pdf.pages):

                page_number = page_index + 1

                # ----------------------------------
                # Extract normal text
                # ----------------------------------

                extracted_text = page.extract_text() or ""

                text = clean_text(extracted_text)

                # ----------------------------------
                # Extract tables
                # ----------------------------------

                tables = []

                extracted_tables = page.extract_tables()

                for table_index, table in enumerate(
                    extracted_tables,
                    start=1
                ):

                    markdown = table_to_markdown(table)

                    if markdown:

                        tables.append({
                            "table_id": table_index,
                            "content": markdown
                        })

                # ----------------------------------
                # Save page information
                # ----------------------------------

                pages_data.append({

                    "page": page_number,

                    "text": text,

                    "tables": tables

                })

                logging.info(
                    f"  Page {page_number}/{total_pages} extracted "
                    f"| Tables: {len(tables)} "
                    f"| Text characters: {len(text)}"
                )

        # ----------------------------------
        # Return document information
        # ----------------------------------

        result = {

            "document": pdf_path.name,

            "total_pages": total_pages,

            "pages": pages_data

        }

        return result

    except Exception as error:

        logging.exception(
            f"Failed to process {pdf_path.name}: {error}"
        )

        return None


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    # Check PDF folder
    if not PDF_DIR.exists():

        logging.error(
            f"PDF folder not found: {PDF_DIR}"
        )

        return

    # Find all PDF files
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))

    if not pdf_files:

        logging.warning("No PDF files found.")

        return

    logging.info("=" * 50)
    logging.info(f"Found {len(pdf_files)} PDF documents.")
    logging.info("=" * 50)

    successful = 0
    failed = 0

    # Process every PDF
    for pdf_path in pdf_files:

        result = process_pdf(pdf_path)

        if result is None:

            failed += 1

            continue

        # Create output JSON filename
        output_path = (
            OUTPUT_DIR / f"{pdf_path.stem}.json"
        )

        # Save extracted content
        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=4
            )

        successful += 1

        logging.info(
            f"Saved: {output_path.name}"
        )

    # --------------------------------------
    # Final summary
    # --------------------------------------

    logging.info("=" * 50)
    logging.info("PDF EXTRACTION COMPLETED")
    logging.info(f"Total PDFs: {len(pdf_files)}")
    logging.info(f"Successful: {successful}")
    logging.info(f"Failed: {failed}")
    logging.info(f"Output: {OUTPUT_DIR}")
    logging.info("=" * 50)


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
