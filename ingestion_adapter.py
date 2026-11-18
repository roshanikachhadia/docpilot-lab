"""Ingestion adapter for Recipe R18 - digital PDF vs receipt-image boundary.

SOURCE
    Recipe R18 ("Digital PDF versus receipt-image ingestion") code, saved as
    ingestion_adapter.py as the recipe instructs. Beginner notes added below
    in comments; behavior matches the recipe exactly.

WHAT IT DOES (and what it deliberately does NOT do)
    - image + --transcript : uses your manual UTF-8 transcription
      (method "human_manual_transcription", ocr_performed=false).
      This is NOT OCR - no OCR engine ever runs here.
    - image alone         : text stays null, status needs_ocr_or_manual_review.
      It never invents a document from a picture.
    - .pdf                : reads the PDF text layer with pypdf (if installed)
      and records page-by-page text candidates, or an explicit review route.
    - anything else       : ValueError - no guessing, no renaming tricks.

    The returned text is a CANDIDATE for review. It is fed to the learner
    parser (ingest.py), never straight to an action tool.
"""
import argparse
import hashlib
import json
from pathlib import Path

# Small-lab safety limits (from the recipe): regular files only, and only
# within these sizes. These are workload limits, NOT a security sandbox.
MAX_SOURCE_BYTES = 5 * 1024 * 1024
MAX_TRANSCRIPT_BYTES = 100_000


def read_selected_file(path: Path, limit: int) -> Path:
    """Resolve a real file and reject missing/oversized/non-file inputs."""
    selected = path.resolve(strict=True)
    if not selected.is_file() or selected.stat().st_size > limit:
        raise ValueError("Select a regular file within this small lab's size limit.")
    return selected


def ingest(source: Path, transcript: Path | None = None) -> dict:
    """Return a provenance-carrying record for one small local source file.

    Every record keeps source_name + source_sha256 + method + page number so
    downstream values can always point back to their real source.
    ocr_performed is always False: this adapter performs no OCR.
    """
    source = read_selected_file(source, MAX_SOURCE_BYTES)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    record = {"source_name": source.name, "source_sha256": source_hash,
              "ocr_performed": False, "pages": []}
    suffix = source.suffix.lower()

    if suffix == ".pdf":
        # Digital-PDF lane: needs pypdf (optional dependency, not installed
        # in this lab environment - see evidence/day02/01-input-inventory.txt).
        if transcript is not None:
            raise ValueError("This tiny PDF lane does not accept a transcript argument.")
        from pypdf import PdfReader
        reader = PdfReader(str(source))
        if reader.is_encrypted:
            return {**record, "status": "encrypted_pdf_needs_review"}
        if len(reader.pages) > 5:
            raise ValueError("Use a trusted PDF with at most five pages for this lab.")
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            usable = bool(text.strip())
            record["pages"].append({
                "page": number, "text": text if usable else None,
                "method": "pdf_text_layer",
                "status": "text_candidate" if usable else "needs_ocr_or_manual_review",
            })
    elif suffix in {".png", ".jpg", ".jpeg"}:
        if transcript is None:
            # Image with no transcription: no OCR engine here, so the only
            # honest route is review - never an empty "real" document.
            record["pages"].append({
                "page": 1, "text": None, "method": "image_only",
                "status": "needs_ocr_or_manual_review",
            })
        else:
            transcript = read_selected_file(transcript, MAX_TRANSCRIPT_BYTES)
            if transcript.suffix.lower() != ".txt":
                raise ValueError("Manual transcription must be a UTF-8 .txt file.")
            text = transcript.read_text(encoding="utf-8")
            record["pages"].append({
                "page": 1, "text": text if text.strip() else None,
                "method": "human_manual_transcription",
                "transcript_sha256": hashlib.sha256(transcript.read_bytes()).hexdigest(),
                "status": "needs_source_review",
            })
    else:
        raise ValueError("Supported lab source types: PDF, PNG, JPG, JPEG.")

    record["status"] = "candidate_text_requires_review"
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local teaching adapter; not an OCR engine.")
    parser.add_argument("source", type=Path, help="Existing selected image or trusted small PDF")
    parser.add_argument("--transcript", type=Path, help="Existing manual UTF-8 text for an image")
    args = parser.parse_args()
    print(json.dumps(ingest(args.source, args.transcript), ensure_ascii=False, indent=2))
