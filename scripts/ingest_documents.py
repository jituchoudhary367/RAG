"""
ingest_documents.py — CLI script to ingest a folder of documents into ORION RAG.

Usage:
    python scripts/ingest_documents.py --source-dir ./data --workspace "HR & Policies"
    python scripts/ingest_documents.py --file ./policy.pdf --workspace "IT Policies"
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.logging import configure_logging, get_logger
from config.settings import get_settings
from config.constants import SUPPORTED_FILE_EXTENSIONS

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ORION RAG — Document Ingestion")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source-dir", type=str, help="Directory of documents to ingest")
    group.add_argument("--file", type=str, help="Single file to ingest")
    parser.add_argument("--workspace", type=str, default="default", help="Target workspace")
    parser.add_argument("--recursive", action="store_true", default=True)
    parser.add_argument("--dry-run", action="store_true", help="List files without ingesting")
    return parser.parse_args()


def collect_files(source_dir: str, recursive: bool) -> list[Path]:
    """Collect all supported files from the source directory."""
    base = Path(source_dir)
    if not base.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    pattern = "**/*" if recursive else "*"
    files = [
        f for f in base.glob(pattern)
        if f.is_file() and f.suffix.lower() in SUPPORTED_FILE_EXTENSIONS
    ]
    return sorted(files)


def route_loader(file_path: Path):
    """Return the appropriate loader for the given file extension."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        from ingestion.loaders.pdf_loader import PDFLoader
        return PDFLoader()
    if suffix in (".docx", ".doc"):
        from ingestion.loaders.docx_loader import DocxLoader
        return DocxLoader()
    if suffix in (".html", ".htm"):
        from ingestion.loaders.html_loader import HTMLLoader
        return HTMLLoader()
    if suffix in (".md", ".mdx"):
        from ingestion.loaders.markdown_loader import MarkdownLoader
        return MarkdownLoader()
    if suffix == ".eml":
        from ingestion.loaders.email_loader import EmailLoader
        return EmailLoader()
    return None


async def ingest_file(file_path: Path, workspace: str) -> bool:
    """Ingest a single file and return success status."""
    loader = route_loader(file_path)
    if not loader:
        logger.warning("no_loader", file=str(file_path))
        return False

    try:
        doc = loader.load(file_path, metadata={"workspace": workspace})
        logger.info("document_loaded",
                    title=doc.metadata.title,
                    doc_type=doc.doc_type,
                    chars=len(doc.raw_text))
        # TODO: pass to indexing pipeline
        # await indexer.index(doc)
        return True
    except Exception as e:
        logger.error("ingestion_failed", file=str(file_path), error=str(e))
        return False


async def main() -> None:
    args = parse_args()

    if args.file:
        files = [Path(args.file)]
    else:
        files = collect_files(args.source_dir, args.recursive)

    logger.info("ingestion_start", total_files=len(files), workspace=args.workspace)

    if args.dry_run:
        for f in files:
            print(f"  [dry-run] {f}")
        return

    success, failed = 0, 0
    for file_path in files:
        ok = await ingest_file(file_path, args.workspace)
        if ok:
            success += 1
        else:
            failed += 1

    logger.info("ingestion_complete", success=success, failed=failed)
    print(f"\n✓ Ingestion complete: {success} succeeded, {failed} failed")


if __name__ == "__main__":
    asyncio.run(main())
