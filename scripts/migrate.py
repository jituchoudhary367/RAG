"""
migrate.py — Run database schema migrations for the memory/session layer.

Usage:
    python scripts/migrate.py                  # Run all pending migrations
    python scripts/migrate.py --rollback       # Roll back one migration
    python scripts/migrate.py --status         # Show migration status
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.logging import configure_logging, get_logger
from config.settings import get_settings
from database.postgres import create_all_tables, engine

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ORION RAG — Database Migration")
    parser.add_argument("--rollback", action="store_true", help="Roll back the last migration")
    parser.add_argument("--status", action="store_true", help="Show migration status")
    return parser.parse_args()


async def run_migrations() -> None:
    """Create all ORM-defined tables in the target database."""
    logger.info("migration_start", database_url=settings.database_url[:40] + "...")
    try:
        await create_all_tables()
        logger.info("migration_complete")
        print("✓ Database migrations applied successfully.")
    except Exception as e:
        logger.error("migration_failed", error=str(e))
        print(f"✗ Migration failed: {e}")
        raise


async def show_status() -> None:
    """Print the current migration status."""
    print("Database:", settings.database_url[:40] + "...")
    print("Status:   migrations are managed via SQLAlchemy create_all()")
    print("          For Alembic-based migrations, integrate alembic here.")


async def main() -> None:
    args = parse_args()

    if args.status:
        await show_status()
    elif args.rollback:
        print("⚠ Rollback not implemented — use Alembic for full migration management.")
    else:
        await run_migrations()


if __name__ == "__main__":
    asyncio.run(main())
