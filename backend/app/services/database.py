from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


@contextmanager
def _connect(path: Path) -> Iterator[sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(path: Path) -> None:
    with _connect(path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                size_bytes INTEGER NOT NULL CHECK (size_bytes > 0),
                status TEXT NOT NULL,
                model_status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS inferences (
                scan_id TEXT PRIMARY KEY REFERENCES scans(id) ON DELETE CASCADE,
                mask_path TEXT NOT NULL,
                tumour_volume_mm3 REAL NOT NULL,
                model_version TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def save_scan(path: Path, scan: dict[str, Any], stored_path: str) -> None:
    with _connect(path) as connection:
        connection.execute(
            """
            INSERT INTO scans
                (id, filename, stored_path, size_bytes, status, model_status, created_at, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scan["id"],
                scan["filename"],
                stored_path,
                scan["size_bytes"],
                scan["status"],
                scan["model_status"],
                scan["created_at"],
                json.dumps(scan["metadata"], separators=(",", ":")),
            ),
        )


def _record(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "filename": row["filename"],
        "size_bytes": row["size_bytes"],
        "status": row["status"],
        "model_status": row["model_status"],
        "created_at": row["created_at"],
        "metadata": json.loads(row["metadata_json"]),
    }


def list_scans(path: Path) -> list[dict[str, Any]]:
    with _connect(path) as connection:
        rows = connection.execute(
            """
            SELECT s.id, s.filename, s.size_bytes, s.status, s.model_status, s.created_at,
                   s.metadata_json, i.tumour_volume_mm3, i.model_version
            FROM scans s LEFT JOIN inferences i ON i.scan_id = s.id
            ORDER BY s.created_at DESC, s.id DESC
            """
        ).fetchall()
    return [_record(row) | _inference_summary(row) for row in rows]


def get_scan(path: Path, scan_id: str) -> dict[str, Any] | None:
    with _connect(path) as connection:
        row = connection.execute(
            """
            SELECT s.id, s.filename, s.size_bytes, s.status, s.model_status, s.created_at,
                   s.metadata_json, i.tumour_volume_mm3, i.model_version
            FROM scans s LEFT JOIN inferences i ON i.scan_id = s.id
            WHERE s.id = ?
            """,
            (scan_id,),
        ).fetchone()
    return (_record(row) | _inference_summary(row)) if row else None


def _inference_summary(row: sqlite3.Row) -> dict[str, Any]:
    if row["tumour_volume_mm3"] is None:
        return {}
    return {
        "tumour_volume_mm3": row["tumour_volume_mm3"],
        "tumour_volume_ml": row["tumour_volume_mm3"] / 1000.0,
        "model_version": row["model_version"],
    }


def get_scan_file_path(path: Path, scan_id: str) -> str | None:
    with _connect(path) as connection:
        row = connection.execute("SELECT stored_path FROM scans WHERE id = ?", (scan_id,)).fetchone()
    return str(row["stored_path"]) if row else None


def file_referenced_by_other_scan(path: Path, scan_id: str, file_path: Path) -> bool:
    target = file_path.resolve()
    with _connect(path) as connection:
        rows = connection.execute(
            """
            SELECT stored_path AS file_path FROM scans WHERE id != ?
            UNION ALL
            SELECT mask_path AS file_path FROM inferences WHERE scan_id != ?
            """,
            (scan_id, scan_id),
        ).fetchall()
    for row in rows:
        try:
            if Path(row["file_path"]).resolve() == target:
                return True
        except (OSError, RuntimeError):
            continue
    return False


def delete_scan_record(path: Path, scan_id: str) -> bool:
    with _connect(path) as connection:
        connection.execute("DELETE FROM inferences WHERE scan_id = ?", (scan_id,))
        cursor = connection.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
        return cursor.rowcount == 1


def set_scan_status(path: Path, scan_id: str, status: str, model_status: str) -> None:
    with _connect(path) as connection:
        connection.execute(
            "UPDATE scans SET status = ?, model_status = ? WHERE id = ?",
            (status, model_status, scan_id),
        )


def save_inference(path: Path, scan_id: str, inference: dict[str, Any], created_at: str) -> None:
    with _connect(path) as connection:
        connection.execute(
            """
            INSERT INTO inferences (scan_id, mask_path, tumour_volume_mm3, model_version, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(scan_id) DO UPDATE SET
                mask_path = excluded.mask_path,
                tumour_volume_mm3 = excluded.tumour_volume_mm3,
                model_version = excluded.model_version,
                created_at = excluded.created_at
            """,
            (
                scan_id,
                inference["mask_path"],
                inference["tumour_volume_mm3"],
                inference["model_version"],
                created_at,
            ),
        )
        connection.execute(
            "UPDATE scans SET status = 'segmented', model_status = 'inference_completed' WHERE id = ?",
            (scan_id,),
        )


def get_inference(path: Path, scan_id: str) -> dict[str, Any] | None:
    with _connect(path) as connection:
        row = connection.execute(
            """
            SELECT mask_path, tumour_volume_mm3, model_version, created_at
            FROM inferences WHERE scan_id = ?
            """,
            (scan_id,),
        ).fetchone()
    if not row:
        return None
    return {
        "mask_path": row["mask_path"],
        "mask_filename": Path(row["mask_path"]).name,
        "tumour_volume_mm3": row["tumour_volume_mm3"],
        "tumour_volume_ml": row["tumour_volume_mm3"] / 1000.0,
        "model_version": row["model_version"],
        "created_at": row["created_at"],
        "segmentation_status": "completed",
    }
