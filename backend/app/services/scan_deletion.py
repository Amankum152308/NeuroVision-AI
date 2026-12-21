from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

from .database import (
    delete_scan_record,
    file_referenced_by_other_scan,
    get_inference,
    get_scan,
    get_scan_file_path,
)


_UPLOAD_SUFFIXES = (".nii.gz", ".nii", ".dcm", ".zip")
_ARTIFACT_SUFFIXES = (
    ".nii.gz",
    ".nii",
    ".json",
    ".pdf",
    ".png",
    ".obj",
    ".stl",
    ".ply",
    ".gltf",
    ".glb",
)


class ScanDeletionError(Exception):
    status_code = 500


class ScanNotFoundError(ScanDeletionError):
    status_code = 404


class ScanDeletionConflict(ScanDeletionError):
    status_code = 409


class UnsafeScanStorage(ScanDeletionError):
    status_code = 409


def delete_scan_files_and_record(
    database_path: Path,
    uploads_dir: Path,
    predictions_dir: Path,
    scan_id: str,
    protected_paths: tuple[Path, ...] = (),
) -> dict[str, Any]:
    scan = get_scan(database_path, scan_id)
    if scan is None:
        raise ScanNotFoundError("Scan not found.")

    owned_paths: dict[Path, Path] = {}
    source_value = get_scan_file_path(database_path, scan_id)
    if source_value:
        source_path = _validate_owned_path(
            source_value,
            uploads_dir,
            scan_id,
            allowed_suffixes=_UPLOAD_SUFFIXES,
            exact_scan_filename=True,
        )
        owned_paths[source_path] = source_path

    inference = get_inference(database_path, scan_id)
    if inference:
        mask_path = _validate_owned_path(
            inference["mask_path"],
            predictions_dir,
            scan_id,
            allowed_suffixes=_ARTIFACT_SUFFIXES,
            exact_scan_filename=False,
        )
        owned_paths[mask_path] = mask_path

    predictions_root = predictions_dir.resolve()
    if predictions_root.is_dir():
        for candidate in predictions_root.glob(f"{scan_id}_*"):
            if candidate.suffix.lower() not in {".nii", ".gz", ".json", ".pdf", ".png", ".obj", ".stl", ".ply", ".gltf", ".glb"}:
                continue
            artifact_path = _validate_owned_path(
                str(candidate),
                predictions_root,
                scan_id,
                allowed_suffixes=_ARTIFACT_SUFFIXES,
                exact_scan_filename=False,
            )
            owned_paths[artifact_path] = artifact_path

    protected_files = {path.resolve() for path in protected_paths}
    for file_path in owned_paths:
        if file_path in protected_files:
            raise UnsafeScanStorage("A protected model or training artifact was preserved.")
        if file_referenced_by_other_scan(database_path, scan_id, file_path):
            raise UnsafeScanStorage("A scan artifact is still referenced by another scan and was preserved.")

    staged: list[tuple[Path, Path]] = []
    missing_files = 0
    try:
        for file_path in owned_paths.values():
            if file_path.is_symlink():
                raise UnsafeScanStorage("A scan artifact is a symbolic link and was preserved.")
            if not file_path.exists():
                missing_files += 1
                continue
            if not file_path.is_file():
                raise UnsafeScanStorage("A scan artifact is not a regular file and was preserved.")
            quarantine_path = file_path.with_name(
                f".{file_path.name}.{uuid.uuid4().hex}.delete-pending"
            )
            os.replace(file_path, quarantine_path)
            staged.append((file_path, quarantine_path))

        if not delete_scan_record(database_path, scan_id):
            raise ScanNotFoundError("Scan record changed before deletion; no scan data was removed.")
    except Exception:
        restoration_failed = False
        for original_path, quarantine_path in reversed(staged):
            try:
                if quarantine_path.exists() and not original_path.exists():
                    os.replace(quarantine_path, original_path)
            except OSError:
                restoration_failed = True
        if restoration_failed:
            raise ScanDeletionError(
                "Deletion failed and one or more files could not be restored; check local storage."
            )
        raise

    cleanup_warnings = []
    for _, quarantine_path in staged:
        try:
            quarantine_path.unlink()
        except FileNotFoundError:
            continue
        except OSError:
            cleanup_warnings.append(quarantine_path.name)

    return {
        "scan_id": scan_id,
        "deleted": True,
        "removed_files": len(staged),
        "missing_files": missing_files,
        "cleanup_warnings": cleanup_warnings,
    }


def _validate_owned_path(
    stored_path: str,
    allowed_root: Path,
    scan_id: str,
    *,
    allowed_suffixes: tuple[str, ...],
    exact_scan_filename: bool,
) -> Path:
    path = Path(stored_path)
    if not path.is_absolute():
        raise UnsafeScanStorage("A scan artifact has an unexpected storage path and was preserved.")
    try:
        root = allowed_root.resolve()
        resolved = path.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise UnsafeScanStorage("A scan artifact path could not be validated and was preserved.") from exc

    if resolved.parent != root or path.is_symlink():
        raise UnsafeScanStorage("A scan artifact is outside its dedicated storage location and was preserved.")

    name = resolved.name.casefold()
    suffix = next((value for value in allowed_suffixes if name.endswith(value)), None)
    if suffix is None:
        raise UnsafeScanStorage("A scan artifact has an unsupported filename and was preserved.")
    if exact_scan_filename:
        if name != f"{scan_id}{suffix}".casefold():
            raise UnsafeScanStorage("The original scan filename does not match its scan ID and was preserved.")
    elif not name.startswith(f"{scan_id}_".casefold()):
        raise UnsafeScanStorage("A derived file does not match its scan ID and was preserved.")
    return resolved
