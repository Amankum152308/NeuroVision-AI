from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import pydicom
from pydicom.tag import Tag
from pydicom.uid import UID


SEGMENTATION_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.66.4"
RT_STRUCTURE_SET_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.481.3"
MRI_IMAGE_STORAGE_UIDS = {
    "1.2.840.10008.5.1.4.1.1.4",
    "1.2.840.10008.5.1.4.1.1.4.1",
    "1.2.840.10008.5.1.4.1.1.4.3",
    "1.2.840.10008.5.1.4.1.1.4.4",
}
SEG_REFERENCED_SERIES_TAG = Tag(0x00081115)
REFERENCED_SOP_INSTANCE_TAG = Tag(0x00081155)
SOURCE_IMAGE_SEQUENCE_TAG = Tag(0x00082112)
RT_REFERENCED_SERIES_TAG = Tag(0x30060014)
CONTOUR_IMAGE_SEQUENCE_TAG = Tag(0x30060016)


def _stable_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:20]


def _safe_uid(value: Any) -> str | None:
    if value is None:
        return None
    result = str(value).strip()
    if not result:
        return None
    return result


def _uid_is_valid(value: str | None) -> bool:
    if not value:
        return False
    try:
        return bool(UID(value).is_valid)
    except (ValueError, TypeError):
        return False


def _case_folder(root: Path, path: Path) -> str:
    parts = path.relative_to(root).parts
    case_label = parts[0] if len(parts) > 1 else "ROOT_LEVEL_FILES"
    return _stable_id(f"case:{case_label}")


def _references(dataset: pydicom.dataset.Dataset) -> tuple[set[str], set[str]]:
    series_uids: set[str] = set()
    sop_instance_uids: set[str] = set()

    def visit(current: pydicom.dataset.Dataset, in_source_reference: bool = False) -> None:
        for element in current:
            if element.tag in (SEG_REFERENCED_SERIES_TAG, RT_REFERENCED_SERIES_TAG) and element.VR == "SQ":
                for series_item in element.value:
                    series_uid = _safe_uid(series_item.get("SeriesInstanceUID"))
                    if series_uid:
                        series_uids.add(series_uid)
                    visit(series_item, True)
            elif element.tag == REFERENCED_SOP_INSTANCE_TAG:
                referenced_uid = _safe_uid(element.value)
                if referenced_uid and in_source_reference:
                    sop_instance_uids.add(referenced_uid)
            elif element.tag == SOURCE_IMAGE_SEQUENCE_TAG and element.VR == "SQ":
                for source_item in element.value:
                    referenced_uid = _safe_uid(source_item.get("ReferencedSOPInstanceUID"))
                    if referenced_uid:
                        sop_instance_uids.add(referenced_uid)
                    visit(source_item, True)
            elif element.tag == CONTOUR_IMAGE_SEQUENCE_TAG and element.VR == "SQ":
                for source_item in element.value:
                    referenced_uid = _safe_uid(source_item.get("ReferencedSOPInstanceUID"))
                    if referenced_uid:
                        sop_instance_uids.add(referenced_uid)
                    visit(source_item, True)
            elif element.VR == "SQ":
                for child in element.value:
                    visit(child, in_source_reference)

    visit(dataset)
    return series_uids, sop_instance_uids


def _file_id(root: Path, path: Path) -> str:
    return _stable_id(path.relative_to(root).as_posix())


def audit_dataset(root: Path) -> dict[str, Any]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")

    dicom_paths = sorted(
        (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".dcm"),
        key=lambda path: path.as_posix().casefold(),
    )
    records: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    modality_counts: Counter[str] = Counter()
    sop_counts: Counter[str] = Counter()
    invalid_counts: Counter[str] = Counter()

    for index, path in enumerate(dicom_paths, start=1):
        file_id = _file_id(root, path)
        case_folder = _case_folder(root, path)
        try:
            dataset = pydicom.dcmread(
                str(path),
                stop_before_pixels=True,
                force=False,
                defer_size="1 KB",
            )
        except Exception as exc:
            category = "unreadable_dicom"
            errors.append({
                "file_id": file_id,
                "case_folder": case_folder,
                "category": category,
                "error_type": type(exc).__name__,
            })
            invalid_counts[category] += 1
            continue

        modality = str(getattr(dataset, "Modality", "") or "UNKNOWN").strip().upper()
        sop_class_uid = _safe_uid(getattr(dataset, "SOPClassUID", None))
        sop_instance_uid = _safe_uid(getattr(dataset, "SOPInstanceUID", None))
        study_uid = _safe_uid(getattr(dataset, "StudyInstanceUID", None))
        series_uid = _safe_uid(getattr(dataset, "SeriesInstanceUID", None))
        patient_id = str(getattr(dataset, "PatientID", "") or "").strip()
        patient_group_id = _stable_id(f"patient:{patient_id}") if patient_id else _stable_id(f"case:{case_folder}")
        is_segmentation = sop_class_uid == SEGMENTATION_STORAGE_UID or modality == "SEG"
        is_rt_structure_set = sop_class_uid == RT_STRUCTURE_SET_STORAGE_UID or modality == "RTSTRUCT"
        is_mri_image = modality == "MR" and sop_class_uid in MRI_IMAGE_STORAGE_UIDS and not is_segmentation

        missing_fields = []
        invalid_fields = []
        for field, value in (
            ("Modality", modality if modality != "UNKNOWN" else None),
            ("SOPClassUID", sop_class_uid),
            ("SOPInstanceUID", sop_instance_uid),
            ("StudyInstanceUID", study_uid),
            ("SeriesInstanceUID", series_uid),
        ):
            if value is None:
                missing_fields.append(field)
            elif field.endswith("UID") and not _uid_is_valid(value):
                invalid_fields.append(field)

        media_storage_class = _safe_uid(getattr(getattr(dataset, "file_meta", None), "MediaStorageSOPClassUID", None))
        media_storage_instance = _safe_uid(getattr(getattr(dataset, "file_meta", None), "MediaStorageSOPInstanceUID", None))
        if media_storage_class and sop_class_uid and media_storage_class != sop_class_uid:
            invalid_fields.append("MediaStorageSOPClassUID_mismatch")
        if media_storage_instance and sop_instance_uid and media_storage_instance != sop_instance_uid:
            invalid_fields.append("MediaStorageSOPInstanceUID_mismatch")

        referenced_series_uids: set[str] = set()
        referenced_sop_instance_uids: set[str] = set()
        if is_segmentation or is_rt_structure_set:
            referenced_series_uids, referenced_sop_instance_uids = _references(dataset)

        sop_name = UID(sop_class_uid).name if _uid_is_valid(sop_class_uid) else "Unknown/Invalid SOP Class"
        modality_counts[modality] += 1
        sop_counts[sop_name] += 1
        if missing_fields or invalid_fields:
            categories = [
                *(f"missing_{field}" for field in missing_fields),
                *(f"invalid_{field}" for field in invalid_fields),
            ]
            for category in categories:
                invalid_counts[category] += 1
            errors.append({
                "file_id": file_id,
                "case_folder": case_folder,
                "category": "invalid_dicom_metadata",
                "fields": ", ".join(categories),
            })

        records.append({
            "file_id": file_id,
            "case_folder": case_folder,
            "patient_group_id": patient_group_id,
            "modality": modality,
            "sop_class_uid": sop_class_uid,
            "sop_class_name": sop_name,
            "sop_instance_uid": sop_instance_uid,
            "study_instance_uid": study_uid,
            "series_instance_uid": series_uid,
            "object_type": (
                "dicom_segmentation" if is_segmentation
                else "rt_structure_set" if is_rt_structure_set
                else "mri_image" if is_mri_image
                else "other"
            ),
            "missing_fields": missing_fields,
            "invalid_fields": invalid_fields,
            "referenced_series_instance_uids": sorted(referenced_series_uids),
            "referenced_sop_instance_uids": sorted(referenced_sop_instance_uids),
        })

        if index % 5000 == 0:
            print(f"Inspected {index:,}/{len(dicom_paths):,} DICOM headers.")

    image_series_records: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    all_instances: dict[str, list[dict[str, Any]]] = defaultdict(list)
    image_instances: dict[str, list[dict[str, Any]]] = defaultdict(list)
    segmentation_objects: list[dict[str, Any]] = []
    duplicate_sop_instances: Counter[str] = Counter()
    for record in records:
        if record["sop_instance_uid"]:
            duplicate_sop_instances[record["sop_instance_uid"]] += 1
            all_instances[record["sop_instance_uid"]].append(record)
        if record["object_type"] == "mri_image":
            key = (
                record["patient_group_id"],
                record["case_folder"],
                record["study_instance_uid"] or "",
                record["series_instance_uid"] or "",
            )
            group = image_series_records.setdefault(key, {
                "patient_group_id": record["patient_group_id"],
                "case_group_id": record["case_folder"],
                "study_instance_uid": record["study_instance_uid"],
                "series_instance_uid": record["series_instance_uid"],
                "sop_class_uid": record["sop_class_uid"],
                "sop_class_name": record["sop_class_name"],
                "instance_count": 0,
            })
            group["instance_count"] += 1
            if record["sop_instance_uid"]:
                image_instances[record["sop_instance_uid"]].append(record)
        elif record["object_type"] in ("dicom_segmentation", "rt_structure_set"):
            segmentation_objects.append(record)

    image_series_by_uid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for series in image_series_records.values():
        if series["series_instance_uid"]:
            image_series_by_uid[series["series_instance_uid"]].append(series)

    reference_counts: Counter[str] = Counter()
    segmentation_reference_results = []
    for segmentation in segmentation_objects:
        referenced_series = segmentation["referenced_series_instance_uids"]
        referenced_instances = segmentation["referenced_sop_instance_uids"]
        matched_series = sorted(uid for uid in referenced_series if uid in image_series_by_uid)
        missing_series = sorted(uid for uid in referenced_series if uid not in image_series_by_uid)
        matched_mri_instances = sorted(
            uid for uid in referenced_instances
            if uid in image_instances
        )
        missing_instances = sorted(uid for uid in referenced_instances if uid not in all_instances)
        non_mri_instances = sorted(
            uid for uid in referenced_instances
            if uid in all_instances and uid not in image_instances
        )
        same_patient_series = sorted(
            uid for uid in matched_series
            if any(
                source["patient_group_id"] == segmentation["patient_group_id"]
                and source["study_instance_uid"] == segmentation["study_instance_uid"]
                for source in image_series_by_uid[uid]
            )
        )
        status = "no_source_references"
        if referenced_series or referenced_instances:
            status = "matched_mri_source"
            if not matched_series and not matched_mri_instances:
                status = "unresolved_source_references"
            elif missing_series or missing_instances or non_mri_instances:
                status = "partially_resolved_source_references"
            elif not same_patient_series and matched_series:
                status = "source_patient_or_study_mismatch"

        reference_counts[status] += 1
        segmentation_reference_results.append({
            "segmentation_file_id": segmentation["file_id"],
            "case_folder": segmentation["case_folder"],
            "patient_group_id": segmentation["patient_group_id"],
            "study_instance_uid": segmentation["study_instance_uid"],
            "series_instance_uid": segmentation["series_instance_uid"],
            "sop_instance_uid": segmentation["sop_instance_uid"],
            "referenced_series_instance_uids": referenced_series,
            "matched_mri_series_instance_uids": matched_series,
            "missing_referenced_series_instance_uids": missing_series,
            "referenced_sop_instance_uids": referenced_instances,
            "matched_mri_sop_instance_uids": matched_mri_instances,
            "missing_referenced_sop_instance_uids": missing_instances,
            "referenced_non_mri_sop_instance_uids": non_mri_instances,
            "same_patient_and_study_mri_series_instance_uids": same_patient_series,
            "reference_status": status,
        })

    all_files = [path for path in root.rglob("*") if path.is_file()]
    directory_count = sum(1 for path in root.rglob("*") if path.is_dir())
    immediate_directory_count = sum(1 for path in root.iterdir() if path.is_dir())
    tmp_count = sum(1 for path in all_files if path.suffix.lower() == ".tmp")
    gitkeep_count = sum(1 for path in all_files if path.name.lower() == ".gitkeep")
    unique_segmentation_objects = len({
        record["sop_instance_uid"] or record["file_id"]
        for record in segmentation_objects
    })
    unique_dicom_seg_objects = len({
        record["sop_instance_uid"] or record["file_id"]
        for record in segmentation_objects if record["object_type"] == "dicom_segmentation"
    })
    unique_rt_structure_set_objects = len({
        record["sop_instance_uid"] or record["file_id"]
        for record in segmentation_objects if record["object_type"] == "rt_structure_set"
    })
    duplicate_uids = {
        uid: count for uid, count in duplicate_sop_instances.items() if count > 1
    }
    reference_totals = {
        "segmentation_objects_with_series_references": sum(
            bool(item["referenced_series_instance_uids"]) for item in segmentation_reference_results
        ),
        "referenced_series_uid_count": sum(
            len(item["referenced_series_instance_uids"]) for item in segmentation_reference_results
        ),
        "matched_mri_series_reference_count": sum(
            len(item["matched_mri_series_instance_uids"]) for item in segmentation_reference_results
        ),
        "missing_referenced_series_count": sum(
            len(item["missing_referenced_series_instance_uids"]) for item in segmentation_reference_results
        ),
        "segmentation_objects_with_sop_references": sum(
            bool(item["referenced_sop_instance_uids"]) for item in segmentation_reference_results
        ),
        "referenced_sop_instance_count": sum(
            len(item["referenced_sop_instance_uids"]) for item in segmentation_reference_results
        ),
        "matched_mri_sop_instance_count": sum(
            len(item["matched_mri_sop_instance_uids"]) for item in segmentation_reference_results
        ),
        "missing_referenced_sop_instance_count": sum(
            len(item["missing_referenced_sop_instance_uids"]) for item in segmentation_reference_results
        ),
        "referenced_non_mri_sop_instance_count": sum(
            len(item["referenced_non_mri_sop_instance_uids"]) for item in segmentation_reference_results
        ),
        "objects_matching_patient_and_study": sum(
            bool(item["same_patient_and_study_mri_series_instance_uids"])
            for item in segmentation_reference_results
        ),
    }

    return {
        "audit_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_directory": str(root),
        "read_only": True,
        "pixels_loaded": False,
        "patient_identifiers_stored": False,
        "summary": {
            "direct_child_directories": immediate_directory_count,
            "recursive_directories": directory_count,
            "all_files": len(all_files),
            "dcm_files_found": len(dicom_paths),
            "tmp_files": tmp_count,
            "gitkeep_files": gitkeep_count,
            "readable_dicom_files": len(records),
            "unreadable_dicom_files": sum(error["category"] == "unreadable_dicom" for error in errors),
            "invalid_dicom_files": sum(bool(record["missing_fields"] or record["invalid_fields"]) for record in records),
            "files_with_errors": len(errors),
            "modality_counts": dict(sorted(modality_counts.items())),
            "sop_class_counts": dict(sorted(sop_counts.items())),
            "unique_patient_groups": len({record["patient_group_id"] for record in records}),
            "unique_case_groups": len({record["case_folder"] for record in records}),
            "unique_studies": len({
                    record["study_instance_uid"]
                for record in records if record["study_instance_uid"]
            }),
            "unique_mri_series": len({
                record["series_instance_uid"]
                for record in records
                if record["object_type"] == "mri_image" and record["series_instance_uid"]
            }),
            "mri_image_instances": sum(group["instance_count"] for group in image_series_records.values()),
            "dicom_segmentation_files": sum(record["object_type"] == "dicom_segmentation" for record in segmentation_objects),
            "rt_structure_set_files": sum(record["object_type"] == "rt_structure_set" for record in segmentation_objects),
            "segmentation_files": len(segmentation_objects),
            "unique_dicom_seg_objects": unique_dicom_seg_objects,
            "unique_rt_structure_set_objects": unique_rt_structure_set_objects,
            "unique_segmentation_objects": unique_segmentation_objects,
            "duplicate_sop_instance_uid_values": len(duplicate_uids),
            "duplicate_sop_instance_files": sum(duplicate_uids.values()),
            "segmentation_reference_status_counts": dict(sorted(reference_counts.items())),
            **reference_totals,
        },
        "invalid_field_counts": dict(sorted(invalid_counts.items())),
        "duplicate_sop_instance_uids": [
            {"sop_instance_uid": uid, "file_count": count}
            for uid, count in sorted(duplicate_uids.items())
        ],
        "segmentation_references": segmentation_reference_results,
        "mri_series": sorted(
            image_series_records.values(),
            key=lambda item: (
                item["case_group_id"],
                item["study_instance_uid"] or "",
                item["series_instance_uid"] or "",
            ),
        ),
        "records": records,
        "errors": errors,
        "privacy_notes": [
            "PatientName, PatientID, birth date, literal case-folder names, and original file paths/names are not included.",
            "Patient and case groups use separate one-way hashes of PatientID and the case-folder label.",
            "Study, Series, SOP Class, SOP Instance, and referenced DICOM UIDs are included to fulfill grouping and reference-audit requirements.",
            "No image pixels are read, and the audit does not modify source files.",
        ],
    }


def render_text_report(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "NeuroVision AI — Read-only DICOM metadata audit",
        f"Generated: {result['generated_at']}",
        f"Source: {result['source_directory']}",
        "",
        "Filesystem",
        f"  Immediate case directories: {summary['direct_child_directories']:,}",
        f"  Recursive directories: {summary['recursive_directories']:,}",
        f"  Files: {summary['all_files']:,}",
        f"  DICOM files found: {summary['dcm_files_found']:,}",
        f"  .tmp files: {summary['tmp_files']:,}",
        f"  .gitkeep files: {summary['gitkeep_files']:,}",
        "",
        "DICOM inspection (pydicom, stop_before_pixels=True)",
        f"  Readable DICOM files: {summary['readable_dicom_files']:,}",
        f"  Unreadable DICOM files: {summary['unreadable_dicom_files']:,}",
        f"  Readable files with invalid/missing required metadata: {summary['invalid_dicom_files']:,}",
        f"  Files with errors: {summary['files_with_errors']:,}",
        f"  Unique patient/case groups: {summary['unique_patient_groups']:,}",
        f"  Unique case groups: {summary['unique_case_groups']:,}",
        f"  Unique patient/study pairs: {summary['unique_studies']:,}",
        f"  Unique MRI series: {summary['unique_mri_series']:,}",
        f"  MRI image instances: {summary['mri_image_instances']:,}",
        f"  DICOM SEG files: {summary['dicom_segmentation_files']:,}",
        f"  RT Structure Set files: {summary['rt_structure_set_files']:,}",
        f"  All segmentation/annotation files (SEG + RTSTRUCT): {summary['segmentation_files']:,}",
        f"  Unique DICOM SEG objects: {summary['unique_dicom_seg_objects']:,}",
        f"  Unique RT Structure Set objects: {summary['unique_rt_structure_set_objects']:,}",
        f"  Duplicate SOP Instance UID values: {summary['duplicate_sop_instance_uid_values']:,}",
        "",
        "Modality counts",
    ]
    lines.extend(f"  {key}: {value:,}" for key, value in result["summary"]["modality_counts"].items())
    lines.append("")
    lines.append("SOP Class counts")
    lines.extend(f"  {key}: {value:,}" for key, value in result["summary"]["sop_class_counts"].items())
    lines.append("")
    lines.append("DICOM SEG / RTSTRUCT source-reference audit")
    if summary["segmentation_files"] == 0:
        lines.append("  No DICOM SEG or RT Structure Set objects were found.")
    else:
        lines.extend(
            f"  {key}: {value:,}"
            for key, value in summary["segmentation_reference_status_counts"].items()
        )
        lines.extend([
            f"  Objects referencing a source series: {summary['segmentation_objects_with_series_references']:,}",
            f"  Source series references matched to MRI: {summary['matched_mri_series_reference_count']:,}/{summary['referenced_series_uid_count']:,}",
            f"  Objects matching source patient and study: {summary['objects_matching_patient_and_study']:,}",
            f"  Source SOP instance references matched to MRI: {summary['matched_mri_sop_instance_count']:,}/{summary['referenced_sop_instance_count']:,}",
            f"  Missing referenced MRI series: {summary['missing_referenced_series_count']:,}",
            f"  Missing referenced SOP instances: {summary['missing_referenced_sop_instance_count']:,}",
            f"  Referenced non-MRI SOP instances: {summary['referenced_non_mri_sop_instance_count']:,}",
            f"  Annotation reference records: {len(result['segmentation_references']):,}",
        ])
    lines.append("")
    lines.append("Invalid metadata fields")
    if result["invalid_field_counts"]:
        lines.extend(f"  {key}: {value:,}" for key, value in result["invalid_field_counts"].items())
    else:
        lines.append("  None.")
    lines.append("")
    lines.append("Errors")
    if result["errors"]:
        for error in result["errors"][:50]:
            detail = error.get("error_type", error.get("fields", error["category"]))
            lines.append(f"  file_id={error['file_id']} case_group={error['case_folder']} category={error['category']} detail={detail}")
        if len(result["errors"]) > 50:
            lines.append(f"  ... {len(result['errors']) - 50:,} additional error records are in the JSON report.")
    else:
        lines.append("  None.")
    lines.extend([
        "",
        "Privacy and safety",
        "  No patient name, patient ID, original filename, or source file path is included.",
        "  Patient group identifiers are one-way hashes. DICOM UIDs are retained for grouping and reference validation.",
        "  Pixel data was not read. Input files were opened read-only and not modified.",
        "  No model training was performed.",
        "",
    ])
    return "\n".join(lines)


def write_reports(result: dict[str, Any], json_path: Path, text_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(result, indent=2, ensure_ascii=True)
    report_text = render_text_report(result)
    _atomic_write(json_path, json_text + "\n")
    _atomic_write(text_path, report_text)


def _atomic_write(path: Path, contents: str) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary_path = Path(output.name)
            output.write(contents)
            output.flush()
            os.fsync(output.fileno())
        temporary_path.replace(path)
    except OSError:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only pydicom metadata audit; never reads pixel arrays or modifies DICOM inputs."
    )
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--json-output", type=Path, default=PROJECT_ROOT / "data" / "dataset_audit.json")
    parser.add_argument("--text-output", type=Path, default=PROJECT_ROOT / "data" / "dataset_audit.txt")
    args = parser.parse_args()
    try:
        result = audit_dataset(args.input)
        write_reports(result, args.json_output, args.text_output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result["summary"], indent=2))
    print(f"JSON report: {args.json_output}")
    print(f"Text report: {args.text_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
