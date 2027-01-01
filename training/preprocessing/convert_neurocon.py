"""Standalone local NIfTI T1w -> PNG converter. Use explicit private input and output paths.

Run: python convert_neurocon.py --raw-root /path/to/source --output-root /path/to/processed
Install: python -m pip install SimpleITK numpy pandas pillow

Produces PNGs + fresh manifests with no prior CSV dependency.
For repeated T1 acquisitions, set exactly one selected=yes in scan_selection.csv
for each affected subject and rerun. No automatic quality-based choice is made.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

try:
    import SimpleITK as sitk
except ImportError as exc:
    raise SystemExit("Missing SimpleITK. Install: python -m pip install SimpleITK numpy pandas pillow") from exc

# --------------------------- SETTINGS -----------------------------------
COHORT = "NEUROCON"
INNER_FOLDER = "neurocon"
# Input and output paths are supplied by the command line.
RAW_ROOT: Path
OUTPUT_ROOT: Path
# ------------------------------------------------------------------------

GROUP_FOLDERS = {"PD Patients": (1, "PD"), "Non PD Patients": (0, "HC")}
T1_PATTERN = re.compile(r"(?:^|[_\-/.])(?:t1w?|mprage|spgr)(?:$|[_\-/.])", re.I)
SUB_PATTERN = re.compile(r"^sub[-_][A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*$", re.I)
SES_PATTERN = re.compile(r"^ses[-_][A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*$", re.I)
META_SUBJECT_ALIASES = {"participant_id", "subject_id", "subject", "patient_id", "patient", "patno", "participant"}
META_DIAG_ALIASES = {"diagnosis", "group", "diagnostic_group", "folder_diagnosis", "dx", "trial_class"}


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._") or "unnamed"


def normalized_id(value: str) -> str:
    return re.sub(r"^SUB[-_]", "", str(value).strip(), flags=re.I).casefold()


def known_group(value: str):
    value = re.sub(r"[^A-Z0-9]+", " ", str(value).upper()).strip()
    if value in {"PD", "PARKINSON DISEASE", "PARKINSONS DISEASE", "PARKINSON", "PATIENT"}:
        return "PD"
    if value in {"HC", "CONTROL", "HEALTHY CONTROL", "HEALTHY CONTROLS", "NON PD", "NONPD"}:
        return "HC"
    return None  # No assumptions about numeric codes.


def read_tsv_if_present():
    candidate = RAW_ROOT / f"{INNER_FOLDER}_patients.tsv"
    if not candidate.exists():
        possible = sorted(RAW_ROOT.glob("*patients.tsv"))
        candidate = possible[0] if len(possible) == 1 else candidate
    if not candidate.exists():
        print("No patient TSV found: folder labels will be retained, with no TSV verification.")
        return {}, ""
    frame = pd.read_csv(candidate, sep="\t", dtype=str, keep_default_na=False)
    columns = {str(c).strip().casefold(): c for c in frame.columns}
    id_col = next((columns[c] for c in META_SUBJECT_ALIASES if c in columns), None)
    group_col = next((columns[c] for c in META_DIAG_ALIASES if c in columns), None)
    if id_col is None:
        print(f"TSV present, but no recognized subject-ID column: {candidate.name}. No TSV diagnosis cross-check.")
        return {}, candidate.name
    lookups = {}
    for _, row in frame.iterrows():
        key = normalized_id(row[id_col])
        if not key:
            continue
        group = known_group(row[group_col]) if group_col is not None else None
        if key in lookups and lookups[key] is not None and group is not None and lookups[key] != group:
            raise ValueError(f"Conflicting diagnosis labels for subject {row[id_col]} in {candidate}")
        if key not in lookups or group is not None:
            lookups[key] = group
    print(f"Found TSV {candidate.name}; {len(lookups)} unique subject IDs; group column: {group_col or '(none)'}")
    return lookups, candidate.name


def subject_and_session(relative_parts):
    """Keep IDs from BIDS-style names, or the first directory beneath PD/HC folder."""
    folders = list(relative_parts[:-1])
    if not folders:
        raise ValueError(f"Missing subject directory beneath diagnosis folder: {'/'.join(relative_parts)}")
    sub = next((p for p in folders if SUB_PATTERN.fullmatch(p)), None)
    if sub is None:
        sub = folders[0]
        if sub.casefold() in {"anat", "func", "t1", "t1w", "session", "sessions", "scan", "scans"}:
            raise ValueError(f"Cannot determine subject ID from path: {'/'.join(relative_parts)}")
    ses = next((p for p in folders if SES_PATTERN.fullmatch(p)), "")
    return sub, ses


def is_t1(path: Path, inside_group: Path) -> bool:
    relative = path.relative_to(inside_group)
    parts = [p.casefold() for p in relative.parts]
    name = path.name.casefold()
    # BOLD, func etc never enter structural cohort.
    if "func" in parts or any(x in name for x in ("_bold", "-bold", "_fmri", "-fmri")):
        return False
    return "anat" in parts or bool(T1_PATTERN.search(name))


def sidecar_field_strength(nifti: Path) -> str:
    stem = nifti.name[:-7] if nifti.name.lower().endswith(".nii.gz") else nifti.stem
    sidecar = nifti.with_name(stem + ".json")
    if not sidecar.exists():
        return ""
    try:
        info = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        return str(info.get("MagneticFieldStrength", ""))
    except (OSError, ValueError, TypeError):
        return ""


def inventory():
    if not RAW_ROOT.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {RAW_ROOT}")
    metadata, metadata_filename = read_tsv_if_present()
    rows, ignored = [], []
    for group_folder, (label, diagnosis) in GROUP_FOLDERS.items():
        folder = RAW_ROOT / group_folder
        if not folder.is_dir():
            raise FileNotFoundError(f"Expected folder missing: {folder}")
        for p in sorted(folder.rglob("*")):
            if not p.is_file() or not (p.name.lower().endswith(".nii") or p.name.lower().endswith(".nii.gz")):
                continue
            if not is_t1(p, folder):
                ignored.append({"file_path": str(p.relative_to(RAW_ROOT).as_posix()), "reason": "Not recognized as anatomical T1"})
                continue
            relative = p.relative_to(folder)
            subject, session = subject_and_session(relative.parts)
            metadata_label = metadata.get(normalized_id(subject))
            if metadata_label is not None and metadata_label != diagnosis:
                raise ValueError(f"Diagnosis disagreement for {subject}: folder={diagnosis}, TSV={metadata_label}")
            # Path hash ensures file IDs unique without altering the subject ID.
            relative_path = str(p.relative_to(RAW_ROOT).as_posix())
            stem = p.name[:-7] if p.name.lower().endswith(".nii.gz") else p.stem
            scan_id = safe_name(stem) + "__" + hashlib.sha256(relative_path.encode()).hexdigest()[:10]
            rows.append({
                "subject_id": subject, "session_id": session, "scan_id": scan_id,
                "diagnosis": diagnosis, "trial_label": label,
                "original_group": group_folder, "scanner_field_strength": sidecar_field_strength(p),
                "file_path": relative_path, "nifti_path": relative_path,
                "source_metadata": metadata_filename,
            })
    if not rows:
        raise RuntimeError(f"No anatomical T1 .nii/.nii.gz files discovered in {RAW_ROOT}. Check naming and folder layout.")
    table = pd.DataFrame(rows).sort_values(["diagnosis", "subject_id", "session_id", "scan_id"])
    if table.groupby("subject_id").diagnosis.nunique().max() != 1:
        raise ValueError("A subject ID appears in both diagnosis groups. Cannot safely continue.")
    if table.duplicated(["subject_id", "session_id", "scan_id"]).any():
        raise ValueError("Repeated subject/session/scan keys; cannot safely continue.")
    return table.reset_index(drop=True), pd.DataFrame(ignored, columns=["file_path", "reason"])


def load_volume(relative_path: str):
    path = RAW_ROOT / relative_path
    image = sitk.ReadImage(str(path))
    if image.GetDimension() != 3:
        raise ValueError(f"Expected a 3D T1 volume; got {image.GetDimension()}D: {path}")
    # The same LPS orientation and z,y,x array order as PPMI(1).py.
    image = sitk.DICOMOrient(image, "LPS")
    array = sitk.GetArrayFromImage(image)
    if array.ndim != 3:
        raise ValueError(f"Unexpected volume dimensions {array.shape}: {path}")
    return array


def normalize_volume(volume: np.ndarray) -> np.ndarray:
    """Exactly the PPMI conversion's finite 1st/99th-percentile 8-bit operation."""
    volume = volume.astype(np.float32)
    finite = volume[np.isfinite(volume)]
    if finite.size == 0:
        return np.zeros(volume.shape, dtype=np.uint8)
    low, high = np.percentile(finite, [1, 99])
    if high <= low:
        return np.zeros(volume.shape, dtype=np.uint8)
    scaled = (np.clip(volume, low, high) - low) / (high - low)
    return np.rint(scaled * 255.0).astype(np.uint8)


def preview_scan(row):
    volume = load_volume(row["file_path"])
    normalized = normalize_volume(volume)
    index = len(normalized) // 2
    dest = OUTPUT_ROOT / "qc_acquisitions" / (safe_name(row["subject_id"]) + "__" + row["scan_id"] + ".png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(normalized[index], mode="L").save(dest)
    return str(dest.relative_to(OUTPUT_ROOT).as_posix()), len(normalized)


def select_scans(volume_manifest):
    selection_file = OUTPUT_ROOT / "scan_selection.csv"
    requested = {}
    if selection_file.exists():
        existing = pd.read_csv(selection_file, dtype=str, keep_default_na=False)
        if not {"scan_id", "selected"}.issubset(existing.columns):
            raise ValueError(f"{selection_file} must have scan_id and selected columns")
        requested = {str(r.scan_id): (str(r.selected), str(getattr(r, "selection_reason", ""))) for r in existing.itertuples(index=False)}
    selected_rows = []
    for r in volume_manifest.to_dict("records"):
        per_subject_count = int((volume_manifest.subject_id == r["subject_id"]).sum())
        if per_subject_count == 1:
            selection = "yes"
        else:
            prior_value, prior_reason = requested.get(r["scan_id"], ("", ""))
            # A former single-acquisition auto-choice is not approval of a new repeat.
            selection = prior_value.strip().lower() if prior_reason == "manual acquisition QC" else ""
            if selection not in {"yes", "no", ""}:
                raise ValueError(f"Invalid selected value {selection!r} for {r['scan_id']}: use yes or no")
        selected_rows.append({**r, "selected": selection, "selection_reason": "single T1 acquisition" if per_subject_count == 1 else "manual acquisition QC"})
    selection = pd.DataFrame(selected_rows)
    # Ensure output is always available to inspect/edit before a manual review.
    selection.to_csv(selection_file, index=False)
    pending=[]
    for subject, group in selection.groupby("subject_id"):
        yes = int((group.selected == "yes").sum())
        if yes != 1:
            pending.append((subject, len(group), yes))
    return selection, pending, selection_file


def main():
    print(f"\n{COHORT}: original T1 NIfTI -> PNG (PPMI conversion policy)")
    print("Input:", RAW_ROOT)
    print("Output:", OUTPUT_ROOT)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    table, skipped = inventory()
    table.to_csv(OUTPUT_ROOT / "volume_manifest.csv", index=False)
    skipped.to_csv(OUTPUT_ROOT / "excluded_non_t1.csv", index=False)
    print(f"Found {len(table)} T1 acquisitions from {table.subject_id.nunique()} unique subjects")
    print(table.drop_duplicates("subject_id").diagnosis.value_counts().to_string())
    print(f"Excluded {len(skipped)} non-T1 NIfTI files")
    print("Creating one quality-control preview for each acquisition...")
    qc_rows=[]
    for i, row in enumerate(table.to_dict("records"), 1):
        preview, n_slices = preview_scan(row)
        qc_rows.append({**row, "qc_preview": preview, "volume_slices": n_slices})
        print(f"  {i}/{len(table)} {row['subject_id']} {row['scan_id']} ({n_slices} slices)")
    pd.DataFrame(qc_rows).to_csv(OUTPUT_ROOT / "acquisition_qc.csv", index=False)
    selections, pending, choice_file = select_scans(table)
    if pending:
        print("\nACTION REQUIRED: Some subjects have multiple T1 acquisitions.")
        for sub, n, chosen in pending:
            print(f"  {sub}: {n} scans, {chosen} marked yes")
        print("Compare previews in qc_acquisitions, then edit:", choice_file)
        print("Set exactly ONE selected=yes per repeated subject, the others selected=no; save, then rerun this script.")
        return

    selected = selections[selections.selected == "yes"].copy()
    selected.to_csv(OUTPUT_ROOT / "selected_scans.csv", index=False)
    png_folder = OUTPUT_ROOT / "png_slices"
    # Avoid silently mixing stale PNGs from an earlier conversion policy.
    if png_folder.exists():
        print("\nExisting png_slices folder detected. Rebuilding only this generated output folder.")
        shutil.rmtree(png_folder)
    png_folder.mkdir(parents=True)
    manifest=[]
    for i, row in enumerate(selected.to_dict("records"), 1):
        volume = normalize_volume(load_volume(row["file_path"]))
        out = png_folder / safe_name(row["subject_id"]) / row["scan_id"]
        out.mkdir(parents=True, exist_ok=True)
        for index in range(volume.shape[0]):
            target = out / f"slice_{index:04d}.png"
            Image.fromarray(volume[index], mode="L").save(target)
            manifest.append({
                "subject_id": row["subject_id"], "session_id": row["session_id"],
                "scan_id": row["scan_id"], "diagnosis": row["diagnosis"],
                "trial_label": row["trial_label"], "original_group": row["original_group"],
                "scanner_field_strength": row["scanner_field_strength"],
                "slice_index": index, "total_slices_in_series": volume.shape[0],
                "png_path": str(target.relative_to(OUTPUT_ROOT).as_posix()),
                "nifti_path": row["file_path"],
            })
        print(f"  Converted {i}/{len(selected)}: {row['subject_id']} -> {volume.shape[0]} PNGs")
    frame = pd.DataFrame(manifest)
    if frame.empty:
        raise RuntimeError("No PNG images were generated")
    missing = [p for p in frame.png_path if not (OUTPUT_ROOT / p).is_file()]
    if missing:
        raise RuntimeError(f"Broken PNG paths, first: {missing[:3]}")
    frame.to_csv(OUTPUT_ROOT / "slice_manifest.csv", index=False)
    config={
        "cohort": COHORT, "source_format": "NIfTI 3D T1w", "source": str(RAW_ROOT),
        "orientation": "SimpleITK DICOMOrient LPS; GetArrayFromImage z-y-x",
        "normalization": "full-volume finite voxel percentiles 1/99, clip, round to uint8 [0,255]",
        "slice_selection": "every axial slice; no central-percent filter and no per-subject slice cap",
        "png": "8-bit grayscale; original in-plane size; no resizing",
        "repeated_acquisitions": "one manually selected T1 scan per subject",
        "png_paths": "relative to processed dataset folder",
    }
    (OUTPUT_ROOT / "preprocessing_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    example_root = OUTPUT_ROOT / "qc_examples"
    if example_root.exists():
        shutil.rmtree(example_root)
    example_root.mkdir()
    examples = frame.drop_duplicates("subject_id").groupby("diagnosis", sort=True).head(2)
    for row in examples.to_dict("records"):
        source = OUTPUT_ROOT / row["png_path"]
        target = example_root / (row["diagnosis"] + "__" + safe_name(row["subject_id"]) + ".png")
        # Use a central slice from selected acquisition for QC, not the first slice.
        candidates = frame[(frame.subject_id == row["subject_id"]) & (frame.scan_id == row["scan_id"])]
        mid = candidates.iloc[len(candidates)//2]
        shutil.copy2(OUTPUT_ROOT / mid["png_path"], target)
    print("\nDONE:", OUTPUT_ROOT)
    print("Subjects:", frame.subject_id.nunique(), "PNG images:", len(frame))
    print("Volume manifest: volume_manifest.csv")
    print("Slice manifest: slice_manifest.csv")
    print("Check images in qc_examples/ and qc_acquisitions/")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=f"Convert {COHORT} T1 MRI to axial PNGs and private manifests.")
    parser.add_argument("--raw-root", type=Path, required=True, help="Authorized source dataset directory")
    parser.add_argument("--output-root", type=Path, required=True, help="Private output outside the repository")
    args = parser.parse_args()
    RAW_ROOT = args.raw_root.expanduser().resolve()
    OUTPUT_ROOT = args.output_root.expanduser().resolve()
    if not RAW_ROOT.is_dir():
        parser.error("The source directory does not exist.")
    if OUTPUT_ROOT == RAW_ROOT or RAW_ROOT in OUTPUT_ROOT.parents:
        parser.error("Use a separate output directory outside the raw dataset.")
    repository = Path(__file__).resolve().parents[2]
    if OUTPUT_ROOT == repository or repository in OUTPUT_ROOT.parents:
        parser.error("Store generated MRI images and manifests outside the repository.")
    main()
