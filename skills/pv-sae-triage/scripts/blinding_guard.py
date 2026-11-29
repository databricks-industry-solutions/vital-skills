"""ICH E9 selective IWRS unblinding gate, Part 11 SHA-256 audit chain, blinding-wall leak scanner, and checksummed listings.

Usage:
    from blinding_guard import (
        selective_unblind_case,
        scan_blinded_payload_for_leaks,
        validate_separate_output_dirs,
        write_checksummed_listing,
        verify_checksummed_listing,
        append_part11_audit_entry,
        verify_part11_audit_chain,
    )
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64
_SAFE_PATH_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")

FORBIDDEN_BLINDED_LITERALS: tuple[str, ...] = (
    "closed_non_investigational",
    "susar_pending_submission",
    "susar_retry_pending",
    "susar_submitted",
    "treatment_arm",
    "is_investigational_drug",
)

# Standalone placebo assignment mentions (excludes standard trial-design phrase "placebo-controlled")
_PLACEBO_LEAK_RE = re.compile(r"\bplacebo\b(?!\s*-\s*controlled)", re.IGNORECASE)


class BlindingLeakError(RuntimeError):
    """Raised when unblinded arm or SUSAR disposition text leaks into a blinded artifact."""


def validate_path_segment(value: str, *, label: str) -> str:
    """Prevent path-traversal characters in site_id / trial_id path segments."""
    cleaned = str(value or "").strip()
    if not cleaned or ".." in cleaned or not _SAFE_PATH_SEGMENT_RE.match(cleaned):
        raise ValueError(f"Unsafe path segment for {label}: {value!r}")
    return cleaned


def _uc_volume_identity(path: Path) -> tuple[str, str, str] | None:
    """Extract (catalog, schema, volume) if path is a Databricks /Volumes/... path."""
    parts = path.parts
    if len(parts) >= 5 and parts[0] == "/" and parts[1] == "Volumes":
        return (parts[2].lower(), parts[3].lower(), parts[4].lower())
    return None


def validate_separate_output_dirs(
    site_output_dir: Path | str,
    dsmb_output_dir: Path | str,
) -> tuple[Path, Path]:
    """Ensure blinded site listings and unblinded DSMB listings never share a directory or UC Volume."""
    site_root = Path(site_output_dir).resolve()
    dsmb_root = Path(dsmb_output_dir).resolve()
    if site_root == dsmb_root or site_root in dsmb_root.parents or dsmb_root in site_root.parents:
        raise BlindingLeakError(
            "Blinding wall violation: site_output_dir and dsmb_output_dir must be separate, "
            f"non-overlapping directories/volumes (got site={site_root}, dsmb={dsmb_root})"
        )
    site_vol = _uc_volume_identity(site_root)
    dsmb_vol = _uc_volume_identity(dsmb_root)
    if site_vol is not None and site_vol == dsmb_vol:
        raise BlindingLeakError(
            "Blinding wall violation: site_output_dir and dsmb_output_dir share the same Unity Catalog "
            f"Volume {site_vol}; UC grants READ VOLUME at the volume boundary."
        )
    return site_root, dsmb_root


def deterministic_iwrs_audit_id(*, trial_id: str, subject_id: str, case_uid: str) -> str:
    digest = hashlib.sha256(f"{trial_id}|{subject_id}|{case_uid}".encode()).hexdigest()[:16].upper()
    return f"IWRS-{digest}"


def selective_unblind_case(
    *,
    case_uid: str,
    trial_id: str,
    subject_id: str,
    qualifies_susar: bool,
    iwrs_lookup_fn: Callable[[str, str], dict[str, Any] | None],
    prior_case_state: dict[str, Any] | None,
    actor: str,
    accessed_at: str | None = None,
) -> tuple[bool, str | None, bool | None, dict[str, Any] | None]:
    """Enforce ICH E9 selective unblinding at most once per qualifying SUSAR case.

    Calls `iwrs_lookup_fn(trial_id, subject_id)` ONLY when `qualifies_susar` is True and
    the case has not already been unblinded in `prior_case_state`.
    """
    if prior_case_state and prior_case_state.get("unblinded"):
        return (
            True,
            prior_case_state.get("treatment_arm"),
            bool(prior_case_state.get("is_investigational_drug")),
            None,
        )

    if not qualifies_susar:
        return False, None, None, None

    assignment = iwrs_lookup_fn(trial_id, subject_id)
    if assignment is None:
        raise LookupError(f"IWRS assignment missing for ({trial_id}, {subject_id})")

    ts = accessed_at or datetime.now(timezone.utc).isoformat()
    audit_entry = {
        "audit_id": deterministic_iwrs_audit_id(
            trial_id=trial_id,
            subject_id=subject_id,
            case_uid=case_uid,
        ),
        "trial_id": trial_id,
        "subject_id": subject_id,
        "case_uid": case_uid,
        "actor": actor,
        "accessed_at": ts,
    }
    return (
        True,
        str(assignment["treatment_arm"]),
        bool(int(assignment["is_investigational_drug"])),
        audit_entry,
    )


def scan_blinded_payload_for_leaks(
    payload: Any,
    *,
    known_arms: list[str] | None = None,
) -> list[str]:
    """Scan a blinded JSON payload for treatment-arm strings or unblinded PV dispositions."""
    serialized = json.dumps(payload, sort_keys=True)
    lower = serialized.lower()
    leaks: list[str] = []

    for literal in FORBIDDEN_BLINDED_LITERALS:
        if literal.lower() in lower:
            leaks.append(literal)

    if _PLACEBO_LEAK_RE.search(serialized):
        leaks.append("PLACEBO")

    for arm in known_arms or []:
        cleaned = (arm or "").strip()
        if not cleaned or cleaned.lower() == "placebo":
            continue
        if re.search(rf"\b{re.escape(cleaned)}\b", serialized, flags=re.IGNORECASE):
            leaks.append(cleaned)

    return list(dict.fromkeys(leaks))


def _write_bytes(path: Path, data: bytes) -> None:
    """Write bytes atomically where supported, falling back cleanly on FUSE mounts (/Volumes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
    except OSError:
        path.write_bytes(data)


def write_checksummed_listing(json_path: Path, payload: dict[str, Any]) -> str:
    """Write a JSON line listing and its SHA-256 integrity checksum sidecar (`.sha256`).

    A colocated `.sha256` sidecar detects accidental file corruption; it is an integrity
    checksum, not a cryptographic signature under 21 CFR Part 11 §11.70.
    """
    raw = json.dumps(payload, indent=2, sort_keys=True).encode()
    digest = hashlib.sha256(raw).hexdigest()
    _write_bytes(json_path, raw)
    _write_bytes(Path(f"{json_path}.sha256"), f"{digest}\n".encode())
    return digest


def verify_checksummed_listing(json_path: Path) -> tuple[bool, str]:
    """Verify a JSON line listing against its `.sha256` checksum sidecar."""
    sha_path = Path(f"{json_path}.sha256")
    if not json_path.is_file():
        return False, f"missing listing file: {json_path}"
    if not sha_path.is_file():
        return False, f"missing sha256 sidecar: {sha_path}"
    actual = hashlib.sha256(json_path.read_bytes()).hexdigest()
    recorded = sha_path.read_text(encoding="utf-8").strip()
    if actual != recorded:
        return False, f"checksum mismatch: actual={actual} recorded={recorded}"
    return True, f"verified sha256={actual}"


def _canonical_utc_str(value: str | datetime) -> str:
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def compute_part11_entry_hash(
    *,
    seq_id: int,
    event_time: str | datetime,
    actor: str,
    action: str,
    resource_type: str,
    resource_ref: str,
    payload_hash: str,
    prev_hash: str,
) -> str:
    ts = _canonical_utc_str(event_time)
    canonical = f"{seq_id}|{ts}|{actor}|{action}|{resource_type}|{resource_ref}|{payload_hash}|{prev_hash}"
    return hashlib.sha256(canonical.encode()).hexdigest()


def append_part11_audit_entry(
    chain: list[dict[str, Any]],
    *,
    actor: str,
    action: str,
    resource_type: str,
    resource_ref: str,
    payload: dict[str, Any],
    event_time: str | datetime | None = None,
) -> dict[str, Any]:
    """Append a SHA-256 hash-chained 21 CFR Part 11 audit event to `chain`."""
    ts = _canonical_utc_str(event_time) if event_time is not None else datetime.now(timezone.utc).isoformat()
    payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload_hash = hashlib.sha256(payload_json.encode()).hexdigest()
    prev_hash = str(chain[-1]["entry_hash"]) if chain else GENESIS_HASH
    seq_id = int(chain[-1]["seq_id"]) + 1 if chain else 1
    entry_hash = compute_part11_entry_hash(
        seq_id=seq_id,
        event_time=ts,
        actor=actor,
        action=action,
        resource_type=resource_type,
        resource_ref=resource_ref,
        payload_hash=payload_hash,
        prev_hash=prev_hash,
    )
    entry = {
        "seq_id": seq_id,
        "event_time": ts,
        "actor": actor,
        "action": action,
        "resource_type": resource_type,
        "resource_ref": resource_ref,
        "payload_json": payload_json,
        "payload_hash": payload_hash,
        "prev_hash": prev_hash,
        "entry_hash": entry_hash,
    }
    chain.append(entry)
    return entry


def verify_part11_audit_chain(chain: list[dict[str, Any]]) -> tuple[bool, str]:
    """Verify monotonic seq_id, payload hashes, and SHA-256 chain links from GENESIS_HASH."""
    if not chain:
        return True, "empty"
    expected_prev = GENESIS_HASH
    prev_seq = 0
    for row in chain:
        seq = int(row["seq_id"])
        if seq <= prev_seq:
            return False, f"non-monotonic seq_id={seq}"
        if row["prev_hash"] != expected_prev:
            return False, f"broken prev_hash at seq_id={seq}"
        actual_payload_hash = hashlib.sha256(str(row["payload_json"]).encode()).hexdigest()
        if actual_payload_hash != row["payload_hash"]:
            return False, f"payload_hash mismatch at seq_id={seq}"
        expected_entry = compute_part11_entry_hash(
            seq_id=seq,
            event_time=row["event_time"],
            actor=str(row["actor"]),
            action=str(row["action"]),
            resource_type=str(row["resource_type"]),
            resource_ref=str(row["resource_ref"]),
            payload_hash=str(row["payload_hash"]),
            prev_hash=str(row["prev_hash"]),
        )
        if expected_entry != row["entry_hash"]:
            return False, f"entry_hash mismatch at seq_id={seq}"
        expected_prev = str(row["entry_hash"])
        prev_seq = seq
    return True, f"verified {len(chain)} entries"
