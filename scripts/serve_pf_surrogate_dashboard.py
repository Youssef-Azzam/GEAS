"""Serve the operator dashboard with on-demand PF surrogate parquet APIs.

The Vite build is static, but the full PF surrogate rows are intentionally not
duplicated into browser JSON. This server serves dashboard/dist and exposes a
small local API that reads canonical staged parquet when an operator opens an
area or scenario.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import gzip
import json
import mimetypes
import os
import re
import secrets
import socket
import sys
import threading
import time
import traceback
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import pandas as pd

try:
    from flask import Flask, Response, request, send_from_directory
except Exception:  # pragma: no cover - fallback to stdlib server
    Flask = None
    Response = None
    request = None
    send_from_directory = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_pf_surrogate_v2_dashboard_payload import (  # noqa: E402
    DEFAULT_POLICY,
    DEFAULT_V3_POLICY,
    _area_detail_payload,
    _jsonable,
    _load_scenario_tables,
    _load_topology_tables,
    _matching_scenario_root,
    _matching_topology_root,
    _records,
    _safe_key,
    _scenario_load_payload,
    _slice_tables,
)

DEFAULT_STATIC_ROOT = PROJECT_ROOT / "dashboard" / "dist"
DEFAULT_ACTIVE_POLICY = DEFAULT_V3_POLICY if DEFAULT_V3_POLICY.exists() else DEFAULT_POLICY
DEFAULT_AUTH_CONFIG = Path(os.environ.get(
    "DASHBOARD_AUTH_CONFIG",
    str(PROJECT_ROOT / "data" / "digital_twin_outputs" / "dashboard_auth_users.local.json"),
))
FINAL_TWIN_STATIC_BUNDLE_ROOT = Path(os.environ.get(
    "FINAL_TWIN_STATIC_BUNDLE_ROOT",
    str(PROJECT_ROOT / "dashboard" / "public" / "data" / "final-twin-v3"),
))
DEFAULT_STATION_METADATA = (
    PROJECT_ROOT
    / "implementation_root"
    / "canonical"
    / "ukpn"
    / "ukpn.network_infrastructure.uk_ev_charging_stations"
    / "snapshot=20260423T082255Z"
    / "part-00000.parquet"
)
DEFAULT_ADVISORY_SNAPSHOT_BRIDGE = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_advisory_snapshot_bridge.json"
DEFAULT_PF_SUPPORT_COVERAGE = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_pf_support_coverage.json"
DEFAULT_CLEAN_SCENARIO_POLICY = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_clean_scenario_policy.json"
DEFAULT_OPF_OVERLAY_MANIFEST = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_opf_overlay_manifest.json"
DEFAULT_STATION_SESSION_LEDGER = PROJECT_ROOT / "data" / "digital_twin_outputs" / "final_twin" / "station_session_timeline.parquet"
DEFAULT_STATION_SESSION_REPORT = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_station_session_ledger_report.json"
DEFAULT_STATION_SESSION_FAILURES = PROJECT_ROOT / "data" / "project_intelligence" / "final_twin_station_session_join_failures.csv"
SIMULATION_JOB_ROOT = Path(os.environ.get(
    "SIMULATION_JOB_ROOT",
    str(PROJECT_ROOT / "data" / "digital_twin_outputs" / "simulation_jobs"),
))
OPF_OUTPUT_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs" / "opf_ac_ev_kaggle_outputs"
OPF_VALIDATED_ROOTS = [
    OPF_OUTPUT_ROOT / "validated_worker_overlays",
    OPF_OUTPUT_ROOT / "aggregated",
]
OPF_CANARY_ROOT = OPF_OUTPUT_ROOT / "_canary"

ROLE_PERMISSIONS = {
    "operator": {
        "read:dashboard",
        "read:grid",
        "read:qa",
        "read:raw",
        "read:ev",
        "simulate",
    },
    "ev_provider": {
        "read:dashboard",
        "read:ev",
        "simulate",
    },
    "consumer": {
        "read:dashboard",
        "read:ev_public",
    },
    "guest": {
        "read:dashboard",
        "read:grid",
        "read:ev",
    },
    "researcher": {
        "*",
    },
    "admin": {
        "*",
    },
}

DEFAULT_LOCAL_USERS = [
    ("OPERATOR_ADMIN", os.environ.get("DASHBOARD_OPERATOR_ADMIN_GRANT", ""), "operator", "Local Operator Admin"),
    ("EV_PROVIDER_DEMO", "EV-DEMO-2026", "ev_provider", "EV Provider Demo"),
    ("CONSUMER_DEMO", "PUBLIC-DEMO-2026", "consumer", "Consumer/Public Demo"),
    ("GUEST_DEMO", "PUBLIC-GUEST-2026", "guest", "Guest Demo Viewer"),
    ("RESEARCH_ADMIN", os.environ.get("DASHBOARD_RESEARCH_ADMIN_GRANT", ""), "researcher", "Research/Admin Demo"),
]

LOCAL_DASHBOARD_TOKEN_PREFIX = "local-dashboard-token"


def _normalize_project_path(value: str | Path) -> Path:
    r"""Map host-authored absolute paths back into the mounted project root.

    Dashboard policy CSVs are generated on Windows and can contain paths such
    as ``A:\...\DigitalTwin.2.0\data\...``. Inside Docker those paths are not
    valid; the project is mounted at ``/workspace``. Keep already-valid paths
    untouched, otherwise preserve the suffix after the project folder name.
    """
    text = str(value).replace("\\", "/")
    marker = "/DigitalTwin.2.0/"
    if marker in text:
        suffix = text.split(marker, 1)[1]
        return PROJECT_ROOT.joinpath(*[part for part in suffix.split("/") if part])
    marker = "DigitalTwin.2.0/"
    if marker in text:
        suffix = text.split(marker, 1)[1]
        return PROJECT_ROOT.joinpath(*[part for part in suffix.split("/") if part])
    path = Path(str(value))
    if path.exists():
        return path
    return path


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64url_decode(text: str) -> bytes:
    padded = text + "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def _hash_password(password: str, salt: str | None = None) -> dict:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), 150_000)
    return {
        "salt": salt,
        "algorithm": "pbkdf2_sha256",
        "iterations": 150_000,
        "hash": digest.hex(),
    }


def _verify_password(password: str, record: dict) -> bool:
    if not record:
        return False
    salt = record.get("salt")
    expected = record.get("hash")
    iterations = int(record.get("iterations") or 150_000)
    if not salt or not expected:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), iterations).hex()
    return hmac.compare_digest(actual, str(expected))


class AuthManager:
    """Small local role/auth layer for the operator dashboard.

    This is intentionally dependency-light so the dashboard can run offline on
    the project machine. It stores PBKDF2 password hashes in a local untracked
    JSON file and signs short-lived bearer tokens with HMAC.
    """

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self.config = self._load_or_create_config(config_path)
        self.secret = str(self.config.get("token_secret") or secrets.token_hex(32))
        self.session_seconds = int(self.config.get("session_seconds") or 12 * 60 * 60)
        self._emergency_requests: dict[str, dict] = {}

    def _load_or_create_config(self, config_path: Path) -> dict:
        if config_path.exists():
            return json.loads(config_path.read_text(encoding="utf-8"))
        config_path.parent.mkdir(parents=True, exist_ok=True)
        users = []
        for user_id, password, role, display_name in DEFAULT_LOCAL_USERS:
            if not password and role in {"operator", "researcher", "admin"}:
                continue
            users.append({
                "id": user_id,
                "display_name": display_name,
                "role": role,
                "password": _hash_password(password),
                "active": True,
            })
        config = {
            "created_by": "scripts/serve_pf_surrogate_dashboard.py",
            "note": (
                "Local dashboard auth config. Passwords are PBKDF2 hashes. "
                "Change these demo passwords before external deployment."
            ),
            "session_seconds": 12 * 60 * 60,
            "token_secret": secrets.token_hex(32),
            "users": users,
        }
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        return config

    def login(self, user_id: str, password: str) -> dict | None:
        user_id = str(user_id or "").strip()
        password = str(password or "")
        for user in self.config.get("users", []):
            if str(user.get("id")) != user_id or not user.get("active", True):
                continue
            if not _verify_password(password, user.get("password", {})):
                return None
            role = str(user.get("role") or "consumer")
            session = {
                "operatorId": user_id,
                "displayName": user.get("display_name") or user_id,
                "role": role,
                "permissions": sorted(ROLE_PERMISSIONS.get(role, set())),
                "loginTime": int(time.time()),
                "expiresAt": int(time.time()) + self.session_seconds,
            }
            session["token"] = self.sign_token(session)
            return session
        return None

    def sign_token(self, session: dict) -> str:
        payload = {key: value for key, value in session.items() if key != "token"}
        body = _b64url(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        signature = _b64url(hmac.new(self.secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest())
        return f"{body}.{signature}"

    def verify_token(self, token: str) -> dict | None:
        if not token or "." not in token:
            return None
        body, signature = token.rsplit(".", 1)
        expected = _b64url(hmac.new(self.secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected):
            return None
        try:
            session = json.loads(_b64url_decode(body).decode("utf-8"))
        except Exception:
            return None
        if int(session.get("expiresAt") or 0) < int(time.time()):
            return None
        session["token"] = token
        return session

    def local_dev_session(self, token: str) -> dict | None:
        if not str(token or "").startswith(LOCAL_DASHBOARD_TOKEN_PREFIX):
            return None
        return {
            "operatorId": "OPERATOR_ADMIN",
            "displayName": "Local Dashboard Dev",
            "role": "admin",
            "permissions": ["*"],
            "authSource": "local-dev-token",
            "token": token,
        }

    def guest_session(self) -> dict:
        now = int(time.time())
        role = "guest"
        session = {
            "operatorId": "GUEST_DEMO",
            "displayName": "Guest Demo Viewer",
            "role": role,
            "permissions": sorted(ROLE_PERMISSIONS[role]),
            "authSource": "guest",
            "loginTime": now,
            "expiresAt": now + min(self.session_seconds, 6 * 60 * 60),
        }
        session["token"] = self.sign_token(session)
        return session

    def has_permission(self, session: dict | None, permission: str) -> bool:
        if not session:
            return False
        role = str(session.get("role") or "")
        permissions = set(session.get("permissions") or ROLE_PERMISSIONS.get(role, set()))
        return "*" in permissions or permission in permissions

    def create_access_request(self) -> dict:
        request_id = secrets.token_urlsafe(8)
        self._emergency_requests[request_id] = {
            "requestId": request_id,
            "status": "waiting",
            "createdAt": int(time.time()),
        }
        return self._emergency_requests[request_id]

    def approve_access_request(self, request_id: str) -> bool:
        request_record = self._emergency_requests.get(str(request_id or ""))
        if not request_record:
            return False
        request_record["status"] = "approved"
        request_record["approvedAt"] = int(time.time())
        return True

    def access_request_status(self, request_id: str) -> dict:
        return self._emergency_requests.get(str(request_id or ""), {"requestId": request_id, "status": "missing"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5178)
    parser.add_argument("--static-root", type=Path, default=DEFAULT_STATIC_ROOT)
    parser.add_argument("--policy", type=Path, default=DEFAULT_ACTIVE_POLICY)
    parser.add_argument("--cache-areas", type=int, default=8)
    parser.add_argument("--auth-config", type=Path, default=DEFAULT_AUTH_CONFIG)
    return parser.parse_args()


class ScenarioCoverageRepository:
    """Cached reader for the offline PF support coverage index."""

    def __init__(self, path: Path, clean_policy_path: Path | None = None) -> None:
        self.path = path
        self.clean_policy_path = clean_policy_path or DEFAULT_CLEAN_SCENARIO_POLICY
        self._mtime: float | None = None
        self._clean_policy_mtime: float | None = None
        self._payload: dict | None = None
        self._clean_policy_payload: dict | None = None
        self._clean_policy_by_scenario: dict[str, dict] = {}
        self._by_region: dict[str, list[dict]] = {}
        self._by_region_scenario: dict[tuple[str, str], dict] = {}
        self._by_region_safe: dict[tuple[str, str], dict] = {}

    def _index_missing_payload(self) -> dict:
        return {
            "index_version": "final_twin_pf_support_coverage_v1",
            "schema_version": "final_twin.pf_support_coverage.v1",
            "summary": {
                "status": "index_missing",
                "record_count": 0,
                "missing_inputs": [self.path.name],
                "message": "PF support coverage index is missing.",
                "build_command": "python scripts/build_pf_support_coverage_index.py",
            },
            "records": [],
        }

    def _load_clean_policy(self) -> dict:
        path = self.clean_policy_path
        if not path or not path.exists():
            self._clean_policy_payload = {
                "schema_version": "final_twin.clean_scenario_policy.v1",
                "summary": {
                    "status": "missing",
                    "message": "Clean scenario policy index is missing.",
                    "build_command": "python scripts/build_final_twin_clean_scenario_policy.py",
                },
                "records": [],
            }
            self._clean_policy_mtime = None
            self._clean_policy_by_scenario = {}
            return self._clean_policy_payload
        mtime = path.stat().st_mtime
        if self._clean_policy_payload is not None and self._clean_policy_mtime == mtime:
            return self._clean_policy_payload
        payload = json.loads(path.read_text(encoding="utf-8"))
        by_scenario: dict[str, dict] = {}
        for record in payload.get("records", []):
            if not isinstance(record, dict):
                continue
            scenario_id = str(record.get("scenario_id") or "")
            safe_scenario_id = str(record.get("safe_scenario_id") or "")
            if scenario_id:
                by_scenario[scenario_id] = record
            if safe_scenario_id:
                by_scenario[safe_scenario_id] = record
        self._clean_policy_payload = payload
        self._clean_policy_mtime = mtime
        self._clean_policy_by_scenario = by_scenario
        return payload

    def _with_clean_policy(self, record: dict) -> dict:
        if not record:
            return record
        scenario_id = str(record.get("resolved_scenario_id") or record.get("requested_scenario_id") or "")
        safe_scenario_id = str(record.get("safe_scenario_id") or _safe_key(scenario_id))
        policy = self._clean_policy_by_scenario.get(scenario_id) or self._clean_policy_by_scenario.get(safe_scenario_id)
        if not policy:
            return record
        enriched = dict(record)
        for key in [
            "dashboard_primary",
            "live_advisory_ready",
            "summary_research_only",
            "opf_bridge_candidate",
            "hidden_from_default",
            "data_readiness",
            "ev_station_count",
            "ev_count_bucket",
            "area_avg_stress_score",
            "area_avg_stress_bucket",
            "area_max_stress_score",
            "area_safe_scenario_count",
            "area_advisory_ready_count",
            "scenario_stress_bucket",
            "family_type",
            "opf_dashboard_usable",
            "bridge_status",
            "match_method",
            "opf_scenario_id",
        ]:
            if key in policy:
                enriched[key] = policy.get(key)
        return enriched

    def _load(self) -> dict:
        self._load_clean_policy()
        if not self.path.exists():
            self._payload = self._index_missing_payload()
            self._mtime = None
            self._by_region = {}
            self._by_region_scenario = {}
            self._by_region_safe = {}
            return self._payload
        mtime = self.path.stat().st_mtime
        if self._payload is not None and self._mtime == mtime:
            return self._payload
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        records = [record for record in payload.get("records", []) if isinstance(record, dict)]
        by_region: dict[str, list[dict]] = {}
        by_region_scenario: dict[tuple[str, str], dict] = {}
        by_region_safe: dict[tuple[str, str], dict] = {}
        for record in records:
            record = self._with_clean_policy(record)
            region_key = str(record.get("region_key") or "")
            scenario_id = str(record.get("resolved_scenario_id") or record.get("requested_scenario_id") or "")
            safe_scenario_id = str(record.get("safe_scenario_id") or _safe_key(scenario_id))
            if not region_key or not scenario_id:
                continue
            by_region.setdefault(region_key, []).append(record)
            by_region_scenario[(region_key, scenario_id)] = record
            by_region_safe[(region_key, safe_scenario_id)] = record
        for rows in by_region.values():
            rows.sort(key=self._record_sort_key)
        self._payload = payload
        self._mtime = mtime
        self._by_region = by_region
        self._by_region_scenario = by_region_scenario
        self._by_region_safe = by_region_safe
        return payload

    @staticmethod
    def _record_sort_key(record: dict) -> tuple:
        priority = {
            "support_backed": 10,
            "support_partial": 20,
            "summary_only": 30,
            "opf_proxy_control": 40,
            "static_topology_only": 50,
            "soft_or_proxy_pf": 60,
            "unsolved_or_invalid_pf": 90,
        }.get(str(record.get("status") or ""), 99)
        try:
            stress = -float(record.get("stress_max") or record.get("max_loading_percent") or 0)
        except Exception:
            stress = 0
        return (
            priority,
            stress,
            str(record.get("scenario_family") or ""),
            str(record.get("resolved_scenario_id") or record.get("requested_scenario_id") or ""),
        )

    @staticmethod
    def _candidate(record: dict) -> dict:
        return {
            "scenario_id": record.get("resolved_scenario_id") or record.get("requested_scenario_id"),
            "safe_scenario_id": record.get("safe_scenario_id"),
            "scenario_family": record.get("scenario_family"),
            "coverage_status": record.get("status"),
            "support_payload_available": bool(record.get("support_payload_available")),
            "safe_to_load": bool(record.get("safe_to_load")),
        }

    def summary(self) -> dict:
        payload = self._load()
        summary = dict(payload.get("summary") or {})
        clean_policy = self._load_clean_policy()
        summary.update({
            "index_version": payload.get("index_version"),
            "schema_version": payload.get("schema_version") or "final_twin.pf_support_coverage.v1",
            "coverage_index_exists": self.path.exists(),
            "build_command": "python scripts/build_pf_support_coverage_index.py",
            "clean_policy": clean_policy.get("summary") or {},
        })
        return summary

    def region_coverage(self, region_key: str) -> dict:
        payload = self._load()
        if not self.path.exists():
            return self.index_missing_coverage(region_key=region_key, scenario_id="")
        rows = self._by_region.get(str(region_key), [])
        return {
            "schema_version": payload.get("schema_version") or "final_twin.pf_support_coverage.v1",
            "status": "ok",
            "region_key": region_key,
            "record_count": len(rows),
            "generated_at": payload.get("summary", {}).get("generated_at"),
            "records": rows,
        }

    def index_missing_coverage(self, *, region_key: str, scenario_id: str) -> dict:
        return {
            "schema_version": "final_twin.pf_support_coverage.v1",
            "status": "index_missing",
            "safe_to_load": False,
            "support_payload_available": False,
            "region_key": region_key,
            "secondary_area_id": None,
            "requested_scenario_id": scenario_id,
            "resolved_scenario_id": None,
            "safe_scenario_id": None,
            "scenario_family": None,
            "scenario_truth_status": "unknown",
            "pf_converged": None,
            "label_valid": None,
            "label_valid_for_gnn": None,
            "qa_pass": None,
            "invalid_reason": "coverage_index_missing",
            "chunks": {
                "injections": {"available": False, "row_count": 0, "finite_value_count": 0, "chunk_count": 0, "missing_reason": "coverage_index_missing"},
                "pf_buses": {"available": False, "row_count": 0, "finite_value_count": 0, "chunk_count": 0, "missing_reason": "coverage_index_missing"},
                "pf_edges": {"available": False, "row_count": 0, "finite_value_count": 0, "chunk_count": 0, "missing_reason": "coverage_index_missing"},
            },
            "advisory_context": {
                "status": "unknown",
                "safe_for_live_advisory": False,
                "snapshot_id": None,
                "sequence_id": None,
                "match_status": "coverage_index_missing",
            },
            "candidate_count": 0,
            "candidates": [],
            "message": "PF support coverage index is missing. Run: python scripts/build_pf_support_coverage_index.py",
            "generated_at": None,
        }

    def coverage(self, region_key: str, scenario_id: str) -> dict:
        payload = self._load()
        if not self.path.exists():
            return self.index_missing_coverage(region_key=region_key, scenario_id=scenario_id)
        requested = str(scenario_id or "").strip()
        record = self._by_region_scenario.get((region_key, requested)) or self._by_region_safe.get((region_key, _safe_key(requested)))
        if record:
            return record
        resolved = self.resolve(region_key, requested)
        if resolved.get("coverage"):
            return resolved["coverage"]
        return {
            **self.index_missing_coverage(region_key=region_key, scenario_id=requested),
            "status": resolved.get("status") if resolved.get("status") in {"ambiguous", "unresolved"} else "unresolved",
            "candidate_count": resolved.get("candidate_count", 0),
            "candidates": resolved.get("candidates", []),
            "message": resolved.get("message") or f"Scenario {requested} was not found in coverage index for {region_key}.",
            "generated_at": payload.get("summary", {}).get("generated_at"),
        }

    def resolve(self, region_key: str, requested_scenario: str) -> dict:
        payload = self._load()
        requested = str(requested_scenario or "").strip()
        if not self.path.exists():
            return {
                "schema_version": "final_twin.scenario_resolver.v1",
                "status": "index_missing",
                "safe_to_load": False,
                "support_payload_available": False,
                "region_key": region_key,
                "requested_scenario_id": requested,
                "resolved_scenario_id": None,
                "candidate_count": 0,
                "candidates": [],
                "coverage": self.index_missing_coverage(region_key=region_key, scenario_id=requested),
                "message": "PF support coverage index is missing. Run: python scripts/build_pf_support_coverage_index.py",
            }
        rows = self._by_region.get(str(region_key), [])
        if not requested:
            return {
                "schema_version": "final_twin.scenario_resolver.v1",
                "status": "unresolved",
                "safe_to_load": False,
                "support_payload_available": False,
                "region_key": region_key,
                "requested_scenario_id": requested,
                "resolved_scenario_id": None,
                "candidate_count": 0,
                "candidates": [],
                "coverage": None,
                "message": "No scenario was requested.",
            }
        exact = [row for row in rows if str(row.get("resolved_scenario_id") or row.get("requested_scenario_id")) == requested]
        safe_exact = [row for row in rows if str(row.get("safe_scenario_id") or "") == _safe_key(requested)]
        requested_lower = requested.lower()
        family_exact = [row for row in rows if str(row.get("scenario_family") or "").lower() == requested_lower]
        family_contains = [
            row for row in rows
            if requested_lower and requested_lower in str(row.get("scenario_family") or "").lower()
        ]
        status = ""
        candidates = exact
        if exact:
            status = "exact"
        elif safe_exact:
            status = "safe_key_exact"
            candidates = safe_exact
        elif family_exact:
            candidates = family_exact
            status = "resolved" if len(candidates) == 1 else "ambiguous"
        elif family_contains:
            candidates = family_contains
            status = "resolved" if len(candidates) == 1 else "ambiguous"
        else:
            return {
                "schema_version": "final_twin.scenario_resolver.v1",
                "status": "unresolved",
                "safe_to_load": False,
                "support_payload_available": False,
                "region_key": region_key,
                "requested_scenario_id": requested,
                "resolved_scenario_id": None,
                "candidate_count": 0,
                "candidates": [],
                "coverage": None,
                "message": f"Scenario {requested} did not match a full scenario_id, safe chunk name, or scenario_family in {region_key}.",
                "generated_at": payload.get("summary", {}).get("generated_at"),
            }
        candidates = sorted(candidates, key=self._record_sort_key)
        if status == "ambiguous":
            return {
                "schema_version": "final_twin.scenario_resolver.v1",
                "status": "ambiguous",
                "safe_to_load": False,
                "support_payload_available": False,
                "region_key": region_key,
                "requested_scenario_id": requested,
                "resolved_scenario_id": None,
                "candidate_count": len(candidates),
                "candidates": [self._candidate(row) for row in candidates[:20]],
                "coverage": None,
                "message": f"Scenario family {requested} matched {len(candidates)} candidates in {region_key}; use a full scenario_id.",
                "generated_at": payload.get("summary", {}).get("generated_at"),
            }
        record = candidates[0]
        resolved_id = record.get("resolved_scenario_id") or record.get("requested_scenario_id")
        return {
            "schema_version": "final_twin.scenario_resolver.v1",
            "status": status,
            "coverage_status": record.get("status"),
            "safe_to_load": bool(record.get("safe_to_load")),
            "support_payload_available": bool(record.get("support_payload_available")),
            "region_key": region_key,
            "requested_scenario_id": requested,
            "resolved_scenario_id": resolved_id,
            "safe_scenario_id": record.get("safe_scenario_id"),
            "scenario_family": record.get("scenario_family"),
            "candidate_count": len(candidates),
            "candidates": [self._candidate(record)],
            "coverage": record,
            "message": "Scenario resolved exactly." if status == "exact" else f"Scenario {requested} resolved to {resolved_id}.",
            "generated_at": payload.get("summary", {}).get("generated_at"),
        }


class AreaCache:
    def __init__(self, policy_path: Path, max_areas: int = 8) -> None:
        self.policy_path = policy_path
        self.max_areas = max_areas
        self.policy = pd.read_csv(policy_path)
        self.area_to_root = {
            str(row.secondary_area_id): _normalize_project_path(row.keep_root)
            for row in self.policy.itertuples(index=False)
        }
        self.key_to_area = {_safe_key(area_id): area_id for area_id in self.area_to_root}
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._cache_lock = threading.RLock()
        self._scenario_payload_cache: OrderedDict[tuple[str, str], dict] = OrderedDict()
        self._advisory_bridge_cache: dict | None = None
        self.scenario_coverage_repository = ScenarioCoverageRepository(DEFAULT_PF_SUPPORT_COVERAGE)
        self.station_metadata = self._load_station_metadata(DEFAULT_STATION_METADATA)

    def _load_station_metadata(self, path: Path) -> dict[str, dict]:
        if not path.exists():
            return {}
        try:
            stations = pd.read_parquet(path)
        except ImportError as exc:
            print(
                "Warning: station metadata parquet could not be loaded because parquet support is missing. "
                "Run this server with .\\.venv\\Scripts\\python.exe or install pyarrow in the active Python. "
                f"Path: {path}. Details: {exc}",
                file=sys.stderr,
            )
            return {}
        except Exception as exc:
            print(
                f"Warning: station metadata parquet could not be loaded from {path}: {exc}",
                file=sys.stderr,
            )
            return {}
        keep_columns = [
            column for column in [
                "station_id",
                "uuid",
                "name",
                "address",
                "operator",
                "rating_text",
                "rating_value",
                "rating_count",
                "total_devices",
                "location_url",
                "connectors_json",
            ]
            if column in stations.columns
        ]
        metadata: dict[str, dict] = {}
        for row in stations[keep_columns].itertuples(index=False):
            record = row._asdict()
            station_id = str(record.get("station_id") or record.get("uuid") or "").strip()
            if not station_id:
                continue
            connectors = record.get("connectors_json")
            if isinstance(connectors, str) and connectors:
                try:
                    record["connectors"] = json.loads(connectors)
                except Exception:
                    record["connectors"] = []
            elif isinstance(connectors, list):
                record["connectors"] = connectors
            else:
                record["connectors"] = []
            metadata[station_id] = _jsonable(record)
        return metadata

    def _station_metadata_for_area(self, bundle: dict) -> dict[str, dict]:
        assets = bundle["topology"].get("electrical_nodes", pd.DataFrame())
        if assets.empty or not self.station_metadata:
            return {}
        ids: set[str] = set()
        for column in ["station_id", "asset_id", "electrical_node_id"]:
            if column in assets.columns:
                ids.update(str(value) for value in assets[column].dropna().astype(str).unique().tolist())
        return {station_id: self.station_metadata[station_id] for station_id in sorted(ids) if station_id in self.station_metadata}

    def _advisory_bridge(self) -> dict:
        if self._advisory_bridge_cache is not None:
            return self._advisory_bridge_cache
        if not DEFAULT_ADVISORY_SNAPSHOT_BRIDGE.exists():
            self._advisory_bridge_cache = {
                "bridge_version": "final_twin_advisory_snapshot_bridge_v1",
                "generated_at": None,
                "mappings": [],
                "unmatched": [],
                "error": "bridge_manifest_missing",
                "message": f"Run scripts/build_final_twin_advisory_snapshot_bridge.py to generate {DEFAULT_ADVISORY_SNAPSHOT_BRIDGE}",
            }
            return self._advisory_bridge_cache
        self._advisory_bridge_cache = json.loads(DEFAULT_ADVISORY_SNAPSHOT_BRIDGE.read_text(encoding="utf-8"))
        return self._advisory_bridge_cache

    def advisory_context(self, region_key: str, scenario_id: str) -> dict:
        bridge = self._advisory_bridge()
        requested = str(scenario_id or "").strip()
        requested_safe = _safe_key(requested)
        try:
            area_id = self.get_area_id(region_key)
        except Exception:
            area_id = ""
        mappings = bridge.get("mappings") or []
        region_matches = [
            item for item in mappings
            if str(item.get("region_key") or "") == str(region_key)
            or str(item.get("secondary_area_id") or "") == str(area_id)
        ]
        exact = [
            item for item in region_matches
            if str(item.get("scenario_id") or "") == requested
            or _safe_key(str(item.get("scenario_id") or "")) == requested_safe
        ]
        if exact:
            item = dict(exact[0])
            item.update({
                "schema_version": "final_twin.advisory_context.v1",
                "status": "available",
                "requested_scenario_id": requested,
                "requested_region_key": region_key,
                "area_id": item.get("secondary_area_id"),
                "message": "Exact dashboard scenario_id matched an advisory runtime sequence_id.",
                "bridge_generated_at": bridge.get("generated_at"),
            })
            return item
        unmatched = bridge.get("unmatched") or []
        unmatched_exact = [
            item for item in unmatched
            if (str(item.get("region_key") or "") == str(region_key) or str(item.get("secondary_area_id") or "") == str(area_id))
            and (str(item.get("scenario_id") or "") == requested or _safe_key(str(item.get("scenario_id") or "")) == requested_safe)
        ]
        reason = unmatched_exact[0].get("match_status") if unmatched_exact else bridge.get("error") or "missing_exact_mapping"
        return {
            "schema_version": "final_twin.advisory_context.v1",
            "status": "missing",
            "requested_region_key": region_key,
            "requested_scenario_id": requested,
            "region_key": region_key,
            "secondary_area_id": area_id or None,
            "snapshot_id": None,
            "sequence_id": None,
            "source_kind": "advisory_training_sequence_manifest",
            "match_status": reason,
            "safe_for_live_advisory": False,
            "bridge_generated_at": bridge.get("generated_at"),
            "message": "No exact advisory runtime sequence mapping exists for this selected dashboard scenario.",
        }

    def get_area_id(self, region_key: str) -> str:
        area_id = self.key_to_area.get(region_key)
        if not area_id:
            raise KeyError(f"Unknown region key: {region_key}")
        return area_id

    def get_area_bundle(self, region_key: str) -> dict:
        area_id = self.get_area_id(region_key)
        with self._cache_lock:
            if area_id in self._cache:
                self._cache.move_to_end(area_id)
                return self._cache[area_id]
            bundle = self._load_area(area_id)
            self._cache[area_id] = bundle
            while len(self._cache) > self.max_areas:
                self._cache.popitem(last=False)
            return bundle

    def _load_area(self, area_id: str) -> dict:
        solver_root = self.area_to_root[area_id]
        if not (solver_root / "labels.parquet").exists():
            return self._load_static_area(area_id, solver_root)
        topology_root = _matching_topology_root(solver_root)
        scenario_root = _matching_scenario_root(solver_root)
        area_ids = [area_id]

        labels = pd.read_parquet(solver_root / "labels.parquet")
        labels = labels[labels["secondary_area_id"].astype(str) == area_id].copy()
        node_labels = pd.read_parquet(solver_root / "pf_node_labels.parquet")
        node_labels = node_labels[node_labels["secondary_area_id"].astype(str) == area_id].copy()
        edge_labels = pd.read_parquet(solver_root / "pf_edge_labels.parquet")
        edge_labels = edge_labels[edge_labels["secondary_area_id"].astype(str) == area_id].copy()
        per_step = pd.read_parquet(solver_root / "per_step_summary.parquet")
        per_step = per_step[per_step["secondary_area_id"].astype(str) == area_id].copy()
        margins = pd.read_parquet(solver_root / "timeseries_margins.parquet")
        margins = margins[margins["secondary_area_id"].astype(str) == area_id].copy()
        ladder = pd.read_parquet(solver_root / "boundary_ladder_summary.parquet")
        ladder = ladder[ladder["secondary_area_id"].astype(str) == area_id].copy()

        topology = _slice_tables(_load_topology_tables(topology_root, area_ids), area_id)
        scenarios = _slice_tables(_load_scenario_tables(scenario_root, area_ids), area_id)

        return {
            "area_id": area_id,
            "solver_root": solver_root,
            "topology_root": topology_root,
            "scenario_root": scenario_root,
            "labels": labels,
            "node_labels": node_labels,
            "edge_labels": edge_labels,
            "per_step": per_step,
            "margins": margins,
            "ladder": ladder,
            "topology": topology,
            "scenarios": scenarios,
        }

    def _static_region_root(self, area_id: str) -> Path:
        region_key = _safe_key(area_id)
        candidates = [
            FINAL_TWIN_STATIC_BUNDLE_ROOT / "regions" / region_key,
            PROJECT_ROOT / "dashboard" / "dist" / "data" / "final-twin-v3" / "regions" / region_key,
            PROJECT_ROOT / "archive" / "dashboard_data" / "final-twin-v3_20260523T000047Z" / "regions" / region_key,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No parquet source or static dashboard chunk exists for {area_id}")

    def _read_static_table(self, root: Path, filename: str) -> pd.DataFrame:
        path = root / filename
        if not path.exists():
            return pd.DataFrame()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return pd.DataFrame()
        return pd.DataFrame(data if isinstance(data, list) else [])

    def _read_area_parquet(self, path: Path, area_id: str, scenario_id: str | None = None) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        filters = [("secondary_area_id", "==", area_id)]
        if scenario_id:
            filters.append(("scenario_id", "==", scenario_id))
        try:
            return pd.read_parquet(path, filters=filters)
        except Exception:
            frame = pd.read_parquet(path)
            if "secondary_area_id" in frame.columns:
                frame = frame[frame["secondary_area_id"].astype(str) == str(area_id)].copy()
            if scenario_id and "scenario_id" in frame.columns:
                frame = frame[frame["scenario_id"].astype(str) == str(scenario_id)].copy()
            return frame

    def _scenario_base_payload(self, region_key: str, safe_scenario_id: str) -> dict:
        area_id = self.get_area_id(region_key)
        solver_root = self.area_to_root[area_id]
        labels_path = solver_root / "labels.parquet"
        if not labels_path.exists():
            raise RuntimeError("PF parquet source is unavailable locally.")
        labels = self._read_area_parquet(labels_path, area_id)
        scenario_resolution = self._resolve_scenario_id(labels, safe_scenario_id)
        scenario_id = scenario_resolution.get("resolved_scenario_id") or ""
        if not scenario_id:
            raise KeyError(scenario_resolution.get("warning") or f"Unknown scenario {safe_scenario_id} for {region_key}")
        label = labels[labels["scenario_id"].astype(str) == str(scenario_id)].copy()
        margins = self._read_area_parquet(solver_root / "timeseries_margins.parquet", area_id, scenario_id)
        per_step = self._read_area_parquet(solver_root / "per_step_summary.parquet", area_id, scenario_id)
        metric_source = margins if not margins.empty else per_step
        metrics = metric_source.rename(columns={"time_index": "step"}).copy() if not metric_source.empty else pd.DataFrame()
        metric_rows = _records(metrics)
        step_values: list[int] = []
        if not metrics.empty and "step" in metrics:
            step_values = pd.to_numeric(metrics["step"], errors="coerce").dropna().astype(int).tolist()
        total_steps = (max(step_values) + 1) if step_values else 48
        chunk_sizes = {"injections": 4, "pf_buses": 1, "pf_edges": 1}
        return {
            "scenario_id": scenario_id,
            "ukpn_region_id": area_id,
            "secondary_area_id": area_id,
            "scenario_summary": _records(label)[0] if not label.empty else {},
            "step_totals": [],
            "node_step_loads": [],
            "asset_step_loads": [],
            "injection_component_totals": [],
            "ev_session_replay": {},
            "bus_step_results": [],
            "line_step_results": [],
            "trafo_step_results": [],
            "line_topology_index": [],
            "metric_scopes": {
                "scenario_global": {
                    "scenario_total_injection_series": [],
                    "scenario_worst_loading_series": [{
                        "step": row.get("step"),
                        "loading_percent": max(
                            _number_from_text(row.get("max_line_loading_percent")) or 0,
                            _number_from_text(row.get("max_trafo_loading_percent")) or 0,
                        ),
                        "max_line_loading_percent": row.get("max_line_loading_percent"),
                        "max_trafo_loading_percent": row.get("max_trafo_loading_percent"),
                        "min_v_pu": row.get("min_v_pu", row.get("v_min_pu")),
                    } for row in metric_rows],
                    "scenario_voltage_series": [{
                        "step": row.get("step"),
                        "min_v_pu": row.get("min_v_pu", row.get("v_min_pu")),
                    } for row in metric_rows],
                    "scenario_stress_score_series": [{
                        "step": row.get("step"),
                        "stress_score": row.get("stress_score"),
                    } for row in metric_rows],
                    "scenario_headroom_series": [{
                        "step": row.get("step"),
                        "headroom_percent": row.get("margin_line"),
                    } for row in metric_rows],
                    "critical_element_id": label.iloc[0].get("critical_element_id") if not label.empty else None,
                    "critical_element_type": label.iloc[0].get("critical_element_type") if not label.empty else None,
                    "critical_step": label.iloc[0].get("critical_time_index") if not label.empty else None,
                },
                "metadata": {
                    "topology_source": "pylovo_backbone_uprn_simbench",
                    "secondary_area_id": area_id,
                    "scenario_family": label.iloc[0].get("scenario_family") if not label.empty else None,
                    "phase4_snapshot_id": "pf_surrogate_v2_full6700_b50",
                    "screening_label_not_operational_approval": True,
                    "source_truth_caveat": "Representative UKPN/LPN anchored synthetic LV topology; not hidden UKPN cable truth.",
                },
            },
            "raw_tables": {
                "injection_timeseries_rows": 0,
                "note": "Heavy selected-scenario rows are served by lazy detail endpoints: injections, pf-buses, and pf-edges.",
            },
            "detail_endpoints": {
                "injections": "scenario-loads/{safe_scenario_id}/injections",
                "pf_buses": "scenario-loads/{safe_scenario_id}/pf-buses",
                "pf_edges": "scenario-loads/{safe_scenario_id}/pf-edges",
            },
            "detail_chunking": {
                "total_steps": int(total_steps),
                "chunk_strategy": "logical_parts",
                "why": "Base metadata is lightweight; complete detail rows are served by logical part endpoints for stable production loading.",
                "parts": {
                    name: {
                        "steps_per_chunk": int(size),
                        "chunk_count": int((total_steps + size - 1) // size) if total_steps else 0,
                    }
                    for name, size in chunk_sizes.items()
                },
            },
            "scenario_resolution": scenario_resolution,
            "requested_scenario_id": safe_scenario_id,
        }

    def _load_static_area(self, area_id: str, solver_root: Path) -> dict:
        static_root = self._static_region_root(area_id)
        assets = self._read_static_table(static_root, "assets.json")
        nodes = self._read_static_table(static_root, "nodes.json")
        cables = self._read_static_table(static_root, "cables.json")
        edges = self._read_static_table(static_root, "edges.json")
        transformers = self._read_static_table(static_root, "transformers.json")
        scenarios = self._read_static_table(static_root, "scenarios.json")
        service_terminals = assets.copy()
        electrical_nodes = pd.concat([nodes, assets], ignore_index=True, sort=False) if not assets.empty else nodes
        electrical_edges = edges if not edges.empty else cables
        empty = pd.DataFrame()
        return {
            "area_id": area_id,
            "solver_root": solver_root,
            "topology_root": static_root,
            "scenario_root": static_root,
            "static_only": True,
            "static_caveat": "PF parquet source is unavailable locally; using static dashboard topology chunk only.",
            "labels": empty,
            "node_labels": empty,
            "edge_labels": empty,
            "per_step": empty,
            "margins": empty,
            "ladder": empty,
            "topology": {
                "electrical_nodes": electrical_nodes,
                "electrical_edges": electrical_edges,
                "transformer_links": transformers,
                "service_terminals": service_terminals,
            },
            "scenarios": {
                "scenario_manifest": scenarios,
                "injection_timeseries": empty,
            },
        }

    def area_detail(self, region_key: str) -> dict:
        bundle = self.get_area_bundle(region_key)
        if bundle.get("static_only"):
            topology = bundle["topology"]
            payload = {
                "area_id": bundle["area_id"],
                "table_counts": {
                    "electrical_nodes": int(len(topology.get("electrical_nodes", pd.DataFrame()))),
                    "electrical_edges": int(len(topology.get("electrical_edges", pd.DataFrame()))),
                    "transformer_links": int(len(topology.get("transformer_links", pd.DataFrame()))),
                    "service_terminals": int(len(topology.get("service_terminals", pd.DataFrame()))),
                    "labels": 0,
                    "pf_node_labels": 0,
                    "pf_edge_labels": 0,
                },
                "tables": {"topology": {}, "scenario": {}},
                "quality": {"static_only": True, "caveat": bundle.get("static_caveat")},
                "station_metadata_by_id": self._station_metadata_for_area(bundle),
                "station_metadata_source": str(DEFAULT_STATION_METADATA),
            }
            return payload
        payload = _area_detail_payload(
            solver_root=bundle["solver_root"],
            topology_root=bundle["topology_root"],
            scenario_root=bundle["scenario_root"],
            labels=bundle["labels"],
            node_labels=bundle["node_labels"],
            edge_labels=bundle["edge_labels"],
            per_step=bundle["per_step"],
            margins=bundle["margins"],
            ladder=bundle["ladder"],
            topology=bundle["topology"],
            scenarios=bundle["scenarios"],
            detail_mode="full",
        )
        payload["station_metadata_by_id"] = self._station_metadata_for_area(bundle)
        payload["station_metadata_source"] = str(DEFAULT_STATION_METADATA)
        return _compact_area_detail_payload(payload)

    def scenario_load(self, region_key: str, safe_scenario_id: str) -> dict:
        return self._scenario_payload(region_key, safe_scenario_id, detail_level="base")

    def scenario_load_part(self, region_key: str, safe_scenario_id: str, part: str, chunk_index: int | None = None) -> dict:
        payload = self._scenario_payload(region_key, safe_scenario_id, detail_level="full")
        chunk_steps = {"injections": 4, "pf-buses": 1, "pf-edges": 1}
        step_size = chunk_steps.get(part)
        step_start = chunk_index * step_size if chunk_index is not None and step_size else None
        step_end = step_start + step_size if step_start is not None and step_size else None
        def step_slice(rows: list[dict]) -> list[dict]:
            if step_start is None:
                return rows
            return [
                row for row in rows
                if step_start <= int(float(row.get("step", row.get("time_index", -1)) or -1)) < step_end
            ]
        if part == "injections":
            return {
                "scenario_id": payload.get("scenario_id"),
                "part": part,
                "chunk_index": chunk_index,
                "step_start": step_start,
                "step_end": step_end,
                "asset_step_loads": step_slice(payload.get("asset_step_loads", [])),
                "injection_component_totals": step_slice(payload.get("injection_component_totals", [])),
                "ev_session_replay": payload.get("ev_session_replay", {}) if chunk_index in {None, 0} else {},
                "raw_tables": {
                    "injection_timeseries_rows": payload.get("raw_tables", {}).get("injection_timeseries_rows", 0),
                    "injection_timeseries_served_as": payload.get("raw_tables", {}).get("injection_timeseries_served_as"),
                },
            }
        if part == "pf-buses":
            return {
                "scenario_id": payload.get("scenario_id"),
                "part": part,
                "chunk_index": chunk_index,
                "step_start": step_start,
                "step_end": step_end,
                "bus_step_results": step_slice(payload.get("bus_step_results", [])),
            }
        if part == "pf-edges":
            return {
                "scenario_id": payload.get("scenario_id"),
                "part": part,
                "chunk_index": chunk_index,
                "step_start": step_start,
                "step_end": step_end,
                "line_step_results": step_slice(payload.get("line_step_results", [])),
                "trafo_step_results": step_slice(payload.get("trafo_step_results", [])),
                "line_topology_index": payload.get("line_topology_index", []) if chunk_index in {None, 0} else [],
            }
        raise KeyError(f"Unknown scenario-load part: {part}")

    def _resolve_scenario_id(self, labels: pd.DataFrame, requested_scenario: str) -> dict:
        requested = str(requested_scenario or "").strip()
        requested_safe = _safe_key(requested)
        scenario_ids = [str(value) for value in labels["scenario_id"].dropna().astype(str).unique().tolist()]
        exact = [value for value in scenario_ids if value == requested or _safe_key(value) == requested_safe]
        if exact:
            return {
                "status": "exact" if exact[0] == requested else "safe_key_exact",
                "requested_scenario_id": requested,
                "resolved_scenario_id": exact[0],
                "candidate_count": len(exact),
                "ambiguity": False,
                "warning": "",
            }

        family_matches: list[str] = []
        if "scenario_family" in labels.columns:
            scoped = labels[labels["scenario_family"].astype(str).str.lower().eq(requested.lower())].copy()
            if scoped.empty:
                scoped = labels[
                    labels["scenario_family"].astype(str).str.lower().str.contains(requested.lower(), regex=False, na=False)
                ].copy()
            if not scoped.empty:
                sort_cols = [column for column in ["stress_max", "max_loading_percent"] if column in scoped.columns]
                if sort_cols:
                    scoped = scoped.sort_values(sort_cols, ascending=[False] * len(sort_cols))
                family_matches = [str(value) for value in scoped["scenario_id"].dropna().astype(str).unique().tolist()]

        if family_matches:
            return {
                "status": "ambiguous_resolved" if len(family_matches) > 1 else "resolved",
                "requested_scenario_id": requested,
                "resolved_scenario_id": family_matches[0],
                "candidate_count": len(family_matches),
                "ambiguity": len(family_matches) > 1,
                "warning": (
                    f"Scenario family {requested} matched {len(family_matches)} candidates; using {family_matches[0]}."
                ) if len(family_matches) > 1 else f"Scenario family {requested} resolved to {family_matches[0]}.",
                "candidates": family_matches[:8],
            }

        return {
            "status": "unresolved",
            "requested_scenario_id": requested,
            "resolved_scenario_id": "",
            "candidate_count": 0,
            "ambiguity": False,
            "warning": f"Scenario {requested} did not match a full scenario_id or scenario_family.",
        }

    def _scenario_payload(self, region_key: str, safe_scenario_id: str, *, detail_level: str) -> dict:
        cache_key = (region_key, safe_scenario_id)
        if detail_level == "full" and cache_key in self._scenario_payload_cache:
            self._scenario_payload_cache.move_to_end(cache_key)
            return self._scenario_payload_cache[cache_key]
        if detail_level == "base":
            return self._scenario_base_payload(region_key, safe_scenario_id)
        bundle = self.get_area_bundle(region_key)
        if bundle.get("static_only"):
            raise RuntimeError(bundle.get("static_caveat") or "PF parquet source is unavailable locally.")
        labels = bundle["labels"]
        scenario_resolution = self._resolve_scenario_id(labels, safe_scenario_id)
        scenario_id = scenario_resolution.get("resolved_scenario_id") or ""
        if not scenario_id:
            raise KeyError(scenario_resolution.get("warning") or f"Unknown scenario {safe_scenario_id} for {region_key}")
        if detail_level == "base":
            # Production path: the browser first asks for scenario metadata, then
            # lazily asks for the heavy injection/bus/edge rows.  Building the
            # full payload here and stripping it afterwards caused 8-10 second
            # base requests and transient Caddy 502s on the 8 GiB droplet.
            label = labels[labels["scenario_id"].astype(str) == str(scenario_id)].copy()
            metric_source = bundle["margins"]
            if metric_source is None or metric_source.empty:
                metric_source = bundle["per_step"]
            metrics = pd.DataFrame()
            if metric_source is not None and not metric_source.empty:
                metrics = metric_source[metric_source["scenario_id"].astype(str) == str(scenario_id)].rename(
                    columns={"time_index": "step"}
                ).copy()
            metric_rows = _records(metrics)
            step_values: list[int] = []
            if not metrics.empty and "step" in metrics:
                step_values = pd.to_numeric(metrics["step"], errors="coerce").dropna().astype(int).tolist()
            total_steps = (max(step_values) + 1) if step_values else 48
            chunk_sizes = {"injections": 4, "pf_buses": 1, "pf_edges": 1}
            payload = {
                "scenario_id": scenario_id,
                "ukpn_region_id": bundle["area_id"],
                "secondary_area_id": bundle["area_id"],
                "scenario_summary": _records(label)[0] if not label.empty else {},
                "step_totals": [],
                "node_step_loads": [],
                "asset_step_loads": [],
                "injection_component_totals": [],
                "ev_session_replay": {},
                "bus_step_results": [],
                "line_step_results": [],
                "trafo_step_results": [],
                "line_topology_index": [],
                "metric_scopes": {
                    "scenario_global": {
                        "scenario_total_injection_series": [],
                        "scenario_worst_loading_series": [{
                            "step": row.get("step"),
                            "loading_percent": max(
                                _number_from_text(row.get("max_line_loading_percent")) or 0,
                                _number_from_text(row.get("max_trafo_loading_percent")) or 0,
                            ),
                            "max_line_loading_percent": row.get("max_line_loading_percent"),
                            "max_trafo_loading_percent": row.get("max_trafo_loading_percent"),
                            "min_v_pu": row.get("min_v_pu", row.get("v_min_pu")),
                        } for row in metric_rows],
                        "scenario_voltage_series": [{
                            "step": row.get("step"),
                            "min_v_pu": row.get("min_v_pu", row.get("v_min_pu")),
                        } for row in metric_rows],
                        "scenario_stress_score_series": [{
                            "step": row.get("step"),
                            "stress_score": row.get("stress_score"),
                        } for row in metric_rows],
                        "scenario_headroom_series": [{
                            "step": row.get("step"),
                            "headroom_percent": row.get("margin_line"),
                        } for row in metric_rows],
                        "critical_element_id": label.iloc[0].get("critical_element_id") if not label.empty else None,
                        "critical_element_type": label.iloc[0].get("critical_element_type") if not label.empty else None,
                        "critical_step": label.iloc[0].get("critical_time_index") if not label.empty else None,
                    },
                    "metadata": {
                        "topology_source": "pylovo_backbone_uprn_simbench",
                        "secondary_area_id": bundle["area_id"],
                        "scenario_family": label.iloc[0].get("scenario_family") if not label.empty else None,
                        "phase4_snapshot_id": "pf_surrogate_v2_full6700_b50",
                        "screening_label_not_operational_approval": True,
                        "source_truth_caveat": "Representative UKPN/LPN anchored synthetic LV topology; not hidden UKPN cable truth.",
                    },
                },
                "raw_tables": {
                    "injection_timeseries_rows": 0,
                    "note": "Heavy selected-scenario rows are served by lazy detail endpoints: injections, pf-buses, and pf-edges.",
                },
                "detail_endpoints": {
                    "injections": "scenario-loads/{safe_scenario_id}/injections",
                    "pf_buses": "scenario-loads/{safe_scenario_id}/pf-buses",
                    "pf_edges": "scenario-loads/{safe_scenario_id}/pf-edges",
                },
                "detail_chunking": {
                    "total_steps": int(total_steps),
                    "chunk_strategy": "logical_parts",
                    "why": "Base metadata is lightweight; complete detail rows are served by logical part endpoints for stable production loading.",
                    "parts": {
                        name: {
                            "steps_per_chunk": int(size),
                            "chunk_count": int((total_steps + size - 1) // size) if total_steps else 0,
                        }
                        for name, size in chunk_sizes.items()
                    },
                },
                "scenario_resolution": scenario_resolution,
                "requested_scenario_id": safe_scenario_id,
            }
            return payload
        payload = _scenario_load_payload(
            area_id=bundle["area_id"],
            scenario_id=scenario_id,
            labels=labels,
            node_labels=bundle["node_labels"],
            edge_labels=bundle["edge_labels"],
            per_step=bundle["per_step"],
            margins=bundle["margins"],
            injections=bundle["scenarios"].get("injection_timeseries", pd.DataFrame()),
            detail_level=detail_level,
        )
        payload["scenario_resolution"] = scenario_resolution
        payload["requested_scenario_id"] = safe_scenario_id
        if detail_level == "full":
            self._scenario_payload_cache[cache_key] = payload
            while len(self._scenario_payload_cache) > 4:
                self._scenario_payload_cache.popitem(last=False)
        return payload

    def coverage(self) -> dict:
        return {
            "policy_path": str(self.policy_path),
            "area_count": len(self.area_to_root),
            "unique_roots": int(self.policy["keep_root"].nunique()),
            "worker_count": int(self.policy["worker_id"].nunique()) if "worker_id" in self.policy else None,
            "sample": _records(self.policy.head(10)),
        }

    def scenario_coverage_summary(self) -> dict:
        return self.scenario_coverage_repository.summary()

    def region_scenario_coverage(self, region_key: str) -> dict:
        return self.scenario_coverage_repository.region_coverage(region_key)

    def resolve_scenario_with_coverage(self, region_key: str, requested_scenario: str) -> dict:
        return self.scenario_coverage_repository.resolve(region_key, requested_scenario)

    def scenario_coverage(self, region_key: str, scenario_id: str) -> dict:
        return self.scenario_coverage_repository.coverage(region_key, scenario_id)


def _compact_area_detail_payload(payload: dict) -> dict:
    """Keep area-detail useful and browser-safe.

    Full PF node/edge/injection rows are served through scenario-load endpoints.
    Area detail is a catalog/QA/preview endpoint, so very long provenance fields
    are summarized here to avoid local socket resets and UI text overflow.
    """
    def compact_value(value):
        if isinstance(value, str) and len(value) > 260:
            return f"{value[:260]}... [truncated in area-detail preview; open scenario detail for full value]"
        if isinstance(value, list):
            return value[:40] + ([f"... {len(value) - 40} more"] if len(value) > 40 else [])
        if isinstance(value, dict):
            return {key: compact_value(val) for key, val in value.items()}
        return value

    def compact_rows(rows, max_rows=80):
        return [{key: compact_value(value) for key, value in row.items()} for row in (rows or [])[:max_rows]]

    tables = payload.get("tables") or {}
    if tables:
        if "labels" in tables:
            tables["labels"] = compact_rows(tables["labels"], 20)
        if "boundary_ladder_summary" in tables:
            tables["boundary_ladder_summary"] = compact_rows(tables["boundary_ladder_summary"], 10)
        for group in ["topology", "scenario"]:
            group_tables = tables.get(group) or {}
            for name, rows in list(group_tables.items()):
                max_rows = 40 if group == "topology" else 20
                group_tables[name] = compact_rows(rows, max_rows)
        tables["preview_note"] = (
            "Area detail contains QA and preview rows. Full injection/PF rows are lazy-loaded "
            "from selected scenario chunks so the operator UI remains responsive."
        )
    return payload


def _session_permissions(session: dict | None) -> set[str]:
    if not session:
        return set()
    role = str(session.get("role") or "")
    permissions = set(session.get("permissions") or ROLE_PERMISSIONS.get(role, set()))
    return permissions


def _session_has_permission(session: dict | None, permission: str) -> bool:
    permissions = _session_permissions(session)
    return "*" in permissions or permission in permissions


def _session_can_read_raw(session: dict | None) -> bool:
    return _session_has_permission(session, "read:raw")


def _session_can_see_local_paths(session: dict | None) -> bool:
    role = str((session or {}).get("role") or "")
    return role in {"admin", "researcher"}


def _is_present(value) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    if isinstance(value, str):
        cleaned = value.strip()
        return bool(cleaned) and cleaned.lower() not in {"n/a", "na", "none", "nan", "null", "unknown"}
    return True


def _first_present(record: dict | None, keys: list[str]):
    if not record:
        return None
    for key in keys:
        value = record.get(key)
        if _is_present(value):
            return value
    return None


def _number_from_text(value) -> float | None:
    if not _is_present(value):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        parsed = float(value)
        return parsed if pd.notna(parsed) else None
    match = re.search(r"-?\d+(?:\.\d+)?", str(value).replace(",", ""))
    if not match:
        return None
    parsed = float(match.group(0))
    return parsed if pd.notna(parsed) else None


def _is_zero_number(value) -> bool:
    parsed = _number_from_text(value)
    return parsed is not None and abs(parsed) < 1e-9


def _field(key: str, label: str, value, *, unit: str | None = None, precision: int | None = None) -> dict | None:
    if not _is_present(value):
        return None
    display_value = value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if precision is not None:
            display_value = round(float(value), precision)
    field = {"key": key, "label": label, "value": display_value}
    if unit:
        field["unit"] = unit
    return field


def _append_field(fields: list[dict], key: str, label: str, value, *, unit: str | None = None, precision: int | None = None) -> None:
    item = _field(key, label, value, unit=unit, precision=precision)
    if item:
        fields.append(item)


def _frame_to_records(frame: pd.DataFrame | None, limit: int = 48) -> list[dict]:
    if frame is None or frame.empty:
        return []
    return _records(frame.head(limit))


def _step_value(row: dict) -> int | None:
    for key in ["step", "time_index"]:
        try:
            return int(float(row.get(key)))
        except Exception:
            continue
    return None


def _matches_any(row: dict, columns: list[str], values: set[str]) -> bool:
    for column in columns:
        value = row.get(column)
        if _is_present(value) and str(value) in values:
            return True
    return False


def _matching_frame_rows(frame: pd.DataFrame, columns: list[str], values: set[str]) -> pd.DataFrame:
    if frame is None or frame.empty or not values:
        return pd.DataFrame()
    mask = pd.Series(False, index=frame.index)
    for column in columns:
        if column in frame.columns:
            mask = mask | frame[column].astype(str).isin(values)
    return frame[mask].copy()


def _find_first_record(frame: pd.DataFrame, columns: list[str], object_id: str) -> dict | None:
    if frame is None or frame.empty:
        return None
    object_text = str(object_id)
    for column in columns:
        if column not in frame.columns:
            continue
        matched = frame[frame[column].astype(str).eq(object_text)]
        if not matched.empty:
            return matched.iloc[0].to_dict()
    return None


def _find_object_record(bundle: dict, object_type: str, object_id: str) -> tuple[str, dict | None, str | None]:
    requested = str(object_type or "").strip().lower().replace("-", "_")
    topology = bundle.get("topology", {})
    nodes = topology.get("electrical_nodes", pd.DataFrame())
    edges = topology.get("electrical_edges", pd.DataFrame())
    transformers = topology.get("transformer_links", pd.DataFrame())
    service_terminals = topology.get("service_terminals", pd.DataFrame())

    if requested in {"grid_node", "node", "bus"}:
        record = _find_first_record(nodes, [
            "electrical_node_id",
            "synthetic_bus_id",
            "simbench_node_id",
            "node_id",
            "station_id",
        ], object_id)
        return "grid_node", record, "electrical_nodes" if record else None

    if requested in {"ev_station", "asset", "public_ev_station"}:
        for frame, table_name in [(service_terminals, "service_terminals"), (nodes, "electrical_nodes")]:
            record = _find_first_record(frame, [
                "station_id",
                "asset_id",
                "synthetic_asset_placement_id",
                "electrical_node_id",
                "synthetic_bus_id",
                "asset_pcc_synthetic_bus_id",
                "simbench_node_id",
            ], object_id)
            if record:
                return "ev_station", record, table_name
        return "ev_station", None, None

    if requested in {"service_terminal", "terminal", "depot"}:
        for frame, table_name in [(service_terminals, "service_terminals"), (nodes, "electrical_nodes")]:
            record = _find_first_record(frame, [
                "service_terminal_id",
                "asset_id",
                "station_id",
                "synthetic_asset_placement_id",
                "electrical_node_id",
                "synthetic_bus_id",
                "simbench_node_id",
            ], object_id)
            if record:
                return "service_terminal", record, table_name
        return "service_terminal", None, None

    if requested in {"transformer", "trafo", "transformer_link"}:
        record = _find_first_record(transformers, [
            "synthetic_transformer_link_id",
            "transformer_id",
            "trafo_ref",
            "line_ref",
            "synthetic_cable_id",
        ], object_id)
        if record:
            return "transformer", record, "transformer_links"
        record = _find_first_record(edges, [
            "synthetic_transformer_link_id",
            "synthetic_cable_id",
            "electrical_edge_id",
            "edge_id",
        ], object_id)
        return "transformer", record, "electrical_edges" if record else None

    if requested in {"edge", "cable", "line"}:
        record = _find_first_record(edges, [
            "electrical_edge_id",
            "synthetic_cable_id",
            "edge_id",
            "line_ref",
            "service_edge_id",
        ], object_id)
        if record and "transformer" in str(record.get("element_type") or record.get("edge_type") or "").lower():
            return "transformer", record, "electrical_edges"
        return "edge", record, "electrical_edges" if record else None

    if requested in {"area", "region"}:
        return "area", {"secondary_area_id": bundle.get("area_id")}, "area"

    if requested in {"scenario"}:
        return "scenario", {"scenario_id": object_id}, "scenario"

    return requested or "object", None, None


def _object_id_values(record: dict | None, object_id: str) -> set[str]:
    values = {str(object_id)}
    for key in [
        "electrical_node_id",
        "synthetic_bus_id",
        "simbench_node_id",
        "node_id",
        "station_id",
        "asset_id",
        "asset_pcc_synthetic_bus_id",
        "service_terminal_id",
        "synthetic_asset_placement_id",
        "electrical_edge_id",
        "synthetic_cable_id",
        "synthetic_transformer_link_id",
        "transformer_id",
        "line_ref",
        "trafo_ref",
        "service_edge_id",
    ]:
        value = record.get(key) if record else None
        if _is_present(value):
            values.add(str(value))
    return values


def _station_metadata_for_record(cache: AreaCache, record: dict | None, object_id: str) -> dict | None:
    if not cache.station_metadata:
        return None
    for value in _object_id_values(record, object_id):
        if value in cache.station_metadata:
            return cache.station_metadata[value]
    return None


def _connector_summary(station_metadata: dict | None) -> dict:
    connectors = station_metadata.get("connectors") if station_metadata else []
    if not isinstance(connectors, list):
        connectors = []
    connector_types: set[str] = set()
    max_kw = None
    for connector in connectors:
        if not isinstance(connector, dict):
            continue
        raw = connector.get("raw") if isinstance(connector.get("raw"), dict) else {}
        for key in ["connector_type", "type", "socket", "connector", "standard", "power_type"]:
            value = connector.get(key) or raw.get(key)
            if _is_present(value):
                connector_types.add(str(value))
        for key in ["rated_kw", "max_kw", "power_kw", "rating_kw", "power"]:
            parsed = _number_from_text(connector.get(key))
            if parsed is None:
                continue
            max_kw = parsed if max_kw is None else max(max_kw, parsed)
        for key in ["max_electric_power", "rated_w", "power_w"]:
            parsed = _number_from_text(connector.get(key) or raw.get(key))
            if parsed is None:
                continue
            if parsed > 1000:
                parsed = parsed / 1000.0
            max_kw = parsed if max_kw is None else max(max_kw, parsed)
    return {
        "connector_count": len(connectors),
        "connector_types": sorted(connector_types),
        "max_connector_kw": max_kw,
    }


def _scenario_subset_for_object(scenario_payload: dict | None, object_type: str, values: set[str]) -> dict:
    if not scenario_payload:
        return {
            "bus_step_results": [],
            "line_step_results": [],
            "trafo_step_results": [],
            "asset_step_loads": [],
            "injections": [],
        }
    subset = {
        "bus_step_results": [
            row for row in scenario_payload.get("bus_step_results", []) or []
            if _matches_any(row, ["synthetic_bus_id", "bus_ref", "node_id", "electrical_node_id", "simbench_node_id"], values)
        ],
        "line_step_results": [
            row for row in scenario_payload.get("line_step_results", []) or []
            if _matches_any(row, ["synthetic_cable_id", "edge_id", "line_ref", "electrical_edge_id"], values)
        ],
        "trafo_step_results": [
            row for row in scenario_payload.get("trafo_step_results", []) or []
            if _matches_any(row, ["synthetic_transformer_link_id", "transformer_id", "trafo_ref", "line_ref"], values)
        ],
        "asset_step_loads": [
            row for row in scenario_payload.get("asset_step_loads", []) or []
            if _matches_any(row, ["asset_id", "synthetic_bus_id", "simbench_node_id", "electrical_node_id", "station_id"], values)
        ],
        "injections": [
            row for row in scenario_payload.get("raw_tables", {}).get("injection_timeseries", []) or []
            if _matches_any(row, ["asset_id", "synthetic_bus_id", "simbench_node_id", "electrical_node_id", "station_id"], values)
        ],
    }
    if object_type == "transformer" and not subset["trafo_step_results"]:
        subset["trafo_step_results"] = [
            row for row in scenario_payload.get("trafo_step_results", []) or []
            if _matches_any(row, ["line_ref", "trafo_ref"], values)
        ]
    return subset


def _series_from_subset(subset: dict) -> dict:
    voltage = [
        {"step": _step_value(row), "vm_pu": row.get("vm_pu")}
        for row in subset.get("bus_step_results", [])
        if _step_value(row) is not None and _is_present(row.get("vm_pu"))
    ]
    loading_rows = subset.get("line_step_results", []) + subset.get("trafo_step_results", [])
    loading = [
        {"step": _step_value(row), "loading_percent": row.get("loading_percent")}
        for row in loading_rows
        if _step_value(row) is not None and _is_present(row.get("loading_percent"))
    ]
    load = [
        {
            "step": _step_value(row),
            "active_power_kw": row.get("active_power_kw") or row.get("p_kw"),
            "reactive_power_kvar": row.get("reactive_power_kvar") or row.get("q_kvar"),
        }
        for row in subset.get("asset_step_loads", []) + subset.get("injections", [])
        if _step_value(row) is not None
    ]
    return {
        "voltage": sorted(voltage, key=lambda row: row["step"]),
        "loading": sorted(loading, key=lambda row: row["step"]),
        "load": sorted(load, key=lambda row: row["step"]),
    }
