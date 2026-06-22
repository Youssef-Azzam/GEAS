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
