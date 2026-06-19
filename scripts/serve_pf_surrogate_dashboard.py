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


def _current_or_extreme_rows(subset: dict, step: int) -> dict:
    bus_rows = [row for row in subset.get("bus_step_results", []) if _step_value(row) == step]
    line_rows = [row for row in subset.get("line_step_results", []) if _step_value(row) == step]
    trafo_rows = [row for row in subset.get("trafo_step_results", []) if _step_value(row) == step]
    load_rows = [row for row in subset.get("asset_step_loads", []) + subset.get("injections", []) if _step_value(row) == step]
    min_voltage = None
    for row in subset.get("bus_step_results", []):
        try:
            value = float(row.get("vm_pu"))
        except Exception:
            continue
        min_voltage = value if min_voltage is None else min(min_voltage, value)
    max_loading = None
    for row in subset.get("line_step_results", []) + subset.get("trafo_step_results", []):
        try:
            value = float(row.get("loading_percent"))
        except Exception:
            continue
        max_loading = value if max_loading is None else max(max_loading, value)
    current_p = 0.0
    current_q = 0.0
    has_load = False
    for row in load_rows:
        for key in ["active_power_kw", "p_kw"]:
            if _is_present(row.get(key)):
                current_p += float(row.get(key))
                has_load = True
                break
        for key in ["reactive_power_kvar", "q_kvar"]:
            if _is_present(row.get(key)):
                current_q += float(row.get(key))
                break
    return {
        "bus_rows": bus_rows,
        "line_rows": line_rows,
        "trafo_rows": trafo_rows,
        "load_rows": load_rows,
        "min_voltage": min_voltage,
        "max_loading": max_loading,
        "current_p_kw": current_p if has_load else None,
        "current_q_kvar": current_q if has_load else None,
    }


def _json_list(value) -> list:
    if not _is_present(value):
        return []
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(str(value))
    except Exception:
        return []
    return parsed if isinstance(parsed, list) else []


def _json_count_map(value) -> dict:
    if not _is_present(value):
        return {}
    if isinstance(value, dict):
        raw = value
    else:
        try:
            raw = json.loads(str(value))
        except Exception:
            return {}
    result: dict[str, float] = {}
    for key, count in raw.items():
        parsed = _number_from_text(count)
        if parsed is None:
            continue
        result[str(key)] = result.get(str(key), 0.0) + parsed
    return result


def _merge_count_maps(rows: list[dict], field: str) -> dict:
    merged: dict[str, float] = {}
    for row in rows:
        for key, count in _json_count_map(row.get(field)).items():
            merged[key] = merged.get(key, 0.0) + count
    return {key: int(value) if float(value).is_integer() else value for key, value in sorted(merged.items())}


def _trace_row_number(row: dict, keys: list[str]) -> float | None:
    for key in keys:
        value = row.get(key)
        if not _is_present(value):
            continue
        parsed = _number_from_text(value)
        if parsed is not None:
            return parsed
    return None


def _is_ev_trace_row(row: dict) -> bool:
    joined = " ".join(str(row.get(key) or "").lower() for key in [
        "injection_type",
        "component",
        "profile_source",
        "ev_profile_source",
        "source_dataset",
        "load_class",
        "asset_type",
        "synthetic_ev_session",
    ])
    return "ev" in joined or "charger" in joined or "charge" in joined


def _station_trace_time_series(rows: list[dict]) -> list[dict]:
    by_step: dict[int, dict] = {}
    for row in rows:
        step = _step_value(row)
        if step is None:
            continue
        current = by_step.setdefault(step, {
            "step": step,
            "active_power_kw": 0.0,
            "reactive_power_kvar": 0.0,
            "row_count": 0,
        })
        p_kw = _trace_row_number(row, ["active_power_kw", "p_kw", "ev_kw", "p_mw"])
        q_kvar = _trace_row_number(row, ["reactive_power_kvar", "q_kvar", "q_mvar"])
        if p_kw is not None and "p_mw" in row and not any(key in row for key in ["active_power_kw", "p_kw", "ev_kw"]):
            p_kw *= 1000.0
        if q_kvar is not None and "q_mvar" in row and not any(key in row for key in ["reactive_power_kvar", "q_kvar"]):
            q_kvar *= 1000.0
        if p_kw is not None:
            current["active_power_kw"] += p_kw
        if q_kvar is not None:
            current["reactive_power_kvar"] += q_kvar
        current["row_count"] += 1
    return [
        {
            "step": step,
            "active_power_kw": round(row["active_power_kw"], 6),
            "reactive_power_kvar": round(row["reactive_power_kvar"], 6),
            "row_count": row["row_count"],
        }
        for step, row in sorted(by_step.items())
    ]


def _station_trace_session_ids(rows: list[dict]) -> list[str]:
    ids: set[str] = set()
    for row in rows:
        for value in _json_list(row.get("session_ids_json")):
            if _is_present(value):
                ids.add(str(value))
        for key in ["session_id", "ev_session_id", "customer_session_id"]:
            if _is_present(row.get(key)):
                ids.add(str(row.get(key)))
    return sorted(ids)


def _station_trace_payload(
    cache: AreaCache,
    session: dict | None,
    region_key: str,
    station_id: str,
    *,
    scenario_id: str | None = None,
    bundle_key: str = "v3",
    extra_values: set[str] | None = None,
) -> dict:
    bundle = cache.get_area_bundle(region_key)
    resolved_type, record, source_table = _find_object_record(bundle, "ev_station", station_id)
    values = _object_id_values(record, station_id) | {str(value) for value in (extra_values or set()) if _is_present(value)}
    station_metadata = _station_metadata_for_record(cache, record, station_id)
    safe_scenario_id = _safe_key(str(scenario_id)) if scenario_id else None
    scenario_payload = None
    scenario_error = None
    if safe_scenario_id:
        try:
            scenario_payload = cache._scenario_payload(region_key, safe_scenario_id, detail_level="full")
        except Exception as exc:
            scenario_error = repr(exc)

    subset = _scenario_subset_for_object(scenario_payload, resolved_type, values)
    direct_rows = subset.get("asset_step_loads", []) + subset.get("injections", [])
    component_rows = [
        row for row in (scenario_payload or {}).get("injection_component_totals", []) or []
        if _matches_any(row, ["asset_id", "synthetic_bus_id", "simbench_node_id", "electrical_node_id", "station_id"], values)
    ]
    if component_rows:
        direct_rows = direct_rows + component_rows

    all_ev_rows = [
        row for row in ((scenario_payload or {}).get("asset_step_loads", []) or [])
        + ((scenario_payload or {}).get("injection_component_totals", []) or [])
        if _is_ev_trace_row(row)
    ]
    used_rows = direct_rows if direct_rows else all_ev_rows
    time_series = _station_trace_time_series(used_rows)
    session_ids = _station_trace_session_ids(direct_rows)
    resolved_scenario_id = str((scenario_payload or {}).get("scenario_id") or scenario_id or "")

    if not safe_scenario_id:
        mode = "not_loaded"
        source_status = "not loaded"
        message = "No scenario_id was supplied, so the support API did not attach a PF replay trace."
    elif scenario_error:
        mode = "unavailable"
        source_status = "missing"
        message = f"Scenario replay unavailable: {scenario_error}"
    elif direct_rows and session_ids:
        mode = "scenario_session_ids"
        source_status = "scenario-derived"
        message = "Scenario injection rows include session identifiers, but no complete station-level ledger is joined."
    elif direct_rows:
        mode = "station_pcc_trace"
        source_status = "scenario-derived"
        message = "Station/PCC injection trace is available; station-level customer session ledger is not joined."
    elif time_series:
        mode = "area_ev_trace_only"
        source_status = "partial"
        message = "No direct station row matched this scenario, so the endpoint exposes area EV replay context only."
    else:
        mode = "unavailable"
        source_status = "missing"
        message = "No station/PCC replay rows or area EV replay rows were found for this scenario."

    payload = {
        "schema_version": "final_twin.station_trace.v1",
        "region_key": region_key,
        "area_id": bundle.get("area_id"),
        "station_id": str(station_id),
        "scenario_id": resolved_scenario_id,
        "requested_scenario_id": str(scenario_id or ""),
        "safe_scenario_id": safe_scenario_id,
        "scenario_resolution": (scenario_payload or {}).get("scenario_resolution"),
        "mode": mode,
        "source_status": source_status,
        "ledger_available": False,
        "ledger_status": "missing",
        "truth_label": "Scenario PF replay trace; not a real station session ledger",
        "message": message,
        "source_table": source_table,
        "matched_value_count": len(values),
        "time_series": time_series,
        "row_counts": {
            "direct_rows": len(direct_rows),
            "area_ev_rows": len(all_ev_rows),
            "used_rows": len(used_rows),
            "steps": len(time_series),
        },
        "session_ids": session_ids[:80],
        "session_id_count": len(session_ids),
        "source_mix": _merge_count_maps(direct_rows, "ev_session_source_mix_json"),
        "use_case_mix": _merge_count_maps(direct_rows, "ev_session_use_case_mix_json"),
        "charger_current_mix": _merge_count_maps(direct_rows, "ev_charger_current_mix_json"),
        "profile_sources": sorted({
            str(row.get("profile_source") or row.get("ev_profile_source"))
            for row in used_rows
            if _is_present(row.get("profile_source") or row.get("ev_profile_source"))
        }),
        "station_metadata_loaded": bool(station_metadata),
        "object_found": record is not None or station_metadata is not None,
        "sample_rows": _jsonable(used_rows[:24]),
    }
    if _session_can_read_raw(session):
        payload["raw_records"] = {
            "station_record": _jsonable(record or {}),
            "matched_values": sorted(values),
            "direct_rows": _jsonable(direct_rows[:120]),
            "area_ev_rows": _jsonable(all_ev_rows[:120]),
        }
    return payload


def _station_sessions_payload(
    cache: AreaCache,
    session: dict | None,
    region_key: str,
    station_id: str,
    *,
    scenario_id: str | None = None,
    bundle_key: str = "v3",
    extra_values: set[str] | None = None,
) -> dict:
    trace = _station_trace_payload(
        cache,
        session,
        region_key,
        station_id,
        scenario_id=scenario_id,
        bundle_key=bundle_key,
        extra_values=extra_values,
    )
    sessions: list[dict] = []
    ledger_error = None
    report = {}
    if DEFAULT_STATION_SESSION_REPORT.exists():
        try:
            report = json.loads(DEFAULT_STATION_SESSION_REPORT.read_text(encoding="utf-8-sig"))
        except Exception:
            report = {}
    expected_hash = report.get("artifact_hash")
    ledger_valid = (
        report.get("generated_parquet") is True
        and isinstance(expected_hash, str)
        and expected_hash == _file_sha256(DEFAULT_STATION_SESSION_LEDGER)
    )
    if DEFAULT_STATION_SESSION_LEDGER.exists() and scenario_id and ledger_valid:
        try:
            frame = pd.read_parquet(
                DEFAULT_STATION_SESSION_LEDGER,
                filters=[
                    ("station_id", "==", str(station_id)),
                    ("scenario_id", "==", str(scenario_id)),
                ],
            )
            sessions = _records(frame)
        except Exception as exc:  # pragma: no cover - optional future ledger
            ledger_error = repr(exc)
    elif DEFAULT_STATION_SESSION_LEDGER.exists() and scenario_id:
        ledger_error = "station_session_ledger_hash_or_report_validation_failed"
    object_found = bool(trace.get("object_found"))
    if not object_found:
        mode = "unavailable"
        data_status = "missing"
        message = "Unknown station: no dashboard station asset or canonical station metadata matched."
        sessions = []
    elif sessions:
        mode = "full_session_ledger"
        data_status = "available"
        message = "A normalized station/session/scenario ledger is joined for this selection."
    else:
        mode = trace.get("mode") or "unavailable"
        data_status = "partial" if mode in {"scenario_session_ids", "station_pcc_trace", "area_ev_trace_only"} else "missing"
        message = trace.get("message") or "No session evidence is available."
    if sessions:
        ledger_frame = pd.DataFrame(sessions)
        grouped = ledger_frame.groupby("time_index", sort=True, dropna=False)
        timeline = [
            {
                "time_index": int(time_index),
                "p_ev_kw": float(pd.to_numeric(group["p_kw"], errors="coerce").fillna(0.0).sum()),
                "q_ev_kvar": float(pd.to_numeric(group["q_kvar"], errors="coerce").fillna(0.0).sum()),
                "base_kw": None,
                "total_kw": float(pd.to_numeric(group["p_kw"], errors="coerce").fillna(0.0).sum()),
                "active_session_count": int(group["session_id"].astype(str).nunique()),
                "source_kind": "station_session_ledger",
            }
            for time_index, group in grouped
            if pd.notna(time_index)
        ]
    else:
        timeline = [
            {
                "time_index": row.get("step"),
                "p_ev_kw": row.get("active_power_kw"),
                "q_ev_kvar": row.get("reactive_power_kvar"),
                "base_kw": None,
                "total_kw": row.get("active_power_kw"),
                "active_session_count": None,
                "source_kind": trace.get("source_status") or "scenario-derived",
            }
            for row in trace.get("time_series", [])
        ]
    raw_session_access = str((session or {}).get("role") or "").lower() in {"admin", "researcher"}
    response = {
        "schema_version": "final_twin.station_sessions.v1",
        "station_id": str(station_id),
        "area_id": trace.get("area_id"),
        "region_key": region_key,
        "scenario_id": trace.get("scenario_id") or str(scenario_id or ""),
        "mode": mode,
        "data_status": data_status,
        "ledger_available": bool(sessions),
        "ledger_status": "available" if sessions else "missing",
        "truth_label": (
            "Proven station/session/scenario/time-index ledger"
            if sessions
            else "Scenario PF replay trace; not a real station session ledger"
        ),
        "message": message,
        "timeline": timeline,
        "sessions": sessions if raw_session_access else _redacted_session_rows(sessions),
        "session_ids": trace.get("session_ids", []) if raw_session_access else [],
        "join_diagnostics": {
            "eligible_ledger_row_count": report.get("eligible_ledger_row_count"),
            "failure_record_count": report.get("failure_record_count"),
            "join_policy": report.get("join_policy"),
            "report_available": bool(report),
        },
        "source_notes": [
            "PCC/scenario traces are not complete observed per-car session ledgers."
            if not sessions else "Ledger rows retain observed/synthetic/scenario-derived source labels."
        ],
        "ledger_error": ledger_error if _session_can_read_raw(session) else None,
        "trace": trace,
    }
    if raw_session_access and DEFAULT_STATION_SESSION_FAILURES.exists():
        try:
            failures = pd.read_csv(DEFAULT_STATION_SESSION_FAILURES, nrows=100)
            response["join_failure_sample"] = _records(failures)
        except Exception as exc:
            response["join_failure_error"] = repr(exc)
    return response


def _redacted_session_rows(rows: list[dict]) -> list[dict]:
    redacted: list[dict] = []
    for row in rows:
        session_id = str(row.get("session_id") or "")
        redacted.append(
            {
                "session_ref": f"session-{hashlib.sha256(session_id.encode('utf-8')).hexdigest()[:12]}",
                "time_index": row.get("time_index"),
                "p_kw": row.get("p_kw"),
                "q_kvar": row.get("q_kvar"),
                "energy_kwh": row.get("energy_kwh"),
                "duration_minutes": row.get("duration_minutes"),
                "source_dataset": row.get("source_dataset"),
                "observed_or_synthetic": row.get("observed_or_synthetic"),
                "scenario_derived": row.get("scenario_derived"),
                "confidence": row.get("confidence"),
                "join_status": row.get("join_status"),
            }
        )
    return redacted


def _file_sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def _bundle_truth_status(bundle_key: str) -> dict:
    key = str(bundle_key or "v3")
    if key == "empirical-balanced":
        return {
            "key": key,
            "label": "planned topology, local PF labels unavailable",
            "has_local_pf_labels": False,
            "caveat": "This view is for topology and planned scenario coverage. Solved PF readings come from the V3 physical bundle only.",
        }
    return {
        "key": key,
        "label": "solved V3 physical PF readings",
        "has_local_pf_labels": True,
        "caveat": "Readings are pandapower solved screening labels for representative UKPN/LPN V3 scenarios; not operational approval.",
    }


def _role_visible_groups(role: str, object_type: str, groups: list[dict]) -> list[dict]:
    group_by_id = {group["id"]: group for group in groups if group.get("fields")}
    if role == "consumer":
        allowed = {"identity", "ev_station", "provenance"} if object_type == "ev_station" else {"identity", "provenance"}
    elif role == "ev_provider":
        allowed = {"identity", "readings", "ev_station", "simulation", "provenance"}
    else:
        allowed = set(group_by_id)
    return [group_by_id[key] for key in ["identity", "readings", "network", "ev_station", "simulation", "provenance"] if key in allowed and key in group_by_id]


def _object_detail_payload(
    cache: AreaCache,
    session: dict | None,
    region_key: str,
    object_type: str,
    object_id: str,
    *,
    scenario_id: str | None = None,
    step: int | None = None,
    bundle_key: str = "v3",
) -> dict:
    bundle = cache.get_area_bundle(region_key)
    resolved_type, record, source_table = _find_object_record(bundle, object_type, object_id)
    values = _object_id_values(record, object_id)
    role = str((session or {}).get("role") or "operator")
    step_i = max(0, min(47, int(step or 0)))
    safe_scenario_id = _safe_key(str(scenario_id)) if scenario_id else None
    scenario_payload = None
    scenario_error = None
    if safe_scenario_id:
        try:
            scenario_payload = cache._scenario_payload(region_key, safe_scenario_id, detail_level="full")
        except Exception as exc:
            scenario_error = repr(exc)
    subset = _scenario_subset_for_object(scenario_payload, resolved_type, values)
    series = _series_from_subset(subset)
    current = _current_or_extreme_rows(subset, step_i)
    station_metadata = _station_metadata_for_record(cache, record, object_id)
    if record is None and resolved_type == "ev_station" and station_metadata:
        record = {
            **station_metadata,
            "station_id": station_metadata.get("station_id") or object_id,
            "asset_type": "public_ev_station",
            "source_class": "canonical_station_metadata",
        }
        source_table = "station_metadata"
    connectors = _connector_summary(station_metadata)
    truth_status = _bundle_truth_status(bundle_key)

    identity: list[dict] = []
    _append_field(identity, "id", "ID", object_id)
    _append_field(identity, "resolved_type", "Object type", resolved_type.replace("_", " "))
    _append_field(identity, "role_type", "Role/type", _first_present(record, ["asset_type", "node_type", "bus_role", "bus_kind", "edge_type", "element_type"]))
    _append_field(identity, "voltage_level", "Voltage level", _first_present(record, ["vn_kv", "nominal_voltage_kv", "rated_lv_kv", "rated_hv_kv"]), unit="kV", precision=3)
    _append_field(identity, "latitude", "Latitude", _first_present(record, ["latitude", "y"]), precision=6)
    _append_field(identity, "longitude", "Longitude", _first_present(record, ["longitude", "x"]), precision=6)

    readings: list[dict] = []
    _append_field(readings, "current_voltage", "Current voltage", current["bus_rows"][0].get("vm_pu") if current["bus_rows"] else None, unit="p.u.", precision=4)
    _append_field(readings, "min_voltage", "Minimum voltage", current["min_voltage"], unit="p.u.", precision=4)
    _append_field(readings, "current_loading", "Current loading", (
        (current["line_rows"] + current["trafo_rows"])[0].get("loading_percent") if (current["line_rows"] + current["trafo_rows"]) else None
    ), unit="%", precision=2)
    _append_field(readings, "max_loading", "Max loading", current["max_loading"], unit="%", precision=2)
    _append_field(readings, "current_p_kw", "Current active power", current["current_p_kw"], unit="kW", precision=2)
    _append_field(readings, "current_q_kvar", "Current reactive power", current["current_q_kvar"], unit="kvar", precision=2)
    base_kw = _first_present(record, ["p_base_kw", "base_kw", "downstream_base_kw"])
    base_kvar = _first_present(record, ["q_base_kvar", "base_kvar"])
    placement_truth = str(_first_present(record, ["placement_truth_status"]) or "")
    if resolved_type == "ev_station" and _is_zero_number(base_kw) and _is_zero_number(base_kvar) and "ev_load_point_not_base_premises_topology" in placement_truth:
        _append_field(readings, "base_model", "Base load model", "EV-only attachment; no premises base load modeled")
    else:
        _append_field(readings, "base_kw", "Base load", base_kw, unit="kW", precision=2)
        _append_field(readings, "base_kvar", "Base reactive load", base_kvar, unit="kvar", precision=2)
    _append_field(readings, "ev_capacity_kw", "EV capacity", _first_present(record, ["p_ev_capacity_kw", "assigned_kw", "asset_pcc_kw"]), unit="kW", precision=2)

    network: list[dict] = []
    _append_field(network, "from_node", "From", _first_present(record, ["from_synthetic_bus_id", "from_node_id", "hv_synthetic_bus_id"]))
    _append_field(network, "to_node", "To", _first_present(record, ["to_synthetic_bus_id", "to_node_id", "lv_synthetic_bus_id"]))
    _append_field(network, "length_km", "Length", _first_present(record, ["route_length_km", "length_km", "length"]), unit="km", precision=5)
    _append_field(network, "r_ohm", "Resistance", _first_present(record, ["r_total_ohm", "r_ohm_per_km", "r_ohm"]), unit="ohm", precision=6)
    _append_field(network, "x_ohm", "Reactance", _first_present(record, ["x_total_ohm", "x_ohm_per_km", "x_ohm"]), unit="ohm", precision=6)
    _append_field(network, "max_current", "Max current", _first_present(record, ["max_i_ka"]), unit="kA", precision=4)
    _append_field(network, "thermal_rating", "Thermal rating", _first_present(record, ["thermal_rating_kva", "rated_power_mva"]), unit="kVA/MVA", precision=3)
    _append_field(network, "downstream_kw", "Downstream load", _first_present(record, ["downstream_base_kw", "downstream_kw"]), unit="kW", precision=2)
    _append_field(network, "customer_count", "Customer/building proxy", _first_present(record, ["customer_count", "building_count_proxy", "downstream_customer_count"]), precision=0)

    ev_fields: list[dict] = []
    _append_field(ev_fields, "station_id", "Station ID", _first_present(station_metadata, ["station_id", "uuid"]) or _first_present(record, ["station_id", "asset_id"]))
    _append_field(ev_fields, "name", "Name", _first_present(station_metadata, ["name"]) or _first_present(record, ["asset_name", "name"]))
    _append_field(ev_fields, "operator", "Operator", _first_present(station_metadata, ["operator"]))
    _append_field(ev_fields, "address", "Address", _first_present(station_metadata, ["address"]))
    _append_field(ev_fields, "total_devices", "Total devices", _number_from_text(_first_present(station_metadata, ["total_devices"])), precision=0)
    _append_field(ev_fields, "connector_count", "Connector count", connectors["connector_count"] if connectors["connector_count"] else None, precision=0)
    _append_field(ev_fields, "connector_types", "Connector types", ", ".join(connectors["connector_types"]) if connectors["connector_types"] else None)
    _append_field(ev_fields, "max_connector_kw", "Max connector rating", connectors["max_connector_kw"], unit="kW", precision=2)
    _append_field(ev_fields, "assigned_pcc_kw", "Assigned/PCC capacity", _first_present(record, ["assigned_kw", "asset_pcc_kw", "p_ev_capacity_kw"]), unit="kW", precision=2)

    simulation: list[dict] = []
    can_simulate = _session_has_permission(session, "simulate")
    has_pcc = bool(_first_present(record, ["asset_pcc_synthetic_bus_id", "synthetic_bus_id", "electrical_node_id", "asset_id"]))
    _append_field(simulation, "can_submit", "Can submit simulation", "yes" if can_simulate and has_pcc else "no")
    _append_field(simulation, "default_engine", "Default engine", "pandapower PF replay" if role in {"operator", "admin", "researcher"} else "screening")
    _append_field(simulation, "requires", "Required inputs", "region, scenario, 48-step schedule, asset or PCC")

    provenance: list[dict] = []
    _append_field(provenance, "truth_status", "Bundle truth", truth_status["label"])
    _append_field(provenance, "source_table", "Source table", source_table)
    _append_field(provenance, "source_class", "Source class", _first_present(record, ["source_class", "source", "provenance"]))
    _append_field(provenance, "route_truth", "Route truth", _first_present(record, ["route_truth_status"]))
    _append_field(provenance, "electrical_truth", "Electrical truth", _first_present(record, ["electrical_truth_status", "truth_status", "placement_truth_status"]))
    _append_field(provenance, "caveat", "Caveat", _first_present(record, ["source_truth_caveat", "caveats"]) or truth_status["caveat"])

    groups = [
        {"id": "identity", "title": "Identity", "fields": identity},
        {"id": "readings", "title": "Solved Readings", "fields": readings},
        {"id": "network", "title": "Network", "fields": network},
        {"id": "ev_station", "title": "EV / Station", "fields": ev_fields},
        {"id": "simulation", "title": "Simulation", "fields": simulation},
        {"id": "provenance", "title": "Provenance", "fields": provenance},
    ]
    visible_groups = _role_visible_groups(role, resolved_type, groups)
    availability = {
        "object_found": record is not None or station_metadata is not None,
        "source_table": source_table,
        "source_mode": "static_topology_only" if bundle.get("static_only") else "pf_parquet",
        "source_caveat": bundle.get("static_caveat"),
        "scenario_loaded": scenario_payload is not None,
        "scenario_error": scenario_error,
        "hidden_missing_fields": True,
        "group_counts": {group["id"]: len(group.get("fields") or []) for group in groups},
        "visible_group_ids": [group["id"] for group in visible_groups],
        "series_counts": {key: len(value) for key, value in series.items()},
    }
    response = {
        "object_type": resolved_type,
        "object_id": str(object_id),
        "role": role,
        "bundle_truth_status": truth_status,
        "availability": availability,
        "field_groups": visible_groups,
        "series": series,
        "simulation_capabilities": {
            "can_submit": can_simulate and has_pcc,
            "run_real_pf_default": role in {"operator", "admin", "researcher"},
            "requires_48_steps": True,
            "requires_selected_region": True,
            "requires_selected_scenario": True,
            "requires_asset_or_pcc": True,
            "opf_enabled": False,
        },
    }
    if _session_can_read_raw(session):
        response["raw_records"] = {
            "topology_record": _jsonable(record or {}),
            "current_step_rows": _jsonable({
                "bus_step_results": current["bus_rows"][:12],
                "line_step_results": current["line_rows"][:12],
                "trafo_step_results": current["trafo_rows"][:12],
                "load_rows": current["load_rows"][:12],
            }),
            "full_match_counts": {
                "bus_step_results": len(subset.get("bus_step_results", [])),
                "line_step_results": len(subset.get("line_step_results", [])),
                "trafo_step_results": len(subset.get("trafo_step_results", [])),
                "asset_step_loads": len(subset.get("asset_step_loads", [])),
                "injections": len(subset.get("injections", [])),
            },
        }
    return response


def _opf_status(
    root: Path = OPF_OUTPUT_ROOT,
    manifest_path: Path = DEFAULT_OPF_OVERLAY_MANIFEST,
) -> dict:
    root = Path(root)
    validated_root = root / "validated_worker_overlays"
    aggregated_root = root / "aggregated"
    canary_root = root / "_canary"

    def folder_summary(path: Path) -> dict:
        folders = [item for item in path.iterdir() if item.is_dir()] if path.exists() else []
        files = [item for item in path.iterdir() if item.is_file()] if path.exists() else []
        return {
            "exists": path.exists(),
            "path_name": path.name,
            "folder_count": len(folders),
            "file_count": len(files),
            "sample_folders": [item.name for item in sorted(folders)[:8]],
            "sample_files": [item.name for item in sorted(files)[:8]],
        }

    validated = folder_summary(validated_root)
    aggregated = folder_summary(aggregated_root)
    canary = folder_summary(canary_root)
    manifest = _load_opf_overlay_manifest(manifest_path)
    manifest_summary = manifest.get("summary") or {}
    valid_records = [
        record
        for record in manifest.get("records", [])
        if not _validate_opf_manifest_record(record, manifest_path)
    ]
    ready = bool(valid_records)
    return {
        "root_exists": root.exists(),
        "status": "available" if ready else "disabled",
        "opf_controls_enabled": bool(ready),
        "operator_label": "Validated OPF evidence available" if ready else "OPF overlays unavailable",
        "caveat": (
            "OPF controls require a v2 manifest record with a valid immutable artifact hash. "
            "Worker, aggregate, and canary folders are diagnostics and do not enable controls."
        ),
        "validated_worker_overlays": validated,
        "aggregated": aggregated,
        "canary_diagnostics": canary,
        "evidence_manifest": {
            "exists": manifest_path.exists(),
            "schema_version": manifest.get("schema_version"),
            "validated_record_count": len(valid_records),
            **manifest_summary,
        },
    }


def _load_opf_overlay_manifest(manifest_path: Path = DEFAULT_OPF_OVERLAY_MANIFEST) -> dict:
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return {
            "schema_version": "final_twin.opf_overlay_manifest.v2",
            "summary": {
                "status": "missing",
                "overlay_safe_count": 0,
                "build_command": "python scripts/build_opf_overlay_manifest.py",
            },
            "records": [],
        }
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _validate_opf_manifest_record(record: dict, manifest_path: Path) -> list[str]:
    errors: list[str] = []
    if record.get("safe_for_dashboard_overlay") is not True:
        errors.append("record_not_overlay_safe")
    capabilities = record.get("capabilities") or {}
    if capabilities.get("scenario_summary") is not True:
        errors.append("scenario_summary_capability_missing")
    artifact_uri = record.get("artifact_uri")
    artifact_hash = str(record.get("artifact_hash") or "")
    if not artifact_uri or not artifact_hash.startswith("sha256:"):
        errors.append("artifact_reference_missing")
        return errors
    artifact_path = (Path(manifest_path).parent / str(artifact_uri)).resolve()
    if not artifact_path.exists() or not artifact_path.is_file():
        errors.append("artifact_missing")
        return errors
    actual_hash = f"sha256:{hashlib.sha256(artifact_path.read_bytes()).hexdigest()}"
    if actual_hash != artifact_hash:
        errors.append("artifact_hash_mismatch")
        return errors
    try:
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    except Exception:
        errors.append("artifact_json_invalid")
        return errors
    if payload.get("schema_version") != "final_twin.opf_overlay_artifact.v2":
        errors.append("artifact_schema_invalid")
    if capabilities.get("terminal_schedule") is True and len(payload.get("schedule_timeline") or []) != 48:
        errors.append("terminal_schedule_incomplete_horizon")
    if capabilities.get("constraint_timeline") is True and len(payload.get("constraint_timeline") or []) != 48:
        errors.append("constraint_timeline_incomplete_horizon")
    if capabilities.get("node_overlay") is not True and payload.get("node_overlay"):
        errors.append("unexpected_node_overlay")
    if capabilities.get("edge_overlay") is not True and payload.get("edge_overlay"):
        errors.append("unexpected_edge_overlay")
    return errors


def _opf_scenario_evidence(
    region_key: str,
    scenario_id: str,
    manifest_path: Path = DEFAULT_OPF_OVERLAY_MANIFEST,
) -> dict:
    manifest = _load_opf_overlay_manifest(manifest_path)
    matches = [
        record for record in manifest.get("records", [])
        if str(record.get("region_key") or "") == str(region_key)
        and str(record.get("pf_scenario_id") or "") == str(scenario_id)
    ]
    if not matches:
        return {
            "schema_version": "final_twin.opf_evidence.v1",
            "status": "unavailable",
            "source_kind": "opf_ac_pf_evidence",
            "safe_for_dashboard_overlay": False,
            "region_key": region_key,
            "scenario_id": scenario_id,
            "message": "No unique solved/valid OPF bridge evidence exists for this PF scenario.",
        }
    if len(matches) > 1:
        return {
            "schema_version": "final_twin.opf_evidence.v1",
            "status": "ambiguous",
            "source_kind": "opf_ac_pf_evidence",
            "safe_for_dashboard_overlay": False,
            "region_key": region_key,
            "scenario_id": scenario_id,
            "candidate_count": len(matches),
            "message": "Multiple OPF evidence rows match this PF scenario; no overlay was selected.",
        }
    record = dict(matches[0])
    validation_errors = _validate_opf_manifest_record(record, manifest_path)
    if validation_errors:
        record["safe_for_dashboard_overlay"] = False
        record["validation_errors"] = sorted(
            set([*(record.get("validation_errors") or []), *validation_errors])
        )
    return {
        "schema_version": "final_twin.opf_evidence.v1",
        "status": "available" if record.get("safe_for_dashboard_overlay") and not validation_errors else "unavailable",
        **record,
    }


def _opf_scenario_overlay(
    region_key: str,
    scenario_id: str,
    manifest_path: Path = DEFAULT_OPF_OVERLAY_MANIFEST,
) -> dict:
    evidence = _opf_scenario_evidence(region_key, scenario_id, manifest_path)
    if evidence.get("status") != "available":
        return {
            "schema_version": "final_twin.opf_overlay_response.v2",
            "status": evidence.get("status", "unavailable"),
            "source_kind": "opf_ac_pf_overlay",
            "region_key": region_key,
            "scenario_id": scenario_id,
            "safe_for_dashboard_overlay": False,
            "validation_errors": evidence.get("validation_errors") or [],
            "message": evidence.get("message") or "Validated OPF overlay is unavailable.",
        }
    artifact_path = (Path(manifest_path).parent / str(evidence["artifact_uri"])).resolve()
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    return {
        "schema_version": "final_twin.opf_overlay_response.v2",
        "status": "available",
        "safe_for_dashboard_overlay": True,
        "artifact_hash": evidence.get("artifact_hash"),
        "manifest_hash": _load_opf_overlay_manifest(manifest_path).get("manifest_hash"),
        **payload,
    }


def _normalize_schedule_rows(schedule_rows: list[dict]) -> tuple[list[dict], list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    normalized_by_step = {
        step: {
            "time_index": step,
            "p_kw": 0.0,
            "q_kvar": 0.0,
            "source": "normalized_missing_step",
        }
        for step in range(48)
    }
    if not isinstance(schedule_rows, list) or not schedule_rows:
        errors.append("schedule_rows must be a non-empty list")
        return list(normalized_by_step.values()), errors, warnings
    provided_steps: set[int] = set()
    duplicate_steps: set[int] = set()
    for index, row in enumerate(schedule_rows):
        if not isinstance(row, dict):
            errors.append(f"row {index}: schedule row must be an object")
            continue
        try:
            step_i = int(row.get("time_index", row.get("step")))
        except Exception:
            errors.append(f"row {index}: time_index/step must be an integer")
            continue
        if step_i < 0 or step_i > 47:
            errors.append(f"row {index}: time_index {step_i} must be between 0 and 47")
            continue
        if step_i in provided_steps:
            duplicate_steps.add(step_i)
        provided_steps.add(step_i)
        try:
            p_kw = float(row.get("p_kw", row.get("active_power_kw", 0)) or 0)
            q_kvar = float(row.get("q_kvar", row.get("reactive_power_kvar", 0)) or 0)
        except Exception:
            errors.append(f"row {index}: p_kw and q_kvar must be numeric")
            continue
        if p_kw < 0 or q_kvar < 0:
            errors.append(f"row {index}: p_kw and q_kvar cannot be negative")
            continue
        current = normalized_by_step[step_i]
        current["p_kw"] = float(current["p_kw"]) + p_kw
        current["q_kvar"] = float(current["q_kvar"]) + q_kvar
        current["source"] = row.get("source") or "operator_manual_schedule"
        for optional_key in ["connector_type", "session_id", "asset_id", "pcc_bus_id"]:
            if _is_present(row.get(optional_key)) and optional_key not in current:
                current[optional_key] = row.get(optional_key)
    if len(provided_steps) < 48:
        warnings.append("schedule was normalized to 48 half-hour steps; missing steps are filled with 0 kW.")
    if duplicate_steps:
        warnings.append(f"duplicate schedule steps were summed: {sorted(duplicate_steps)}")
    return [normalized_by_step[step] for step in range(48)], errors, warnings


def _public_job_for_session(job: dict, session: dict | None) -> dict:
    public = json.loads(json.dumps(_jsonable(job)))
    if _session_can_see_local_paths(session):
        return public
    public.pop("artifact_root", None)
    result = public.get("result")
    if isinstance(result, dict):
        for key in ["solver_root", "scenario_root", "artifact_root", "local_path"]:
            result.pop(key, None)
    public["paths_redacted"] = True
    return public


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "PFSurrogateDashboard/1.0"
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch_request(send_body=True)

    def do_HEAD(self) -> None:  # noqa: N802
        self._dispatch_request(send_body=False)

    def _dispatch_request(self, *, send_body: bool) -> None:
        try:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            if path.startswith("/api/pf-surrogate/"):
                if send_body:
                    self._handle_api(path, parsed.query)
                else:
                    self._json_response({}, send_body=False)
            else:
                self._handle_static(path, send_body=send_body)
        except Exception as exc:
            traceback.print_exc()
            self._json_response({"error": repr(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR, send_body=send_body)

    @property
    def area_cache(self) -> AreaCache:
        return self.server.area_cache  # type: ignore[attr-defined]

    @property
    def static_root(self) -> Path:
        return self.server.static_root  # type: ignore[attr-defined]

    def _handle_api(self, path: str, query: str = "") -> None:
        parts = [part for part in path.strip("/").split("/") if part]
        params = parse_qs(query or "")
        if parts == ["api", "pf-surrogate", "coverage"]:
            self._json_response(self.area_cache.coverage())
            return
        if parts == ["api", "pf-surrogate", "coverage", "summary"]:
            self._json_response(self.area_cache.scenario_coverage_summary())
            return
        if parts == ["api", "pf-surrogate", "opf", "status"]:
            self._json_response(_opf_status())
            return
        if len(parts) >= 7 and parts[:3] == ["api", "pf-surrogate", "areas"] and parts[4] == "scenarios" and parts[-1] == "opf-evidence":
            self._json_response(_opf_scenario_evidence(parts[3], "/".join(parts[5:-1])))
            return
        if len(parts) >= 7 and parts[:3] == ["api", "pf-surrogate", "areas"] and parts[4] == "scenarios" and parts[-1] == "opf-overlay":
            self._json_response(_opf_scenario_overlay(parts[3], "/".join(parts[5:-1])))
            return
        if len(parts) == 5 and parts[:3] == ["api", "pf-surrogate", "areas"] and parts[4] == "scenario-coverage":
            self._json_response(self.area_cache.region_scenario_coverage(parts[3]))
            return
        if len(parts) == 5 and parts[:3] == ["api", "pf-surrogate", "areas"] and parts[4] == "scenario-resolve":
            requested_scenario = (params.get("scenario") or params.get("scenario_id") or [""])[0]
            self._json_response(self.area_cache.resolve_scenario_with_coverage(parts[3], requested_scenario))
            return
        if len(parts) == 5 and parts[:3] == ["api", "pf-surrogate", "areas"] and parts[4] == "detail":
            self._json_response(self.area_cache.area_detail(parts[3]))
            return
        if len(parts) >= 7 and parts[:3] == ["api", "pf-surrogate", "areas"] and parts[4] == "scenarios" and parts[-1] == "coverage":
            self._json_response(self.area_cache.scenario_coverage(parts[3], "/".join(parts[5:-1])))
            return
        if len(parts) >= 7 and parts[:3] == ["api", "pf-surrogate", "areas"] and parts[4] == "scenarios" and parts[-1] == "advisory-context":
            self._json_response(self.area_cache.advisory_context(parts[3], "/".join(parts[5:-1])))
            return
        if len(parts) >= 7 and parts[:3] == ["api", "pf-surrogate", "areas"] and parts[4] == "objects":
            session = {"role": "operator", "permissions": sorted(ROLE_PERMISSIONS["operator"])}
            try:
                self._json_response(_object_detail_payload(
                    self.area_cache,
                    session,
                    parts[3],
                    parts[5],
                    "/".join(parts[6:]),
                    scenario_id=(params.get("scenario_id") or [None])[0],
                    step=int((params.get("step") or [0])[0] or 0),
                    bundle_key=(params.get("bundle_key") or ["v3"])[0],
                ))
            except Exception as exc:
                self._json_response({
                    "error": "Object detail unavailable",
                    "error_type": exc.__class__.__name__,
                }, status=HTTPStatus.NOT_FOUND)
            return
        if len(parts) >= 7 and parts[:3] == ["api", "pf-surrogate", "areas"] and parts[4] == "stations" and parts[-1] == "sessions":
            station_id = "/".join(parts[5:-1])
            session = {"role": "operator", "permissions": sorted(ROLE_PERMISSIONS["operator"])}
            self._json_response(_station_sessions_payload(
                self.area_cache,
                session,
                parts[3],
                station_id,
                scenario_id=(params.get("scenario_id") or [None])[0],
                bundle_key=(params.get("bundle_key") or ["v3"])[0],
            ))
            return
        if len(parts) == 6 and parts[:3] == ["api", "pf-surrogate", "areas"] and parts[4] == "scenario-loads":
            self._json_response(self.area_cache.scenario_load(parts[3], parts[5]))
            return
        if len(parts) == 7 and parts[:3] == ["api", "pf-surrogate", "areas"] and parts[4] == "scenario-loads":
            self._json_response(self.area_cache.scenario_load_part(parts[3], parts[5], parts[6]))
            return
        if len(parts) == 8 and parts[:3] == ["api", "pf-surrogate", "areas"] and parts[4] == "scenario-loads":
            self._json_response(self.area_cache.scenario_load_part(parts[3], parts[5], parts[6], int(parts[7])))
            return
        self._json_response({"error": f"Unknown API endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)

    def _handle_static(self, path: str, *, send_body: bool = True) -> None:
        rel = path.lstrip("/")
        if rel in {"", "final-twin"} or rel.startswith("final-twin/"):
            rel = "index.html"
        candidate = (self.static_root / rel).resolve()
        root = self.static_root.resolve()
        if not str(candidate).startswith(str(root)):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if not candidate.exists() or candidate.is_dir():
            candidate = root / "index.html"
        if not candidate.exists():
            self.send_error(HTTPStatus.NOT_FOUND, "Build dashboard first with npm run build")
            return
        content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        accepts_gzip = "gzip" in self.headers.get("Accept-Encoding", "").lower()
        precompressed = candidate.with_name(f"{candidate.name}.gz")
        should_serve_precompressed = (
            accepts_gzip
            and candidate.suffix.lower() in {".js", ".css", ".json"}
            and precompressed.exists()
        )
        if should_serve_precompressed:
            data = precompressed.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            if send_body:
                self.wfile.write(data)
                try:
                    self.wfile.flush()
                except OSError:
                    pass
            return
        should_gzip = accepts_gzip and candidate.suffix.lower() == ".json" and candidate.stat().st_size > 64 * 1024
        if should_gzip:
            # Level 9 keeps the smoke100 nodes payload below common local socket
            # buffering limits on Windows while still being cheap for these JSON files.
            data = gzip.compress(candidate.read_bytes(), compresslevel=9)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            if send_body:
                self.wfile.write(data)
            return
        data = candidate.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Connection", "close")
        self.end_headers()
        if send_body:
            try:
                chunks_written = 0
                for offset in range(0, len(data), 64 * 1024):
                    self.connection.sendall(data[offset:offset + 64 * 1024])
                    chunks_written += 1
                try:
                    self.connection.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                sys.stderr.write(f"API response wrote {chunks_written} chunks / {len(data)} bytes\n")
            except OSError as exc:
                sys.stderr.write(f"API response socket write stopped after {offset if 'offset' in locals() else 0} bytes of {len(data)}: {exc!r}\n")

    def _json_response(
        self,
        payload: dict | list,
        status: HTTPStatus = HTTPStatus.OK,
        *,
        send_body: bool = True,
    ) -> None:
        data = json.dumps(_jsonable(payload), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        if send_body:
            self.wfile.write(data)
            try:
                self.wfile.flush()
            except OSError:
                pass

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        sys.stderr.write("%s - - [%s] %s\n" % (self.client_address[0], self.log_date_time_string(), format % args))


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, server_address, handler_class, *, static_root: Path, area_cache: AreaCache) -> None:
        super().__init__(server_address, handler_class)
        self.static_root = static_root
        self.area_cache = area_cache


class SimulationJobManager:
    def __init__(self, root: Path, cache: AreaCache) -> None:
        self.root = root
        self.cache = cache
        self.root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def submit(self, *, session: dict, payload: dict) -> dict:
        job_id = f"sim_{int(time.time())}_{secrets.token_hex(4)}"
        schedule_rows = payload.get("schedule_rows") or []
        validation = self._validate_schedule(payload, schedule_rows)
        normalized_schedule_rows = validation.pop("normalized_schedule_rows")
        job = {
            "job_id": job_id,
            "status": "rejected" if validation["errors"] else "queued",
            "created_at": int(time.time()),
            "created_by": session.get("operatorId"),
            "role": session.get("role"),
            "region_key": payload.get("region_key"),
            "scenario_id": payload.get("scenario_id"),
            "asset_id": payload.get("asset_id"),
            "pcc_bus_id": payload.get("pcc_bus_id"),
            "schedule_step_count": len(normalized_schedule_rows),
            "run_real_pf": bool(payload.get("run_real_pf")),
            "progress": 0 if not validation["errors"] else 100,
            "eta_seconds": None,
            "validation": validation,
            "result": None,
            "artifact_root": str(self.root / job_id),
            "result_label": "simulation screening result",
            "caveat": "Screening result only; not accepted by UKPN and not a formal operational approval.",
        }
        with self._lock:
            self._jobs[job_id] = job
        (self.root / job_id).mkdir(parents=True, exist_ok=True)
        (self.root / job_id / "schedule_rows.json").write_text(json.dumps(_jsonable(normalized_schedule_rows), indent=2), encoding="utf-8")
        if validation["errors"]:
            self._write_job(job)
            return job
        thread = threading.Thread(target=self._run_job, args=(job_id, payload, normalized_schedule_rows), daemon=True)
        thread.start()
        return job

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
        if job:
            return job
        path = self.root / job_id / "job_result.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def list_jobs(self, limit: int = 25) -> list[dict]:
        with self._lock:
            jobs = list(self._jobs.values())
        disk_jobs = []
        for path in sorted(self.root.glob("sim_*/job_result.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                disk_jobs.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        merged = {job["job_id"]: job for job in disk_jobs + jobs}
        return sorted(merged.values(), key=lambda row: row.get("created_at", 0), reverse=True)[:limit]

    def _validate_schedule(self, payload: dict, schedule_rows: list[dict]) -> dict:
        errors: list[str] = []
        warnings: list[str] = []
        normalized_schedule_rows, schedule_errors, schedule_warnings = _normalize_schedule_rows(schedule_rows)
        errors.extend(schedule_errors)
        warnings.extend(schedule_warnings)
        region_key = str(payload.get("region_key") or "")
        scenario_id = str(payload.get("scenario_id") or "")
        if not region_key:
            errors.append("region_key is required")
        elif region_key not in self.cache.key_to_area:
            errors.append(f"Unknown region_key: {region_key}")
        if not scenario_id:
            errors.append("scenario_id is required")
        if not (payload.get("asset_id") or payload.get("pcc_bus_id")):
            errors.append("asset_id or pcc_bus_id is required")
        return {
            "errors": errors,
            "warnings": warnings,
            "normalized_schedule_rows": normalized_schedule_rows,
        }

    def _run_job(self, job_id: str, payload: dict, schedule_rows: list[dict]) -> None:
        self._update_job(job_id, status="running", progress=10, eta_seconds=8)
        try:
            region_key = str(payload.get("region_key"))
            safe_scenario_id = _safe_key(str(payload.get("scenario_id")))
            if payload.get("run_real_pf"):
                self._run_real_pf_job(job_id, payload, schedule_rows)
                return
            scenario_payload = self.cache._scenario_payload(region_key, safe_scenario_id, detail_level="full")
            # Use the solved baseline rows that already exist in the V3 payload.
            baseline_series = _scenario_load_payload_to_metric_series(scenario_payload)
            schedule_by_step = {
                int(row.get("time_index", row.get("step"))): float(row.get("p_kw", row.get("active_power_kw", 0)) or 0)
                for row in schedule_rows
            }
            self._update_job(job_id, progress=45, eta_seconds=4)
            comparisons = []
            max_added_kw = 0.0
            worst_severity = 0.0
            for row in baseline_series:
                step = int(row.get("step") or 0)
                added_kw = float(schedule_by_step.get(step, 0.0))
                max_added_kw = max(max_added_kw, added_kw)
                loading = float(row.get("max_loading_percent") or 0)
                min_v = row.get("min_v_pu")
                # This conservative first pass estimates effect for queue/UI
                # screening. A full pandapower replay adapter can replace this
                # estimator without changing the job API.
                estimated_loading = loading + min(80.0, added_kw / 25.0)
                estimated_v = None if min_v is None else float(min_v) - min(0.08, added_kw / 50_000.0)
                severity = max(
                    0,
                    min(100, max(estimated_loading - 80, (0.95 - estimated_v) * 500 if estimated_v is not None else 0)),
                )
                worst_severity = max(worst_severity, severity)
                comparisons.append({
                    "step": step,
                    "baseline_max_loading_percent": loading,
                    "proposed_max_loading_percent_estimate": estimated_loading,
                    "baseline_min_v_pu": min_v,
                    "proposed_min_v_pu_estimate": estimated_v,
                    "added_p_kw": added_kw,
                    "operator_severity_estimate": severity,
                })
            state = "pass"
            if worst_severity >= 80 or any(float(row["proposed_max_loading_percent_estimate"]) >= 100 for row in comparisons):
                state = "reject"
            elif worst_severity >= 45 or max_added_kw > 150:
                state = "warn"
            result = {
                "state": state,
                "engine": "queued_v3_screening_estimator",
                "baseline_scenario_id": payload.get("scenario_id"),
                "requested_peak_kw": max_added_kw,
                "worst_operator_severity_estimate": worst_severity,
                "comparison_rows": comparisons,
                "baseline_vs_proposed": {
                    "voltage_min_pu": min((row["proposed_min_v_pu_estimate"] for row in comparisons if row["proposed_min_v_pu_estimate"] is not None), default=None),
                    "max_loading_percent": max((row["proposed_max_loading_percent_estimate"] for row in comparisons), default=None),
                },
                "caveat": "Fast screening result only. Enable run_real_pf for pandapower replay when supported by the selected area and scenario.",
            }
            self._update_job(job_id, status="complete", progress=100, eta_seconds=0, result=result)
        except Exception as exc:
            traceback.print_exc()
            self._update_job(job_id, status="failed", progress=100, eta_seconds=0, result={"error": repr(exc)})

    def _run_real_pf_job(self, job_id: str, payload: dict, schedule_rows: list[dict]) -> None:
        from implementation_root.scenario_factory.v3.physical_smoke import run_v3_physical_pf_smoke

        region_key = str(payload.get("region_key"))
        scenario_id = str(payload.get("scenario_id"))
        bundle = self.cache.get_area_bundle(region_key)
        manifest = bundle["scenarios"].get("scenario_manifest", pd.DataFrame()).copy()
        injections = bundle["scenarios"].get("injection_timeseries", pd.DataFrame()).copy()
        scenario_rows = manifest[manifest["scenario_id"].astype(str).eq(scenario_id)].copy()
        if scenario_rows.empty:
            raise KeyError(f"Scenario {scenario_id} is not present in selected area's scenario_manifest")
        scenario_injections = injections[injections["scenario_id"].astype(str).eq(scenario_id)].copy()
        if scenario_injections.empty:
            raise KeyError(f"Scenario {scenario_id} has no injection_timeseries rows to replay")
        what_if_id = f"{scenario_id}::dashboard_what_if_{job_id}"
        scenario_rows.loc[:, "scenario_id"] = what_if_id
        if "graph_id" in scenario_rows.columns:
            scenario_rows.loc[:, "graph_id"] = what_if_id
        if "scenario_family" in scenario_rows.columns:
            scenario_rows.loc[:, "scenario_family"] = "dashboard_what_if_manual_schedule"
        scenario_injections.loc[:, "scenario_id"] = what_if_id
        if "graph_id" in scenario_injections.columns:
            scenario_injections.loc[:, "graph_id"] = what_if_id

        template = scenario_injections.iloc[0].to_dict()
        node_id = payload.get("pcc_bus_id") or payload.get("asset_id") or template.get("synthetic_bus_id") or template.get("electrical_node_id")
        added_rows = []
        for row in schedule_rows:
            new_row = {column: None for column in scenario_injections.columns}
            new_row.update({key: template.get(key) for key in template.keys() if key in new_row})
            new_row["scenario_id"] = what_if_id
            if "graph_id" in new_row:
                new_row["graph_id"] = what_if_id
            for column in ["step", "time_index"]:
                if column in new_row:
                    new_row[column] = int(row.get("time_index", row.get("step", 0)))
            for column in ["active_power_kw", "p_kw"]:
                if column in new_row:
                    new_row[column] = float(row.get("p_kw", row.get("active_power_kw", 0)) or 0)
            for column in ["reactive_power_kvar", "q_kvar"]:
                if column in new_row:
                    new_row[column] = float(row.get("q_kvar", row.get("reactive_power_kvar", 0)) or 0)
            for column in ["asset_id", "electrical_node_id", "synthetic_bus_id", "simbench_node_id", "pcc_bus_id"]:
                if column in new_row:
                    new_row[column] = node_id
            if "injection_type" in new_row:
                new_row["injection_type"] = "dashboard_what_if_ev_schedule"
            if "profile_source" in new_row:
                new_row["profile_source"] = "dashboard_manual_schedule"
            added_rows.append(new_row)

        job_root = self.root / job_id
        scenario_root = job_root / "scenario_root"
        solver_root = job_root / "solver_root"
        scenario_root.mkdir(parents=True, exist_ok=True)
        solver_root.mkdir(parents=True, exist_ok=True)
        pd.concat([scenario_rows], ignore_index=True).to_parquet(scenario_root / "scenario_manifest.parquet", index=False)
        pd.concat([scenario_injections, pd.DataFrame(added_rows)], ignore_index=True).to_parquet(scenario_root / "injection_timeseries.parquet", index=False)
        pd.DataFrame(columns=["scenario_id", "secondary_area_id", "rejection_reason"]).to_parquet(
            scenario_root / "scenario_candidate_rejections.parquet",
            index=False,
        )
        (scenario_root / "source_dataset_manifest.json").write_text(json.dumps({
            "source": "dashboard_what_if_manual_schedule",
            "baseline_scenario_id": scenario_id,
            "what_if_scenario_id": what_if_id,
            "caveat": "Operator what-if screening scenario; not UKPN approval.",
        }, indent=2), encoding="utf-8")

        self._update_job(job_id, progress=25, eta_seconds=None, status="running_real_pf")
        outputs = run_v3_physical_pf_smoke(
            topology_root=bundle["topology_root"],
            scenario_root=scenario_root,
            solver_root=solver_root,
            pf_mode=str(payload.get("pf_mode") or "peak"),
            pf_detail_mode="critical",
            worker_id=f"dashboard_{job_id}",
            shard_id=job_id,
            reuse_existing=True,
        )
        labels = pd.read_parquet(outputs["labels"]) if Path(outputs["labels"]).exists() else pd.DataFrame()
        result = {
            "state": _state_from_real_pf_labels(labels),
            "engine": "queued_pandapower_v3_physical_pf",
            "baseline_scenario_id": scenario_id,
            "what_if_scenario_id": what_if_id,
            "solver_root": str(solver_root),
            "scenario_root": str(scenario_root),
            "label_rows": int(len(labels)),
            "max_loading_percent": float(labels["max_loading_percent"].max()) if "max_loading_percent" in labels and not labels.empty else None,
            "v_min_pu": float(labels["v_min_pu"].min()) if "v_min_pu" in labels and not labels.empty else None,
            "primary_class": labels["primary_class"].astype(str).iloc[0] if "primary_class" in labels and not labels.empty else "UNKNOWN",
            "caveat": "Pandapower-backed screening result only; not accepted by UKPN and not operational approval.",
        }
        self._update_job(job_id, status="complete", progress=100, eta_seconds=0, result=result)

    def _update_job(self, job_id: str, **updates) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.update(updates)
            job["updated_at"] = int(time.time())
            current = dict(job)
        self._write_job(current)

    def _write_job(self, job: dict) -> None:
        job_root = Path(job["artifact_root"])
        job_root.mkdir(parents=True, exist_ok=True)
        (job_root / "job_result.json").write_text(json.dumps(_jsonable(job), indent=2), encoding="utf-8")


def _scenario_load_payload_to_metric_series(scenario_payload: dict) -> list[dict]:
    by_step: dict[int, dict] = {}
    for row in scenario_payload.get("step_totals", []) or []:
        step = int(float(row.get("step", row.get("time_index", 0)) or 0))
        by_step.setdefault(step, {"step": step, "max_loading_percent": 0, "min_v_pu": None})
    for row in scenario_payload.get("bus_step_results", []) or []:
        step = int(float(row.get("step", 0) or 0))
        current = by_step.setdefault(step, {"step": step, "max_loading_percent": 0, "min_v_pu": None})
        vm = row.get("vm_pu")
        try:
            vm = float(vm)
        except Exception:
            continue
        if vm > 0:
            current["min_v_pu"] = vm if current["min_v_pu"] is None else min(float(current["min_v_pu"]), vm)
    for key in ["line_step_results", "trafo_step_results"]:
        for row in scenario_payload.get(key, []) or []:
            step = int(float(row.get("step", 0) or 0))
            current = by_step.setdefault(step, {"step": step, "max_loading_percent": 0, "min_v_pu": None})
            try:
                loading = float(row.get("loading_percent") or 0)
            except Exception:
                loading = 0
            current["max_loading_percent"] = max(float(current.get("max_loading_percent") or 0), loading)
    return [by_step[step] for step in sorted(by_step)]


def _state_from_real_pf_labels(labels: pd.DataFrame) -> str:
    if labels.empty:
        return "warn"
    converged = labels["pf_converged"].fillna(False).astype(bool).all() if "pf_converged" in labels else True
    if not converged:
        return "reject"
    primary = labels["primary_class"].fillna("UNKNOWN").astype(str).str.upper().tolist() if "primary_class" in labels else []
    if any(value in {"VIOLATION", "INFEASIBLE"} for value in primary):
        return "reject"
    if any(value == "NEAR" for value in primary):
        return "warn"
    max_loading = labels["max_loading_percent"].max() if "max_loading_percent" in labels else 0
    min_v = labels["v_min_pu"].min() if "v_min_pu" in labels else 1.0
    if pd.notna(max_loading) and float(max_loading) >= 100:
        return "reject"
    if pd.notna(min_v) and float(min_v) < 0.94:
        return "reject"
    if (pd.notna(max_loading) and float(max_loading) >= 85) or (pd.notna(min_v) and float(min_v) < 0.96):
        return "warn"
    return "pass"


def run_flask_server(args: argparse.Namespace, cache: AreaCache) -> None:
    app = Flask(__name__, static_folder=None)
    static_root = args.static_root.resolve()
    auth_manager = AuthManager(args.auth_config)
    simulation_jobs = SimulationJobManager(SIMULATION_JOB_ROOT, cache)
    allow_local_tokens = str(os.environ.get("DASHBOARD_ALLOW_LOCAL_TOKENS", "")).lower() in {"1", "true", "yes", "on"}

    def json_response(payload: dict | list, status: int = 200):
        data = json.dumps(_jsonable(payload), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        response = Response(data, status=status, mimetype="application/json")
        response.headers["Cache-Control"] = "no-cache"
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return response

    @app.before_request
    def handle_options():
        if request.method == "OPTIONS":
            return json_response({})
        return None

    @app.get("/health")
    def api_health():
        return json_response(
            {
                "status": "ok",
                "service": "final-twin-support",
                "policy_area_count": int(len(cache.policy)),
                "cache_area_limit": int(cache.max_areas),
            }
        )

    def request_session(permission: str | None = None) -> tuple[dict | None, Response | None]:
        header = request.headers.get("Authorization", "")
        token = header.removeprefix("Bearer ").strip() if header.startswith("Bearer ") else ""
        session = auth_manager.verify_token(token)
        if not session and (allow_local_tokens or request.remote_addr in {"127.0.0.1", "::1", "localhost"}):
            session = auth_manager.local_dev_session(token)
        if not session:
            return None, json_response({"error": "Authentication required"}, status=401)
        if permission and not auth_manager.has_permission(session, permission):
            return session, json_response({"error": "Forbidden", "required_permission": permission, "role": session.get("role")}, status=403)
        return session, None

    def filter_for_role(payload: dict, session: dict, *, endpoint: str) -> dict:
        role = str(session.get("role") or "")
        if auth_manager.has_permission(session, "read:raw"):
            return payload
        filtered = dict(payload)
        if endpoint == "area_detail":
            filtered.pop("tables", None)
            filtered["tables"] = {"note": "Raw topology and PF tables require operator/researcher permission."}
            filtered["quality"] = {
                "class_counts": payload.get("quality", {}).get("class_counts", {}),
                "restricted": "Topology QA/raw grid internals hidden for this role.",
            }
        if role == "consumer":
            filtered.pop("station_metadata_by_id", None)
            filtered["consumer_notice"] = "Consumer role receives simplified EV availability/capacity context only."
        return filtered

    @app.post("/api/auth/login")
    def api_login():
        body = request.get_json(silent=True) or {}
        session = auth_manager.login(body.get("operatorId") or body.get("userId"), body.get("key") or body.get("password"))
        if not session:
            return json_response({"error": "Invalid credentials"}, status=401)
        public_session = dict(session)
        token = public_session.pop("token")
        return json_response({"token": token, "session": public_session})

    @app.post("/api/auth/guest")
    def api_guest_login():
        session = auth_manager.guest_session()
        public_session = dict(session)
        token = public_session.pop("token")
        return json_response({"token": token, "session": public_session})

    @app.get("/api/auth/session")
    def api_session():
        session, error_response = request_session()
        if error_response:
            return error_response
        public_session = dict(session)
        public_session.pop("token", None)
        return json_response({"session": public_session})

    @app.post("/api/auth/logout")
    def api_logout():
        return json_response({"status": "ok"})

    @app.post("/api/request-access")
    def api_request_access():
        return json_response(auth_manager.create_access_request())

    @app.get("/api/check-status")
    def api_check_status():
        return json_response(auth_manager.access_request_status(request.args.get("id", "")))

    @app.post("/api/approve-request")
    def api_approve_request():
        body = request.get_json(silent=True) or {}
        ok = auth_manager.approve_access_request(body.get("requestId"))
        return json_response({"status": "approved" if ok else "missing"}, status=200 if ok else 404)

    @app.get("/api/pf-surrogate/coverage")
    def api_coverage():
        _session, error_response = request_session("read:dashboard")
        if error_response:
            return error_response
        return json_response(cache.coverage())

    @app.get("/api/pf-surrogate/coverage/summary")
    def api_coverage_summary():
        _session, error_response = request_session("read:dashboard")
        if error_response:
            return error_response
        return json_response(cache.scenario_coverage_summary())

    @app.get("/api/pf-surrogate/opf/status")
    def api_opf_status():
        _session, error_response = request_session("read:dashboard")
        if error_response:
            return error_response
        return json_response(_opf_status())

    @app.get("/api/pf-surrogate/areas/<region_key>/scenarios/<path:scenario_id>/opf-evidence")
    def api_opf_scenario_evidence(region_key: str, scenario_id: str):
        _session, error_response = request_session("read:dashboard")
        if error_response:
            return error_response
        return json_response(_opf_scenario_evidence(region_key, unquote(scenario_id)))

    @app.get("/api/pf-surrogate/areas/<region_key>/scenarios/<path:scenario_id>/opf-overlay")
    def api_opf_scenario_overlay(region_key: str, scenario_id: str):
        _session, error_response = request_session("read:dashboard")
        if error_response:
            return error_response
        return json_response(_opf_scenario_overlay(region_key, unquote(scenario_id)))

    @app.get("/api/pf-surrogate/areas/<region_key>/scenario-coverage")
    def api_region_scenario_coverage(region_key: str):
        _session, error_response = request_session("read:dashboard")
        if error_response:
            return error_response
        return json_response(cache.region_scenario_coverage(region_key))

    @app.get("/api/pf-surrogate/areas/<region_key>/scenario-resolve")
    def api_scenario_resolve(region_key: str):
        _session, error_response = request_session("read:dashboard")
        if error_response:
            return error_response
        return json_response(cache.resolve_scenario_with_coverage(region_key, request.args.get("scenario") or request.args.get("scenario_id") or ""))

    @app.get("/api/pf-surrogate/areas/<region_key>/detail")
    def api_area_detail(region_key: str):
        session, error_response = request_session("read:dashboard")
        if error_response:
            return error_response
        try:
            return json_response(filter_for_role(cache.area_detail(region_key), session, endpoint="area_detail"))
        except Exception as exc:  # pragma: no cover - local operator endpoint
            traceback.print_exc()
            payload = {
                "error": "Object detail unavailable",
                "error_type": exc.__class__.__name__,
            }
            if _session_can_see_local_paths(session):
                payload["detail"] = repr(exc)
            return json_response(payload, status=404)

    @app.get("/api/pf-surrogate/areas/<region_key>/scenarios/<path:scenario_id>/coverage")
    def api_scenario_coverage(region_key: str, scenario_id: str):
        _session, error_response = request_session("read:dashboard")
        if error_response:
            return error_response
        return json_response(cache.scenario_coverage(region_key, unquote(scenario_id)))

    @app.get("/api/pf-surrogate/areas/<region_key>/scenarios/<path:scenario_id>/advisory-context")
    def api_advisory_context(region_key: str, scenario_id: str):
        _session, error_response = request_session("read:ev")
        if error_response:
            return error_response
        try:
            return json_response(cache.advisory_context(region_key, unquote(scenario_id)))
        except Exception as exc:  # pragma: no cover - local operator endpoint
            traceback.print_exc()
            return json_response({"error": repr(exc)}, status=500)

    @app.get("/api/pf-surrogate/areas/<region_key>/objects/<object_type>/<path:object_id>")
    def api_object_detail(region_key: str, object_type: str, object_id: str):
        session, error_response = request_session("read:dashboard")
        if error_response:
            return error_response
        try:
            return json_response(_object_detail_payload(
                cache,
                session,
                region_key,
                object_type,
                object_id,
                scenario_id=request.args.get("scenario_id"),
                step=int(request.args.get("step") or 0),
                bundle_key=request.args.get("bundle_key") or "v3",
            ))
        except Exception as exc:  # pragma: no cover - local operator endpoint
            traceback.print_exc()
            return json_response({"error": repr(exc)}, status=500)

    @app.get("/api/pf-surrogate/areas/<region_key>/stations/<path:station_id>/trace")
    def api_station_trace(region_key: str, station_id: str):
        session, error_response = request_session("read:ev")
        if error_response:
            return error_response
        try:
            extra_values = {
                request.args.get("asset_id"),
                request.args.get("synthetic_bus_id"),
                request.args.get("pcc_bus_id"),
            }
            return json_response(_station_trace_payload(
                cache,
                session,
                region_key,
                unquote(station_id),
                scenario_id=request.args.get("scenario_id"),
                bundle_key=request.args.get("bundle_key") or "v3",
                extra_values=extra_values,
            ))
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            return json_response({"error": repr(exc)}, status=500)

    @app.get("/api/pf-surrogate/areas/<region_key>/stations/<path:station_id>/sessions")
    def api_station_sessions(region_key: str, station_id: str):
        session, error_response = request_session("read:ev")
        if error_response:
            return error_response
        try:
            extra_values = {
                request.args.get("asset_id"),
                request.args.get("synthetic_bus_id"),
                request.args.get("pcc_bus_id"),
            }
            return json_response(_station_sessions_payload(
                cache,
                session,
                region_key,
                unquote(station_id),
                scenario_id=request.args.get("scenario_id"),
                bundle_key=request.args.get("bundle_key") or "v3",
                extra_values=extra_values,
            ))
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            return json_response({"error": repr(exc)}, status=500)

    @app.get("/api/pf-surrogate/areas/<region_key>/scenario-loads/<safe_scenario_id>")
    def api_scenario_load(region_key: str, safe_scenario_id: str):
        _session, error_response = request_session("read:ev")
        if error_response:
            return error_response
        try:
            return json_response(cache.scenario_load(region_key, safe_scenario_id))
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            return json_response({"error": repr(exc)}, status=500)

    @app.get("/api/pf-surrogate/areas/<region_key>/scenario-loads/<safe_scenario_id>/<part>")
    def api_scenario_part(region_key: str, safe_scenario_id: str, part: str):
        _session, error_response = request_session("read:ev")
        if error_response:
            return error_response
        try:
            return json_response(cache.scenario_load_part(region_key, safe_scenario_id, part))
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            return json_response({"error": repr(exc)}, status=500)

    @app.get("/api/pf-surrogate/areas/<region_key>/scenario-loads/<safe_scenario_id>/<part>/<int:chunk_index>")
    def api_scenario_part_chunk(region_key: str, safe_scenario_id: str, part: str, chunk_index: int):
        _session, error_response = request_session("read:ev")
        if error_response:
            return error_response
        try:
            return json_response(cache.scenario_load_part(region_key, safe_scenario_id, part, chunk_index))
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            return json_response({"error": repr(exc)}, status=500)

    @app.post("/api/pf-surrogate/simulation-jobs")
    def api_simulation_submit():
        session, error_response = request_session("simulate")
        if error_response:
            return error_response
        body = request.get_json(silent=True) or {}
        return json_response(_public_job_for_session(simulation_jobs.submit(session=session, payload=body), session), status=202)

    @app.get("/api/pf-surrogate/simulation-jobs")
    def api_simulation_list():
        session, error_response = request_session("simulate")
        if error_response:
            return error_response
        return json_response({"jobs": [_public_job_for_session(job, session) for job in simulation_jobs.list_jobs()]})

    @app.get("/api/pf-surrogate/simulation-jobs/<job_id>")
    def api_simulation_get(job_id: str):
        session, error_response = request_session("simulate")
        if error_response:
            return error_response
        job = simulation_jobs.get(job_id)
        if not job:
            return json_response({"error": "Unknown simulation job"}, status=404)
        return json_response(_public_job_for_session(job, session))

    @app.get("/")
    @app.get("/final-twin")
    @app.get("/final-twin/<path:_path>")
    def final_twin(_path: str = ""):
        return send_from_directory(static_root, "index.html")

    @app.get("/<path:rel_path>")
    def static_file(rel_path: str):
        candidate = (static_root / rel_path).resolve()
        if not str(candidate).startswith(str(static_root)) or not candidate.exists() or candidate.is_dir():
            return send_from_directory(static_root, "index.html")
        return send_from_directory(static_root, rel_path)

    print(f"Serving PF surrogate dashboard with Flask at http://{args.host}:{args.port}/final-twin")
    print(f"Static root: {args.static_root}")
    print(f"Policy: {args.policy} ({len(cache.area_to_root)} areas)")
    print(f"Auth config: {args.auth_config}")
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


def main() -> None:
    args = parse_args()
    cache = AreaCache(args.policy, max_areas=args.cache_areas)
    if Flask is not None:
        run_flask_server(args, cache)
        return
    server = DashboardServer((args.host, args.port), DashboardHandler, static_root=args.static_root, area_cache=cache)
    print(f"Serving PF surrogate dashboard at http://{args.host}:{args.port}/final-twin")
    print(f"Static root: {args.static_root}")
    print(f"Policy: {args.policy} ({len(cache.area_to_root)} areas)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping dashboard server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
