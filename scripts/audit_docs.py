"""Audit all markdown, latex, and bibtex files in the repository (except EV-side and ignore dirs) for:
1. Sensitive information (local paths like C:\\Users\\, HF tokens, etc.)
2. Claim boundary violations:
   - Digital twin claiming to represent exact underground topology rather than representative network.
   - Claims of global nonlinear AC OPF solving without radial branch-flow SOCP relaxation validation.
   - Claims of runtime advisory service outputting OK for mock/unaccepted checkpoints.
3. Proper metric labeling (measured, measured_smoke, measured_canary, interrupted_partial, projected_final, acceptance_target).
"""

import os
import re
import sys
import io
import json
from pathlib import Path

# Reconfigure stdout to support UTF-8 on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Comprehensive ignore list
IGNORE_DIRS = {
    ".venv",
    ".git",
    "node_modules",
    "__pycache__",
    "EV-side",
    ".uv-cache",
    ".pytest_cache",
    ".vscode",
    ".claude",
    ".obsidian",
    "archive",
    "archive thesis",
    "tmp_eda_check",
    "curriculum-pack",
    "rootbox",
    "memory",
    "logs",
}

# Sensitive regexes
HF_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{12,}")
USER_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9_.-]+", re.IGNORECASE)
GENERIC_ABS_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s,;\"']{10,}", re.IGNORECASE)
POSSIBLE_SECRET_RE = re.compile(r"(password|secret|token|key)\s*=\s*['\"][A-Za-z0-9_-]{8,}['\"]", re.IGNORECASE)

# Claim violations regexes/heuristics
CLAIM_1_VIOLATIONS = [
    (re.compile(r"exact underground (cable )?topology", re.IGNORECASE), "Implies exact underground topology rather than representative network"),
    (re.compile(r"true physical (cable )?routes", re.IGNORECASE), "Implies true physical cable routes rather than representative network"),
    (re.compile(r"exact hidden topology", re.IGNORECASE), "Implies exact hidden topology"),
]

CLAIM_2_VIOLATIONS = [
    (re.compile(r"global nonlinear AC-?OPF solver", re.IGNORECASE), "Claims global nonlinear AC OPF solver directly"),
    (re.compile(r"solved global AC-?OPF", re.IGNORECASE), "Claims solved global AC OPF"),
]

CLAIM_3_VIOLATIONS = [
    (re.compile(r"confident OK for mock", re.IGNORECASE), "Claims confident OK for mock checkpoints"),
    (re.compile(r"approve.*mock checkpoint", re.IGNORECASE), "Claims approval for mock checkpoint"),
]

METRIC_STATUSES = [
    "measured",
    "measured_smoke",
    "measured_canary",
    "interrupted_partial",
    "projected_final",
    "acceptance_target",
]

def find_documentation_files(root_dir: Path) -> list[Path]:
    doc_files = []
    scan_counts = {}

    for root, dirs, files in os.walk(root_dir):
        # Filter directories in-place to avoid descending into them
        dirs[:] = [
            d for d in dirs
            if d not in IGNORE_DIRS
            and not d.startswith(".venv")
            and not d.startswith("kaggle_")
            and not d.startswith("opf_ac_ev")
            and not d.startswith("snapshot=")
        ]

        rel_root = Path(root).relative_to(root_dir).as_posix()
        top_level = rel_root.split("/")[0] if rel_root and rel_root != "." else "root"

        for file in files:
            ext = Path(file).suffix.lower()
            if ext in (".md", ".tex", ".bib"):
                p = Path(root) / file
                doc_files.append(p)
                scan_counts[top_level] = scan_counts.get(top_level, 0) + 1

    print("Documentation file count breakdown by directory:")
    for dir_name, count in sorted(scan_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {dir_name}/: {count} files")

    return doc_files

def audit_file(file_path: Path):
    relative_path = file_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    content = ""
    try:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        return {"file": relative_path, "error": str(e), "findings": []}

    findings = []
    lines = content.splitlines()

    for i, line in enumerate(lines, 1):
        # 1. Sensitive scans
        if HF_TOKEN_RE.search(line):
            findings.append({
                "line": i,
                "type": "SENSITIVE_HF_TOKEN",
                "text": line.strip(),
                "details": "Contains Hugging Face token pattern"
            })
        if USER_PATH_RE.search(line):
            findings.append({
                "line": i,
                "type": "SENSITIVE_USER_PATH",
                "text": line.strip(),
                "details": "Contains local user directory path"
            })
        elif GENERIC_ABS_PATH_RE.search(line):
            # Check if it contains PROJECT_ROOT variants or known benign ones
            if "DigitalTwin.2.0" not in line or "Users" in line:
                findings.append({
                    "line": i,
                    "type": "SENSITIVE_ABS_PATH",
                    "text": line.strip(),
                    "details": "Contains hardcoded absolute path"
                })
        if POSSIBLE_SECRET_RE.search(line):
            findings.append({
                "line": i,
                "type": "SENSITIVE_SECRET",
                "text": line.strip(),
                "details": "Possible hardcoded secret/password"
            })

        # 2. Claim Violations
        for pattern, desc in CLAIM_1_VIOLATIONS:
            if pattern.search(line):
                findings.append({
                    "line": i,
                    "type": "CLAIM_1_VIOLATION",
                    "text": line.strip(),
                    "details": desc
                })
        for pattern, desc in CLAIM_2_VIOLATIONS:
            if pattern.search(line):
                findings.append({
                    "line": i,
                    "type": "CLAIM_2_VIOLATION",
                    "text": line.strip(),
                    "details": desc
                })
        for pattern, desc in CLAIM_3_VIOLATIONS:
            if pattern.search(line):
                findings.append({
                    "line": i,
                    "type": "CLAIM_3_VIOLATION",
                    "text": line.strip(),
                    "details": desc
                })

        # 3. Numeric/metric checks: if line has specific metrics (e.g. percentages)
        metric_match = re.search(r"\b\d+(\.\d+)?%\s*", line)
        if metric_match:
            has_status = any(status in line for status in METRIC_STATUSES)
            # Exclude lines that are part of table formatting, markdown links, or obvious headers, and latex lines that might use % as comments
            if not has_status and not line.strip().startswith("|") and not "http" in line and not line.strip().startswith("#") and not line.strip().startswith("%"):
                findings.append({
                    "line": i,
                    "type": "METRIC_WITHOUT_STATUS",
                    "text": line.strip(),
                    "details": "Numeric percentage metric found without explicit status tag"
                })

    return {"file": relative_path, "findings": findings}

def main():
    print("Starting audit of documentation (md, tex, bib)...")
    doc_files = find_documentation_files(PROJECT_ROOT)
    print(f"Found {len(doc_files)} files to audit.")

    total_findings = 0
    file_reports = []

    for f in doc_files:
        report = audit_file(f)
        if "error" in report:
            print(f"Error reading {report['file']}: {report['error']}")
            continue
        if report["findings"]:
            file_reports.append(report)
            total_findings += len(report["findings"])
            print(f"\n[!] File: {report['file']} - {len(report['findings'])} findings:")
            for finding in report["findings"]:
                print(f"  Line {finding['line']} [{finding['type']}]: {finding['details']}")
                print(f"    Line content: {finding['text'][:120]}")
        else:
            pass

    print(f"\nAudit complete. Total findings: {total_findings} across {len(file_reports)} files.")

    # Save report
    report_path = PROJECT_ROOT / "data" / "project_intelligence" / "doc_audit_report.json"
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(file_reports, rf, indent=2)
    print(f"Saved detailed audit report to {report_path.as_posix()}")

if __name__ == "__main__":
    main()
