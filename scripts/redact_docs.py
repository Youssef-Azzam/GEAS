"""Redact all absolute paths, local user directories, and secrets in markdown, latex, and bibtex files in place."""

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Directories to ignore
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

def make_path_pattern(path_parts: list[str]) -> re.Pattern:
    """Compile a regex to match paths with slash, backslash, or LaTeX backslash separators."""
    drive = r"[A-Za-z]:"
    sep = r"(?:\\|/|\\textbackslash\s*)"
    pattern_str = drive + sep + sep.join(re.escape(part) for part in path_parts)
    return re.compile(pattern_str, re.IGNORECASE)

# Exact replacement patterns (order is important: replace longer/more specific paths first)
REPLACEMENTS = [
    # Hugging Face tokens
    (re.compile(r"hf_[A-Za-z0-9]{12,}"), "<HF_TOKEN_REDACTED>"),

    # Local Windows User Paths
    (make_path_pattern(["Users", "youss"]), "<USER_HOME>"),
    (re.compile(r"[A-Za-z]:\\Users\\youss", re.IGNORECASE), "<USER_HOME>"),
    (re.compile(r"[A-Za-z]:/Users/youss", re.IGNORECASE), "<USER_HOME>"),

    # Specific project workspaces
    (make_path_pattern(["coding", "Projects", "USSEE", "Implementations", "DigitalTwin.2.0"]), "<PROJECT_ROOT>"),
    (make_path_pattern(["coding", "Projects", "USSEE", "Implementations", "grid-ev-advisory"]), "<PROJECT_WORKSPACE_ROOT>/grid-ev-advisory"),
    (make_path_pattern(["coding", "Projects", "USSEE", "Implementations", "DigitalTwin_final"]), "<PROJECT_WORKSPACE_ROOT>/DigitalTwin_final"),
    (make_path_pattern(["coding", "Projects", "USSEE", "Implementations", "project_archive_not_for_git"]), "<PROJECT_WORKSPACE_ROOT>/project_archive_not_for_git"),

    (make_path_pattern(["coding", "Projects", "USSEE", "Implementations"]), "<PROJECT_WORKSPACE_ROOT>"),
    (make_path_pattern(["coding", "Projects", "USSEE"]), "<PROJECT_PARENT_ROOT>"),
    (make_path_pattern(["coding"]), "<LOCAL_CODING_ROOT>"),
]

def find_documentation_files(root_dir: Path) -> list[Path]:
    doc_files = []
    for root, dirs, files in os.walk(root_dir):
        # Filter directories in-place
        dirs[:] = [
            d for d in dirs
            if d not in IGNORE_DIRS
            and not d.startswith(".venv")
            and not d.startswith("kaggle_")
            and not d.startswith("opf_ac_ev")
            and not d.startswith("snapshot=")
        ]

        for file in files:
            ext = Path(file).suffix.lower()
            if ext in (".md", ".tex", ".bib"):
                doc_files.append(Path(root) / file)
    return doc_files

def redact_file(file_path: Path) -> bool:
    try:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return False

    original_content = content
    modified = False

    is_latex = file_path.suffix.lower() in (".tex", ".bib")

    # Apply replacements
    for pattern, placeholder in REPLACEMENTS:
        if pattern.search(content):
            actual_placeholder = placeholder
            if is_latex:
                # Escape underscores for LaTeX compiler compatibility
                actual_placeholder = actual_placeholder.replace("_", "\\_")
            content = pattern.sub(actual_placeholder, content)
            modified = True

    if modified and content != original_content:
        try:
            file_path.write_text(content, encoding="utf-8")
            return True
        except Exception as e:
            print(f"Error writing {file_path}: {e}")
            return False

    return False

def main():
    print("Starting in-place redaction of sensitive project paths and tokens in md, tex, bib files...")
    doc_files = find_documentation_files(PROJECT_ROOT)
    print(f"Found {len(doc_files)} files to process.")

    redacted_count = 0
    for f in doc_files:
        relative_path = f.relative_to(PROJECT_ROOT).as_posix()
        if redact_file(f):
            print(f"  [REDACTED] {relative_path}")
            redacted_count += 1

    print(f"Redaction complete. Modified {redacted_count} files.")

if __name__ == "__main__":
    main()
