"""Fail if private files or obvious machine-specific paths enter a source-only release."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_JSON = {"input_schema.json", "ablation_matrix.json"}
PUBLIC_EXT = {".py", ".md", ".yaml", ".yml", ".sh"}
PRIVATE_DIRS = {
    "runs", "logs", "data", "dataset", "local_inputs", "pretrained", "preprocessed",
    "source_data", "checkpoints", "save", "results", "outputs", "audit", "recovered",
    "__pycache__", ".venv", ".pytest_cache", "bert-base-cased",
}
# Construct path alternatives in components so this scanner does not flag its own source.
ABSOLUTE_PATH = re.compile(
    r"""(?<![A-Za-z0-9.])/(?:home|Users|root|workspace|mnt|scratch|media|private)/[^\s"'<>]+|\b[A-Za-z]:[\\/][^\s"'<>]+"""
)
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(?:com|org|net|edu|gov|cn|io|ac\.uk)\b")
problems = []
for p in sorted(ROOT.rglob("*")):
    rel = p.relative_to(ROOT)
    if ".git" in rel.parts:
        continue
    if p.is_symlink():
        problems.append(f"Symlink: {rel}")
        continue
    if not p.is_file():
        continue
    if set(rel.parts) & PRIVATE_DIRS:
        problems.append(f"Generated/private location: {rel}")
        continue
    if not (rel.as_posix() in PUBLIC_JSON or p.name == ".gitignore" or p.suffix in PUBLIC_EXT):
        problems.append(f"Unexpected release file: {rel}")
        continue
    content = p.read_text(encoding="utf-8-sig")
    if ABSOLUTE_PATH.search(content):
        problems.append(f"Possible absolute path: {rel}")
    if EMAIL.search(content):
        problems.append(f"Possible email address: {rel}")
    if re.search(r"(?i)\b(?:api[_-]?key|access[_-]?token|password)\s*[:=]\s*['\"][^'\"]+['\"]", content):
        problems.append(f"Possible embedded credential: {rel}")
if problems:
    print("\n".join(problems))
    sys.exit(1)
print("PASS: source-only release file and basic privacy checks")
