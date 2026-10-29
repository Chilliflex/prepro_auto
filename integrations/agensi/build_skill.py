"""Build the submission ZIP from an explicit source-file allowlist."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent / "prepro-auto"
FILES = (
    "SKILL.md", "README.md", "LICENSE", "requirements.txt",
    "config.example.json", ".env.example",
    "scripts/prepro_auto_agent.py", "scripts/setup.py",
    "references/setup.md", "references/workflows.md", "references/training.md",
    "references/commands.md", "examples/sample.csv", "examples/training-spec.json",
)


def build(destination=None):
    destination = Path(destination) if destination else ROOT / "dist/agensi/prepro-auto-skill-1.1.1.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = []
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(FILES):
            data = (SOURCE / name).read_bytes()
            info = zipfile.ZipInfo(name, (2026, 10, 23, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
            manifest.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    checksum = hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_suffix(".sha256").write_text(checksum + "  " + destination.name + "\n", encoding="utf-8")
    destination.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return destination


if __name__ == "__main__":
    print(build())
