"""Release checks (standard library only).

python .github/scripts/check_release.py versions [vX.Y.Z]   every version string agrees (and the tag)
python .github/scripts/check_release.py dist DIR [--all]    contents of the built sdist and wheels
"""

from __future__ import annotations

import re
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WHEEL_PLATFORMS = ("manylinux.*x86_64", "manylinux.*aarch64", "macosx.*arm64", "macosx.*x86_64", "win_amd64")


def versions() -> dict[str, str]:
    patterns = {
        "pyproject.toml": r'^version = "([^"]+)"',
        "CMakeLists.txt": r"^project\(previc VERSION ([\d.]+)",
        "python/previc/__init__.py": r'^__version__ = "([^"]+)"',
        "core/src/previc.c": r'previc_version_string\(void\) \{ return "([^"]+)"',
        "CITATION.cff": r'^version: "?([^"\n]+)"?',
    }
    out = {}
    for name, pat in patterns.items():
        m = re.search(pat, (ROOT / name).read_text(encoding="utf-8"), re.M)
        out[name] = m.group(1) if m else "not found"
    header = (ROOT / "core/include/previc.h").read_text(encoding="utf-8")
    parts = [re.search(rf"PREVIC_VERSION_{p}\s+(\d+)", header) for p in ("MAJOR", "MINOR", "PATCH")]
    out["core/include/previc.h"] = ".".join(m.group(1) if m else "?" for m in parts)
    return out


def check_versions(tag: str | None) -> list[str]:
    found = versions()
    for name, v in found.items():
        print(f"{v:10s} {name}")
    want = tag.removeprefix("v") if tag else found["pyproject.toml"]
    errors = [f"{n} has version {v}, expected {want}" for n, v in found.items() if v != want]
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    if tag and not re.search(rf"^## \[{re.escape(want)}\] - \d{{4}}-\d\d-\d\d", changelog, re.M):
        errors.append(f"CHANGELOG.md has no dated section for {want}")
    return errors


def check_dist(folder: Path, need_all: bool) -> list[str]:
    errors = []
    version = versions()["pyproject.toml"]
    wheels, sdists = sorted(folder.glob("*.whl")), sorted(folder.glob("*.tar.gz"))
    if [s.name for s in sdists] != [f"previc-{version}.tar.gz"]:
        errors.append(f"expected one sdist previc-{version}.tar.gz, got {[s.name for s in sdists]}")
    for s in sdists:
        with tarfile.open(s) as t:
            names = {n.split("/", 1)[1] for n in t.getnames() if "/" in n}
        for f in ("LICENSE", "NOTICE", "CMakeLists.txt", "core/src/previc.c", "core/include/previc.h"):
            if f not in names:
                errors.append(f"{s.name}: {f} missing")
    if need_all:
        for plat in WHEEL_PLATFORMS:
            n = sum(bool(re.search(plat + r"\.whl$", w.name)) for w in wheels)
            if n != 1:
                errors.append(f"expected one wheel for {plat}, got {n}")
    for w in wheels:
        if not w.name.startswith(f"previc-{version}-py3-none-") or "-linux_" in w.name:
            errors.append(f"unexpected wheel name {w.name}")
        with zipfile.ZipFile(w) as z:
            names = z.namelist()
        libs = [n for n in names if re.search(r"\.(so|dylib|dll)(\.|$)", n)]
        print(w.name, libs)
        if len([n for n in libs if re.fullmatch(r"previc/(lib)?previc\.(so|dylib|dll)", n)]) != 1:
            errors.append(f"{w.name}: expected exactly one libprevic")
        extra = [n for n in libs if not n.startswith("previc/")]
        # Policy (see [tool.cibuildwheel] in pyproject.toml): only Linux wheels bundle a library.
        ok = len(extra) == 1 and "libgomp" in extra[0] if "manylinux" in w.name else not extra
        if not ok or len(libs) != 1 + len(extra):
            errors.append(f"{w.name}: unexpected bundled libraries {libs}")
    return errors


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["versions"]:
        problems = check_versions(args[1] if len(args) > 1 else None)
    elif args[:1] == ["dist"] and len(args) > 1:
        problems = check_dist(Path(args[1]), "--all" in args)
    else:
        sys.exit(__doc__)
    for p in problems:
        print("ERROR:", p)
    sys.exit(1 if problems else 0)
