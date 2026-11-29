from __future__ import annotations

import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    root = Path.cwd()
    if not (root / "jarvis" / "plugins").is_dir():
        root = script_dir

    patch_root = script_dir / "PATCH_FILES"
    files = [
        Path("jarvis/plugins/base.py"),
        Path("jarvis/plugins/registry.py"),
        Path("jarvis/core/orchestrator.py"),
        Path("tests/test_tool_contracts.py"),
    ]

    missing = [str(path) for path in files[:3] if not (root / path).is_file()]
    if missing:
        print("ERROR: NIGHT CITY project root was not detected.")
        print("Run this installer from C:\\\\NIGHT_CITY_NEXT after extracting the ZIP.")
        print("Missing: " + ", ".join(missing))
        return 2

    missing_patch = [str(path) for path in files if not (patch_root / path).is_file()]
    if missing_patch:
        print("ERROR: Patch archive is incomplete: " + ", ".join(missing_patch))
        return 2

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = root / "data" / "patch_backups" / f"tool-fix-{stamp}"
    copied: list[Path] = []

    try:
        for relative in files:
            target = root / relative
            source = patch_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                backup_target = backup / relative
                backup_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, backup_target)
            shutil.copy2(source, target)
            copied.append(relative)

        check = subprocess.run(
            [sys.executable, "-m", "compileall", "-q", "jarvis", "tests"],
            cwd=root,
            check=False,
        )
        if check.returncode != 0:
            raise RuntimeError("Python compile check failed; restoring backups.")

    except Exception as exc:
        for relative in reversed(copied):
            backup_target = backup / relative
            target = root / relative
            if backup_target.exists():
                shutil.copy2(backup_target, target)
            elif relative == Path("tests/test_tool_contracts.py") and target.exists():
                target.unlink()
        print(f"INSTALL FAILED: {exc}")
        print("Previous source files were restored where backups existed.")
        return 1

    print("NIGHT CITY tool validation patch installed.")
    print(f"Backup: {backup}")
    print("Python compile check: PASSED")
    print()
    print("Next run:")
    print("  .\\\\venv\\\\Scripts\\\\python.exe -m pytest -q tests")
    print("  .\\\\venv\\\\Scripts\\\\python.exe -m jarvis.main --check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
