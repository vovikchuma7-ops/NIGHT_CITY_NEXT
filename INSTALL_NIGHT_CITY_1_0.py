\
#!/usr/bin/env python
"""Install the NIGHT CITY 1.0 hardening patch with per-file backups."""
from __future__ import annotations
import argparse, shutil, time, uuid
from pathlib import Path
PATCH_ROOT = Path(__file__).resolve().parent / "PATCH_FILES"
FILES = (
    "jarvis/plugins/file_tools.py", "jarvis/plugins/code_tools.py",
    "jarvis/plugins/agent_backend_tools.py", "jarvis/core/orchestrator.py",
    "jarvis/core/swarm.py", "jarvis/utils/files.py", "jarvis/utils/shell.py",
    "tests/test_night_city_hardening.py",
)
def main() -> int:
    parser=argparse.ArgumentParser(description="Install NIGHT CITY 1.0 hardening patch")
    parser.add_argument("--project",default=".",help="NIGHT CITY project directory")
    args=parser.parse_args(); project=Path(args.project).expanduser().resolve()
    required=[project/"jarvis/core/orchestrator.py",project/"jarvis/plugins/file_tools.py"]
    missing=[p for p in required if not p.is_file()]
    if missing:
        print("ERROR: this does not look like a NIGHT CITY project:")
        for p in missing: print(f"  missing: {p}")
        return 2
    absent=[PATCH_ROOT/rel for rel in FILES if not (PATCH_ROOT/rel).is_file()]
    if absent:
        print("ERROR: patch package is incomplete:")
        for p in absent: print(f"  missing: {p}")
        return 3
    backup_root=project/"data"/"patch_backups"/(time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:8])
    installed=[]
    try:
        for rel in FILES:
            source=PATCH_ROOT/rel; target=project/rel; target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                backup=backup_root/rel; backup.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(target,backup)
            temp=target.with_name(target.name+".nightcity_tmp"); shutil.copy2(source,temp); temp.replace(target)
            installed.append(rel)
    except Exception as exc:
        print(f"ERROR: installation stopped: {type(exc).__name__}: {exc}")
        print(f"Backups (if any): {backup_root}"); return 4
    print("NIGHT CITY 1.0 hardening patch installed.")
    print(f"Project: {project}\nFiles installed: {len(installed)}")
    for rel in installed: print(f"  OK  {rel}")
    print(f"Backups: {backup_root if backup_root.exists() else '(no previous files needed backup)'}")
    print("\nNext:\n  .\\venv\\Scripts\\python.exe -m compileall -q jarvis tests\n  .\\venv\\Scripts\\python.exe -m pytest -q tests")
    return 0
if __name__=="__main__": raise SystemExit(main())
