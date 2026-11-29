from __future__ import annotations
import argparse, datetime, shutil, sys, zipfile
from pathlib import Path

PATCH_FILES = [
    "jarvis/utils/security.py", "jarvis/utils/files.py",
    "jarvis/plugins/file_tools.py", "jarvis/plugins/shell_tools.py",
    "jarvis/plugins/code_tools.py", "jarvis/plugins/agent_backend_tools.py",
    "jarvis/core/swarm.py",
]

def main():
    ap=argparse.ArgumentParser(description="Install NIGHT CITY Security Patch 05")
    ap.add_argument("--project", default=".", help="NIGHT CITY project directory")
    ap.add_argument("--source", default="PATCH_05_SOURCE.zip", help="Patch payload zip")
    args=ap.parse_args(); project=Path(args.project).resolve(); source=Path(args.source).resolve()
    if not (project/"jarvis"/"core"/"orchestrator.py").is_file():
        raise SystemExit(f"Not a NIGHT CITY project: {project}")
    if not source.is_file(): raise SystemExit(f"Patch payload not found: {source}")
    stamp=datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup=project/"backups"/f"patch_05_{stamp}"; backup.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(source) as z:
        names=set(z.namelist())
        missing=[n for n in PATCH_FILES if n not in names]
        if missing: raise SystemExit("Invalid patch payload; missing: "+", ".join(missing))
        for rel in PATCH_FILES:
            target=project/rel
            if target.exists():
                dest=backup/rel; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(target,dest)
        staged=project/".patch05_staging"; shutil.rmtree(staged,ignore_errors=True); staged.mkdir()
        try:
            for rel in PATCH_FILES:
                dest=staged/rel; dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(z.read(rel))
            for rel in PATCH_FILES:
                target=project/rel; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(staged/rel,target)
        except Exception:
            for rel in PATCH_FILES:
                old=backup/rel
                if old.exists(): shutil.copy2(old,project/rel)
            raise
        finally: shutil.rmtree(staged,ignore_errors=True)
    print("PATCH 05 installed.")
    print(f"Backup: {backup}")
    print("Next: .\\venv\\Scripts\\python.exe -m compileall -q jarvis tests")
    print("Then run: .\\venv\\Scripts\\python.exe -m pytest -q tests")
if __name__=="__main__": main()
