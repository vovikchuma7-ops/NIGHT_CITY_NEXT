"""Stage a Windows Python runtime without copying local profiles or the development venv."""
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    if sys.platform != "win32" or sys.version_info[:2] != (3, 11):
        raise SystemExit("Build on Windows with Python 3.11")
    root = Path(__file__).resolve().parents[1]
    source = Path(sys.base_prefix)
    dest = root / "electron/build/runtime"
    dest.mkdir(parents=True, exist_ok=True)
    for filename in ("python.exe", "python311.dll", "python3.dll", "vcruntime140.dll",
                     "vcruntime140_1.dll", "LICENSE.txt"):
        shutil.copy2(source / filename, dest)
    for folder in ("Lib", "DLLs", "tcl"):
        shutil.copytree(source / folder, dest / folder, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("site-packages", "__pycache__", "*.pyc", "test", "idlelib"))
    (dest / "python311._pth").write_text(".\nLib\nDLLs\nLib/site-packages\nimport site\n", encoding="ascii")
    defaults = subprocess.check_output(["git", "show", "HEAD:config.yaml"], cwd=root)
    (dest / "defaults.yaml").write_bytes(defaults)
    if "--stdlib-only" not in sys.argv:
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "--only-binary=:all:",
                        "--target", str(dest / "Lib/site-packages"), "-r", str(root / "requirements.txt"),
                        "piper-tts==1.8.0", "onnxruntime==1.32.0"],
                       check=True)


if __name__ == "__main__":
    main()
