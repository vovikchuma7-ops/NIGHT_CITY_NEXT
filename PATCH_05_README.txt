NIGHT CITY — PATCH 05 (Security & Resource Guard)

Files: PATCH_05_INSTALL.py, PATCH_05_SOURCE.zip, tests/test_patch05_security.py

Install from the project directory in PowerShell:
  .\venv\Scripts\python.exe .\PATCH_05_INSTALL.py --project . --source .\PATCH_05_SOURCE.zip

Then verify:
  .\venv\Scripts\python.exe -m compileall -q jarvis tests
  .\venv\Scripts\python.exe -m pytest -q tests

Safety behavior: secret-like files are denied by file tools; recursive directory deletion is refused; external coding backends require DANGEROUS permission; package specs are validated; workspace-bound paths are enforced for code scanning/execution; swarm defaults to one concurrent task. Existing project files are backed up under backups/patch_05_<timestamp> before replacement.

Note: Shell tools still run arbitrary commands after permission approval; this patch does not provide an OS-level sandbox. Keep permission mode at confirm/safe and inspect approvals.
