NIGHT CITY — Tool Contract Fix

Contents:
- PATCH_FILES/jarvis/plugins/base.py
- PATCH_FILES/jarvis/plugins/registry.py
- PATCH_FILES/jarvis/core/orchestrator.py
- PATCH_FILES/tests/test_tool_contracts.py
- INSTALL_TOOL_FIX.py

Installation:
1. Extract this ZIP into C:\NIGHT_CITY_NEXT (the project root).
2. Open PowerShell in C:\NIGHT_CITY_NEXT.
3. Run: .\venv\Scripts\python.exe .\INSTALL_TOOL_FIX.py

The installer creates a timestamped backup under data\patch_backups, copies the
four patch files, and runs compileall. If compilation fails, it restores the
previous files.

Then run:
  .\venv\Scripts\python.exe -m pytest -q tests
  .\venv\Scripts\python.exe -m jarvis.main --check

This patch does not add model_info or list_agents tools; those are a separate
registration/API task. It does make malformed tool arguments produce actionable
tool feedback and prevents duplicate names from silently replacing handlers.
