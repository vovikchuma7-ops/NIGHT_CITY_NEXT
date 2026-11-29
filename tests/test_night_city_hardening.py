import asyncio
import zipfile
from pathlib import Path

from jarvis.plugins.agent_backend_tools import BACKENDS, _snapshot_workspace
from jarvis.utils.shell import run_argv


def test_aider_backend_uses_local_coder_and_disables_auto_commits():
    argv = BACKENDS["aider"]["argv"]("inspect and fix tests", 5)
    assert argv[0] == "aider"
    assert "ollama_chat/qwen2.5-coder:7b" in argv
    assert "--no-auto-commits" in argv
    assert "--yes-always" not in argv


def test_agent_snapshot_excludes_secrets_and_generated_dirs(tmp_path):
    project = tmp_path / "project"
    (project / "jarvis").mkdir(parents=True)
    (project / "jarvis" / "main.py").write_text("print('ok')", encoding="utf-8")
    (project / "node_modules" / "pkg").mkdir(parents=True)
    (project / "node_modules" / "pkg" / "index.js").write_text("bad", encoding="utf-8")
    (project / ".env").write_text("SECRET=x", encoding="utf-8")
    (project / ".env.development").write_text("SECRET=y", encoding="utf-8")
    (project / "private.pem").write_text("PRIVATE KEY", encoding="utf-8")
    (project / "data" / "backups").mkdir(parents=True)
    (project / "data" / "backups" / "old.zip").write_text("backup", encoding="utf-8")

    archive = _snapshot_workspace(project, tmp_path / "backup-root")
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
    assert "jarvis/main.py" in names
    assert not any("node_modules" in n for n in names)
    assert not any(".env" in n for n in names)
    assert not any(n.endswith(".pem") for n in names)
    assert not any("backups/" in n for n in names)


def test_run_argv_does_not_interpret_shell_metacharacters(tmp_path):
    marker = tmp_path / "should_not_exist.txt"
    payload = f"hello; touch {marker}"

    async def run():
        import sys
        return await run_argv(
            [sys.executable, "-c", "import sys; print(sys.argv[1])", payload],
            cwd=tmp_path,
            timeout=10,
        )

    result = asyncio.run(run())
    assert result.returncode == 0
    assert result.stdout.strip() == payload
    assert not marker.exists()
