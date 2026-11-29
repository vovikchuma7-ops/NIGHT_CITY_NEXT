from pathlib import Path
import pytest
from jarvis.utils.security import is_sensitive_path, workspace_path, valid_package_spec

def test_secret_paths_detected():
    assert is_sensitive_path(Path("C:/NIGHT_CITY/.env"))
    assert is_sensitive_path(Path("C:/keys/private.pem"))
    assert not is_sensitive_path(Path("C:/NIGHT_CITY/README.md"))

def test_workspace_blocks_escape(tmp_path):
    root=tmp_path/"project"; root.mkdir()
    assert workspace_path("jarvis/main.py", root) == (root/"jarvis/main.py").resolve()
    with pytest.raises(PermissionError): workspace_path("../outside.txt", root)

def test_package_validation_rejects_shell_metacharacters():
    assert valid_package_spec("requests==2.32.0")
    assert valid_package_spec("@types/node")
    assert not valid_package_spec("requests; whoami")
    assert not valid_package_spec("--index-url=http://evil")
