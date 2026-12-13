import importlib.util
import json
import os
import pathlib
import stat
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_shell_scripts_syntax_valid() -> None:
    scripts = [
        REPO_ROOT / "deploy" / "bin" / "choose_ports.sh",
        REPO_ROOT / "deploy" / "bin" / "setup_server.sh",
        REPO_ROOT / "deploy" / "bin" / "claude-local",
        REPO_ROOT / "deploy" / "bin" / "opencode-local",
        REPO_ROOT / "deploy" / "bin" / "m5-local-setup.sh",
        REPO_ROOT / "deploy" / "bin" / "download_models.sh",
    ]
    res = subprocess.run(["bash", "-n", *(str(s) for s in scripts)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_choose_ports_writes_config_json_with_secure_binds_and_range(tmp_path: pathlib.Path) -> None:
    script = REPO_ROOT / "deploy" / "bin" / "choose_ports.sh"
    cfg_file = tmp_path / "config.json"
    res = subprocess.run(
        ["bash", str(script), "--profile", "family-basic", "--host", "demo-mac.local", "--write", str(cfg_file)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert stat.S_IMODE(cfg_file.stat().st_mode) == 0o600
    cfg = json.loads(cfg_file.read_text())
    assert cfg["profile"] == "family-basic"
    assert cfg["server"]["hostname"] == "demo-mac.local"
    sv = cfg["services"]
    assert sv["omlx"]["bind"] == "127.0.0.1"
    assert sv["brain"]["bind"] == "127.0.0.1"
    assert sv["harness"]["bind"] == "127.0.0.1"
    assert sv["harness"]["enabled"] is False
    assert sv["gateway"]["bind"] == "0.0.0.0"
    assert sv["openwebui"]["bind"] == "0.0.0.0"
    ports = [sv[k]["port"] for k in ("omlx", "brain", "gateway", "openwebui", "harness")]
    assert all(7000 <= p <= 17000 for p in ports)
    assert len(set(ports)) == 5


def test_plist_templates_enforce_p0_security_defaults() -> None:
    plists_dir = REPO_ROOT / "deploy" / "plists"
    harness_txt = (plists_dir / "com.local.harness-mcp.plist.template").read_text()
    assert "__M5_HARNESS_BIND__" in harness_txt
    assert "0.0.0.0" not in harness_txt

    omlx_txt = (plists_dir / "com.local.omlx.plist.template").read_text()
    assert "__M5_OMLX_BIND__" in omlx_txt
    assert "0.0.0.0" not in omlx_txt

    brain_txt = (plists_dir / "com.local.personal-brain.plist.template").read_text()
    assert "__M5_BRAIN_BIND__" in brain_txt
    assert "0.0.0.0" not in brain_txt

    owui_txt = (plists_dir / "com.local.open-webui.plist.template").read_text()
    assert "<key>BYPASS_MODEL_ACCESS_CONTROL</key><string>False</string>" in owui_txt
    assert "<key>OMLX_BASE_URL</key>" in owui_txt
    assert "<key>PERSONAL_BRAIN_URL</key>" in owui_txt
    assert "<key>PERSONAL_BRAIN_API_KEY</key><string>__OWUI_BRAIN_KEY__</string>" in owui_txt


def test_setup_server_fails_without_port_config(tmp_path: pathlib.Path) -> None:
    script = REPO_ROOT / "deploy" / "bin" / "setup_server.sh"
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("M5_")}
    clean_env["HOME"] = str(tmp_path)
    res = subprocess.run(["bash", str(script)], env=clean_env, capture_output=True, text=True)
    assert res.returncode != 0


def test_m5_local_setup_separates_brain_omlx_and_harness_tokens(tmp_path: pathlib.Path) -> None:
    script = REPO_ROOT / "deploy" / "bin" / "m5-local-setup.sh"
    env = {k: v for k, v in os.environ.items() if not k.startswith("M5_")}
    env["HOME"] = str(tmp_path)

    # 1. Family user with client-bundle + --brain-token MUST NOT get harness MCP or oMLX key
    bundle = tmp_path / "client-bundle.json"
    bundle.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "profile": "family-basic",
                "hostname": "demo-mac.local",
                "services": {
                    "gateway_port": 11201,
                    "openwebui_port": 11280,
                    "brain_mcp_port": 11295,
                },
            }
        )
    )
    res_fam = subprocess.run(
        ["bash", str(script), "--bundle", str(bundle), "--brain-token", "pb-alice-demo"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_fam.returncode == 0, res_fam.stderr + res_fam.stdout
    mcp_fam = json.loads((tmp_path / ".config" / "m5-local" / "mcp.json").read_text())
    assert "personal-brain" in mcp_fam["mcpServers"]
    assert mcp_fam["mcpServers"]["personal-brain"]["headers"]["Authorization"] == "Bearer pb-alice-demo"
    assert "m5-local-harness" not in mcp_fam["mcpServers"]
    env_fam = (tmp_path / ".config" / "m5-local" / "env").read_text()
    assert "M5_OMLX_TOKEN" not in env_fam
    assert "M5_HARNESS_TOKEN" not in env_fam

    # 2. Providing --omlx-token WITHOUT --harness-token still MUST NOT configure harness MCP
    res_omlx = subprocess.run(
        [
            "bash",
            str(script),
            "--bundle",
            str(bundle),
            "--brain-token",
            "pb-alice-demo",
            "--omlx-token",
            "omlx-secret",
            "--omlx-port",
            "11200",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_omlx.returncode == 0, res_omlx.stderr + res_omlx.stdout
    mcp_omlx = json.loads((tmp_path / ".config" / "m5-local" / "mcp.json").read_text())
    assert "m5-local-harness" not in mcp_omlx["mcpServers"]
    assert 'export M5_OMLX_URL="http://demo-mac.local:11200"' in (tmp_path / ".config" / "m5-local" / "env").read_text()

    # 3. Opting into --harness-token uses its own admin credential while personal-brain keeps pb-alice-demo
    res_dev = subprocess.run(
        [
            "bash",
            str(script),
            "--bundle",
            str(bundle),
            "--brain-token",
            "pb-alice-demo",
            "--harness-token",
            "admin-harness-secret",
            "--harness-port",
            "11290",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_dev.returncode == 0, res_dev.stderr + res_dev.stdout
    mcp_dev = json.loads((tmp_path / ".config" / "m5-local" / "mcp.json").read_text())
    assert mcp_dev["mcpServers"]["personal-brain"]["headers"]["Authorization"] == "Bearer pb-alice-demo"
    assert mcp_dev["mcpServers"]["m5-local-harness"]["headers"]["Authorization"] == "Bearer admin-harness-secret"
    assert mcp_dev["mcpServers"]["m5-local-harness"]["url"] == "http://demo-mac.local:11290/mcp"

    # 4. Downgrading to Gateway-only (no --brain-port, no --harness-token) removes stale mcp.json
    res_down = subprocess.run(
        ["bash", str(script), "--brain-token", "pb-alice-demo", "--gateway-port", "11201", "--host", "demo-mac.local"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_down.returncode == 0, res_down.stderr + res_down.stdout
    assert not (tmp_path / ".config" / "m5-local" / "mcp.json").exists()
    oc = json.loads((tmp_path / ".config" / "m5-local" / "opencode.json").read_text())
    assert "mcp" not in oc
    assert oc["providers"]["m5-local"]["settings"]["baseURL"] == "http://demo-mac.local:11201/v1"
    assert oc["providers"]["m5-local"]["models"]["qwen4-35b-a3b-oq4e"]["limit"]["context"] == 65536


def test_custom_tasks_example_constructs_valid_task_spec(tmp_path: pathlib.Path, monkeypatch) -> None:
    repo_dir = tmp_path / "code" / "your-repo"
    repo_dir.mkdir(parents=True)
    monkeypatch.setattr(pathlib.Path, "home", lambda: tmp_path)

    spec = importlib.util.spec_from_file_location("custom_tasks_example", REPO_ROOT / "tasks" / "custom_tasks.example.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tasks = mod.get_tasks()
    assert len(tasks) == 1
    assert tasks[0].task_id == "custom_example_fix"
    assert tasks[0].title


def test_download_models_script_executable_and_valid() -> None:
    dl = REPO_ROOT / "deploy" / "bin" / "download_models.sh"
    assert os.access(dl, os.X_OK), "download_models.sh must be executable"
    res = subprocess.run(["bash", "-n", str(dl)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    content = dl.read_text()
    assert "mlx-community/Qwen4-35B-A3B-oQ4e-mtp" in content
    assert "RadixArk/Qwen4-35B-A3B-Dflash2" in content
    assert "Jundot/" not in content
