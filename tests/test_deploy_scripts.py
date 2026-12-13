import importlib.util
import json
import os
import pathlib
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


def test_choose_ports_selects_five_free_distinct_ports_in_range(tmp_path: pathlib.Path) -> None:
    script = REPO_ROOT / "deploy" / "bin" / "choose_ports.sh"
    out_file = tmp_path / "ports.env"
    res = subprocess.run(
        ["bash", str(script), "--write", str(out_file)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    txt = out_file.read_text()
    ports: list[int] = []
    for var in (
        "M5_OMLX_PORT",
        "M5_BRAIN_GW_PORT",
        "M5_OPENWEBUI_PORT",
        "M5_HARNESS_MCP_PORT",
        "M5_PERSONAL_BRAIN_PORT",
    ):
        matched = [line for line in txt.splitlines() if line.startswith(f"export {var}=")]
        assert len(matched) == 1, f"Missing {var} in {txt}"
        port = int(matched[0].split("=", 1)[1])
        assert 7000 <= port <= 17000
        ports.append(port)
    assert len(set(ports)) == 5


def test_setup_server_fails_without_required_port_env_vars(tmp_path: pathlib.Path) -> None:
    script = REPO_ROOT / "deploy" / "bin" / "setup_server.sh"
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("M5_")}
    clean_env["HOME"] = str(tmp_path)
    res = subprocess.run(["bash", str(script)], env=clean_env, capture_output=True, text=True)
    assert res.returncode != 0
    assert "Missing required port environment variable" in res.stderr


def test_m5_local_setup_generates_valid_configs(tmp_path: pathlib.Path) -> None:
    script = REPO_ROOT / "deploy" / "bin" / "m5-local-setup.sh"
    env = {k: v for k, v in os.environ.items() if not k.startswith("M5_")}
    env["HOME"] = str(tmp_path)

    res = subprocess.run(
        [
            "bash",
            str(script),
            "--brain-token",
            "pb-student-demo",
            "--omlx-token",
            "omlx-demo",
            "--omlx-port",
            "11200",
            "--gateway-port",
            "11201",
            "--harness-port",
            "11290",
            "--brain-port",
            "11295",
            "--host",
            "demo-mac.local",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr + res.stdout

    oc = json.loads((tmp_path / ".config" / "m5-local" / "opencode.json").read_text())
    assert oc["providers"]["m5-local"]["settings"]["baseURL"] == "http://demo-mac.local:11201/v1"
    assert oc["mcp"]["servers"]["m5-local-harness"]["url"] == "http://demo-mac.local:11290/mcp"
    assert oc["mcp"]["servers"]["personal-brain"]["url"] == "http://demo-mac.local:11295/mcp"

    mcp = json.loads((tmp_path / ".config" / "m5-local" / "mcp.json").read_text())
    assert mcp["mcpServers"]["m5-local-harness"]["url"] == "http://demo-mac.local:11290/mcp"
    assert mcp["mcpServers"]["personal-brain"]["url"] == "http://demo-mac.local:11295/mcp"

    env_txt = (tmp_path / ".config" / "m5-local" / "env").read_text()
    assert 'export M5_BRAIN_TOKEN="pb-student-demo"' in env_txt
    assert 'export M5_OMLX_URL="http://demo-mac.local:11200"' in env_txt


def test_m5_local_setup_requires_port_and_omits_mcp_for_brain_only(tmp_path: pathlib.Path) -> None:
    script = REPO_ROOT / "deploy" / "bin" / "m5-local-setup.sh"
    env = {k: v for k, v in os.environ.items() if not k.startswith("M5_")}
    env["HOME"] = str(tmp_path)

    res_missing = subprocess.run(
        ["bash", str(script), "--brain-token", "pb-student-only"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_missing.returncode != 0
    assert "Missing Brain Gateway port" in res_missing.stderr

    res = subprocess.run(
        ["bash", str(script), "--brain-token", "pb-student-only", "--gateway-port", "11201"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    oc = json.loads((tmp_path / ".config" / "m5-local" / "opencode.json").read_text())
    assert "mcp" not in oc
    assert oc["providers"]["m5-local"]["settings"]["baseURL"] == "http://127.0.0.1:11201/v1"
    assert not (tmp_path / ".config" / "m5-local" / "mcp.json").exists()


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


def test_m5_local_setup_downgrade_removes_stale_mcp(tmp_path: pathlib.Path) -> None:
    script = REPO_ROOT / "deploy" / "bin" / "m5-local-setup.sh"
    env = {k: v for k, v in os.environ.items() if not k.startswith("M5_")}
    env["HOME"] = str(tmp_path)

    res_full = subprocess.run(
        [
            "bash",
            str(script),
            "--brain-token",
            "pb-student-demo",
            "--omlx-token",
            "omlx-demo",
            "--omlx-port",
            "11200",
            "--gateway-port",
            "11201",
            "--harness-port",
            "11290",
            "--brain-port",
            "11295",
            "--host",
            "demo-mac.local",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_full.returncode == 0, res_full.stderr + res_full.stdout
    mcp_path = tmp_path / ".config" / "m5-local" / "mcp.json"
    assert mcp_path.exists()

    # Downgrade to Brain-only (omitting --omlx-token) must clean up stale mcp.json & opencode mcp
    res_down = subprocess.run(
        [
            "bash",
            str(script),
            "--brain-token",
            "pb-student-demo",
            "--gateway-port",
            "11201",
            "--host",
            "demo-mac.local",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_down.returncode == 0, res_down.stderr + res_down.stdout
    assert not mcp_path.exists()
    oc = json.loads((tmp_path / ".config" / "m5-local" / "opencode.json").read_text())
    assert "mcp" not in oc
    assert oc["providers"]["m5-local"]["models"]["qwen4-35b-a3b-oq4e"]["limit"]["context"] == 65536


def test_download_models_script_executable_and_valid() -> None:
    dl = REPO_ROOT / "deploy" / "bin" / "download_models.sh"
    assert os.access(dl, os.X_OK), "download_models.sh must be executable"
    res = subprocess.run(["bash", "-n", str(dl)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    content = dl.read_text()
    assert "mlx-community/Qwen4-35B-A3B-oQ4e-mtp" in content
    assert "RadixArk/Qwen4-35B-A3B-Dflash2" in content
    assert "Jundot/" not in content
