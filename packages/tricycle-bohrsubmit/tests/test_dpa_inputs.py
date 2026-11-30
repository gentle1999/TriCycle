import csv
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from tricycle_bohrsubmit import BohrSubmitPlugin, DpaBernyRequest, InMemoryBohrGateway
from tricycle_bohrsubmit.config import dump_toml, load_toml
from tricycle_bohrsubmit.dpa import build_dpa_tasks, render_gjf
from tricycle_bohrsubmit.lifecycle import job_for_row
from tricycle_bohrsubmit.models import RescueRequest
from tricycle_bohrsubmit.rescue import prepare_rescue
from tricycle_bohrsubmit.staging import (
    _chemistry_worker,
    _parallel_dpa_worker,
    _serial_gaussian_tail,
    stage_dpa_berny,
)
from tricycle_core import ExecutionContext
from tricycle_core.errors import InvalidRequestError


def chemistry_request(tmp_path: Path, engine: str, machine: str, **extra: Any) -> DpaBernyRequest:
    xyz = tmp_path / "water.xyz"
    xyz.write_text("3\nwater\nO 0 0 0\nH 0.758 0 0.504\nH -0.758 0 0.504\n")
    model = tmp_path / "model.pth"
    model.write_text("fixture")
    return DpaBernyRequest(
        xyz_patterns=(str(xyz),), workers=1, engine=engine, project_id="123",
        machine_type=machine, task_type="opt", out_dir=tmp_path / "run",
        **({"model_path": model} if engine == "dpa" else {"functional": "HF", "basis": "STO-3G"}),
        **extra,
    )


@pytest.mark.parametrize("engine,machine,valid", [
    ("dpa", "1 * NVIDIA T4_16g", True),
    ("dpa", "c4_m15_1 * NVIDIA T4", True),
    ("dpa", "cpu", False),
    ("dpa", "c16_m64_cpu", False),
    ("dpa", "unspecified", False),
    ("gaussian", "cpu", True),
    ("gaussian", "c16_m64_cpu", True),
    ("gaussian", "1 * NVIDIA T4_16g", False),
    ("gaussian", "cpu-gpu", False),
    ("gaussian", "unspecified", False),
])
def test_chemistry_requires_matching_resource(
    tmp_path: Path, engine: str, machine: str, valid: bool,
) -> None:
    if valid:
        chemistry_request(tmp_path, engine, machine)
    else:
        with pytest.raises(InvalidRequestError, match="requires an explicit"):
            chemistry_request(tmp_path, engine, machine)


@pytest.mark.parametrize("engine,slots", [("dpa", 0), ("gaussian", 2)])
def test_parallel_slot_request_rejects_unsupported_values(
    tmp_path: Path, engine: str, slots: int,
) -> None:
    machine = "1 * NVIDIA T4_16g" if engine == "dpa" else "c16_m64_cpu"
    with pytest.raises(InvalidRequestError, match="gaussian_concurrency"):
        chemistry_request(tmp_path, engine, machine, gaussian_concurrency=slots)


@pytest.mark.parametrize("args", [
    ("--machine_type", "cpu"), ("--machine_type=cpu",), ("-t", "cpu"),
    ("-tcpu",), ("--config_file", "job.json"), ("-ijob.json",),
    ("-ytcpu",), ("-yijob.json",),
])
def test_chemistry_rejects_resource_override(tmp_path: Path, args: tuple[str, ...]) -> None:
    with pytest.raises(InvalidRequestError, match="cannot override"):
        chemistry_request(tmp_path, "dpa", "1 * NVIDIA T4_16g", extra_submit_args=args)


@pytest.mark.parametrize("engine,machine", [
    ("dpa", "1 * NVIDIA T4_16g"), ("gaussian", "c16_m64_cpu"),
])
@pytest.mark.parametrize("tamper", ["machine", "extra_args"])
def test_prepared_resource_revalidated_before_side_effect(
    tmp_path: Path, engine: str, machine: str, tamper: str,
) -> None:
    request = chemistry_request(tmp_path, engine, machine)
    staged = stage_dpa_berny(request, run_id="test", workdir=tmp_path, dry_run=True)
    config = load_toml(staged.run_dir / "batch.toml")
    wrong = "cpu" if engine == "dpa" else "1 * NVIDIA T4_16g"
    if tamper == "machine":
        config["bohr"]["machine_type"] = wrong
    else:
        config["bohr"]["extra_submit_args"] = ["-t", wrong]
    dump_toml(staged.run_dir / "batch.toml", config)
    gateway = InMemoryBohrGateway()
    for dry_run in (True, False):
        with pytest.raises(InvalidRequestError):
            BohrSubmitPlugin().submit_prepared(
                staged.run_dir, gateway, ExecutionContext("test", tmp_path, dry_run)
            )
    assert not gateway.groups and not gateway.jobs
    with pytest.raises(InvalidRequestError):
        job_for_row(staged.run_dir, {"worker": "worker-000", "input_dir": str(staged.run_dir)})
    with pytest.raises(InvalidRequestError):
        prepare_rescue(
            RescueRequest(staged.run_dir, 1, allow_missing_downloads=True, out_dir=tmp_path / "rescue"),
            run_id="rescue", workdir=tmp_path,
        )
    assert not (tmp_path / "rescue").exists()


@pytest.mark.parametrize("engine,machine", [
    ("dpa", "1 * NVIDIA T4_16g"), ("gaussian", "c16_m64_cpu"),
])
def test_chemistry_inputs_remain_in_run_without_task_assets(
    tmp_path: Path, engine: str, machine: str,
) -> None:
    request = chemistry_request(tmp_path, engine, machine)
    run = stage_dpa_berny(request, run_id="local-inputs", workdir=tmp_path, dry_run=True).run_dir
    worker = run / "worker-000"
    config = load_toml(run / "batch.toml")
    assert "input_assets" not in config
    assert not (worker / "input-assets.json").exists()
    assert not (tmp_path / "artifacts/task-assets").exists()
    assert (worker / "work.sh").is_file()
    assert list(worker.glob("*.gjf"))
    assert (worker / request.model_name).is_file() == (engine == "dpa")
    job = job_for_row(run, {"worker": "worker-000", "input_dir": str(worker)})
    assert job.parameters["input_directory"] == str(worker)
    assert "input_assets_manifest" not in job.parameters


def test_chemistry_command_streams_log_and_preserves_failure(tmp_path: Path) -> None:
    request = chemistry_request(tmp_path, "dpa", "1 * NVIDIA T4_16g")
    run = stage_dpa_berny(request, run_id="live-log", workdir=tmp_path, dry_run=True).run_dir
    worker = run / "worker-000"
    (worker / "work.sh").write_text(
        "#!/usr/bin/env bash\nprintf 'task started\\n'\nexit 7\n", encoding="utf-8"
    )
    job = job_for_row(run, {"worker": "worker-000", "input_dir": str(worker)})
    result = subprocess.run(
        str(job.parameters["command_string"]), cwd=worker, shell=True,
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 7
    assert "task started" in result.stdout
    assert "task started" in (worker / "worker.log").read_text()


def test_mapped_reaction_xyz_derives_constraints_and_exact_task_comment(tmp_path: Path) -> None:
    reaction = (
        "[CH2:1]=[CH2:2].[CH2:3]=[CH:4][CH:5]=[CH2:6]>>"
        "[CH2:1]1[CH2:2][CH2:6][CH:5]=[CH:4][CH2:3]1"
    )
    request = chemistry_request(tmp_path, "dpa", "1 * NVIDIA T4_16g")
    xyz = tmp_path / "route_ts.xyz"
    xyz.write_text(
        "6\nrxn_smiles=" + reaction + "\n"
        + "".join(f"C {index} 0 0\n" for index in range(6))
    )
    request = replace(request, xyz_patterns=(str(xyz),))
    task = build_dpa_tasks(request)[0]
    assert task.comment == reaction
    assert task.constraints == ((1, 3), (2, 6))
    run = stage_dpa_berny(request, run_id="mapped", workdir=tmp_path,
                          dry_run=True).run_dir
    gjf = next((run / "worker-000").glob("*.gjf")).read_text()
    assert f"\n{reaction}\n" in gjf
    assert "B 1 3 F" in gjf and "B 2 6 F" in gjf
    assert "--Link1--" in gjf
    assert f"\t{reaction}\n" in (run / "tasks.tsv").read_text()


@pytest.mark.parametrize("cuda_available,deepmd_device", [(False, "cpu"), (True, "cpu")])
def test_dpa_worker_stops_before_server_or_gaussian_without_cuda(
    tmp_path: Path, cuda_available: bool, deepmd_device: str,
) -> None:
    # Execute the delivered Bash entrypoint with an unavailable or CPU-only DeepMD runtime.
    # Neither a successful Gaussian exit nor no_freeze may bypass the device requirement.
    (tmp_path / "torch.py").write_text(
        "from types import SimpleNamespace\n"
        f"cuda = SimpleNamespace(is_available=lambda: {cuda_available!r})\n"
    )
    env_module = tmp_path / "deepmd/pt/utils"
    env_module.mkdir(parents=True)
    for package in (env_module, env_module.parent, env_module.parent.parent):
        (package / "__init__.py").touch()
    (env_module / "env.py").write_text(
        f"from types import SimpleNamespace\nDEVICE = SimpleNamespace(type={deepmd_device!r})\n"
    )
    (tmp_path / "dpa-berny.env").write_text("DPA_NO_FREEZE=1\n")
    (tmp_path / "work.sh").write_text(_chemistry_worker("dpa"))
    result = subprocess.run(
        ["bash", "work.sh"], cwd=tmp_path, capture_output=True, text=True, timeout=10,
        env={**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]},
    )
    assert result.returncode != 0
    assert "DPA requires CUDA; CPU fallback is disabled" in result.stderr
    assert not (tmp_path / "server.log").exists()
    assert not (tmp_path / "results/g16-summary.tsv").exists()


def test_dpa_worker_routes_loopback_requests_without_inherited_proxy(tmp_path: Path) -> None:
    (tmp_path / "dpa-berny.env").write_text("")
    startup = _chemistry_worker("dpa").split("server_pid=''", 1)[0]
    result = subprocess.run(
        ["bash", "-c", startup + "printf '%s\\n' \"${HTTP_PROXY-unset}\" \"$NO_PROXY\""],
        cwd=tmp_path,
        env={**os.environ, "HTTP_PROXY": "http://proxy.invalid:8080", "NO_PROXY": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == ["unset", "*"]


@pytest.mark.parametrize("startup_delay,health_timeout,ready", [
    (0.3, 3, True),
    (30, 0.2, False),
])
def test_dpa_worker_service_startup_is_bounded(
    tmp_path: Path, startup_delay: float, health_timeout: float, ready: bool,
) -> None:
    source = _chemistry_worker("dpa")
    start = source.index("for attempt in 1 2 3; do")
    end = source.index("\nmkdir -p results\nsummary_file=", start)
    startup = source[start:end]
    server = tmp_path / "server.py"
    server.write_text(
        "import os, socket, time\n"
        "time.sleep(float(os.environ['DPA_FIXTURE_SERVER_DELAY']))\n"
        "port=50001\n"
        "with socket.socket() as listener:\n"
        "    listener.bind(('127.0.0.1', port))\n"
        "    listener.listen()\n"
        "    time.sleep(30)\n"
    )
    (tmp_path / "model.pth").write_text("fixture")
    script = (
        "set -euo pipefail\n"
        f"server_script={server}\n"
        f"server_model={tmp_path / 'model.pth'}\n"
        f"wrapper_dir={tmp_path / 'wrapper'}\n"
        f"server_log={tmp_path / 'server.log'}\n"
        "mkdir -p \"$wrapper_dir\"\n"
        "server_pid=''\n"
        "cleanup() {\n"
        "  if [[ -n \"$server_pid\" ]] && kill -0 \"$server_pid\" 2>/dev/null; then\n"
        "    kill \"$server_pid\" 2>/dev/null || true\n"
        "    wait \"$server_pid\" 2>/dev/null || true\n"
        "  fi\n"
        "}\n"
        "trap cleanup EXIT\n"
        f"{startup}\n"
        "printf 'startup-complete\\n'\n"
    )
    result = subprocess.run(
        ["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True,
        timeout=10,
        env={**os.environ, "DPA_SERVER_WAIT": "0.05",
             "DPA_SERVER_HEALTH_TIMEOUT": str(health_timeout),
             "DPA_FIXTURE_SERVER_DELAY": str(startup_delay)},
    )
    if ready:
        assert result.returncode == 0, result.stderr
        assert "model service ready" in result.stdout
        assert "startup-complete" in result.stdout
    else:
        assert result.returncode != 0
        assert "model service failed to start after 3 ports" in result.stderr
        assert "startup-complete" not in result.stdout


def test_parallel_dpa_request_stages_independent_slots(tmp_path: Path) -> None:
    request = chemistry_request(
        tmp_path, "dpa", "1 * NVIDIA T4_16g", gaussian_concurrency=4,
    )
    run = stage_dpa_berny(request, run_id="parallel", workdir=tmp_path, dry_run=True).run_dir
    worker = run / "worker-000"
    assert (worker / "work.sh").read_text() == _parallel_dpa_worker()
    assert (worker / "work-slot.sh").read_text() == _chemistry_worker("dpa")
    assert "DPA_GAUSSIAN_CONCURRENCY=4" in (worker / "dpa-berny.env").read_text()
    assert load_toml(run / "batch.toml")["workflow"]["gaussian_concurrency"] == 4


def test_balanced_worker_assignment_fills_all_workers(tmp_path: Path) -> None:
    request = chemistry_request(tmp_path, "dpa", "1 * NVIDIA T4_16g")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for index in range(11):
        (inputs / f"geometry-{index:02d}.xyz").write_text(
            "3\nwater\nO 0 0 0\nH 0.758 0 0.504\nH -0.758 0 0.504\n"
        )
    request = replace(
        request,
        xyz_patterns=(str(inputs),),
        workers=3,
        worker_assignment="balanced",
    )
    run = stage_dpa_berny(request, run_id="balanced", workdir=tmp_path, dry_run=True).run_dir
    with (run / "submit-plan.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [int(row["tasks"]) for row in rows] == [4, 4, 3]
    assert load_toml(run / "batch.toml")["workflow"]["worker_assignment"] == "balanced"


def test_parallel_dpa_master_runs_slots_concurrently(tmp_path: Path) -> None:
    (tmp_path / "dpa-berny.env").write_text("DPA_GAUSSIAN_CONCURRENCY=3\n")
    for index in range(3):
        (tmp_path / f"task-{index}.gjf").write_text("input")
    (tmp_path / "work.sh").write_text(_parallel_dpa_worker())
    (tmp_path / "work-slot.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "mkdir -p results\n"
        "printf 'slot-%s task started\\n' \"$DPA_WORKER_SLOT\"\n"
        "touch results/started-$DPA_WORKER_SLOT\n"
        "for attempt in {1..50}; do\n"
        "  [[ $(find results -name 'started-*' | wc -l) -eq 3 ]] && break\n"
        "  sleep 0.02\n"
        "done\n"
        "[[ $(find results -name 'started-*' | wc -l) -eq 3 ]]\n"
        "printf 'gjf\\tstatus\\texit_code\\nslot-%s\\tOK\\t0\\n' "
        '"$DPA_WORKER_SLOT" >"results/g16-summary-$DPA_WORKER_SLOT.tsv"\n'
        "if [[ $DPA_WORKER_SLOT == 0 ]]; then printf '{}' >results/dpa-device-0.json; fi\n"
    )
    result = subprocess.run(
        ["bash", "work.sh"], cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert all(f"slot-{slot} task started" not in result.stdout for slot in range(3))
    assert all(
        f"slot-{slot} task started" in (tmp_path / f"slot-{slot}.log").read_text()
        for slot in range(3)
    )
    summary = (tmp_path / "results/g16-summary.tsv").read_text()
    assert all(f"slot-{slot}\tOK\t0" in summary for slot in range(3))
    assert "completed=3 total=3 percent=100 ok=3 failed=0 active=0 remaining=0" in result.stdout


def test_parallel_dpa_worker_log_aggregates_live_file_progress(tmp_path: Path) -> None:
    (tmp_path / "dpa-berny.env").write_text("DPA_GAUSSIAN_CONCURRENCY=2\n")
    for index in range(2):
        (tmp_path / f"task-{index}.gjf").write_text("input")
    (tmp_path / "work.sh").write_text(_parallel_dpa_worker())
    (tmp_path / "work-slot.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "mkdir -p results\n"
        "printf 'slot-only-detail-%s\\n' \"$DPA_WORKER_SLOT\"\n"
        "printf 'gjf\\tstatus\\texit_code\\n' >results/g16-summary-$DPA_WORKER_SLOT.tsv\n"
        "if [[ $DPA_WORKER_SLOT == 0 ]]; then\n"
        "  sleep 0.1\n"
        "  printf './task-0.gjf\\tOK\\t0\\n' >>results/g16-summary-0.tsv\n"
        "  printf '{}' >results/dpa-device-0.json\n"
        "else\n"
        "  printf 'task-1.gjf\\n' >results/g16-current-1.txt\n"
        "  sleep 1\n"
        "  printf './task-1.gjf\\tOK\\t0\\n' >>results/g16-summary-1.tsv\n"
        "  : >results/g16-current-1.txt\n"
        "fi\n"
    )
    process = subprocess.Popen(
        ["bash", "-o", "pipefail", "-c", "bash work.sh 2>&1 | tee worker.log"],
        cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**os.environ, "DPA_PROGRESS_INTERVAL": "0.05"},
    )
    log = tmp_path / "worker.log"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if log.is_file() and "completed=1 total=2" in log.read_text():
            break
        time.sleep(0.02)
    assert "completed=1 total=2" in log.read_text()
    assert "active=1 remaining=1" in log.read_text()
    assert "slot-only-detail" not in log.read_text()
    assert "slot-only-detail-0" in (tmp_path / "slot-0.log").read_text()
    assert process.poll() is None
    stdout, stderr = process.communicate(timeout=5)
    assert process.returncode == 0, stderr
    assert "completed=2 total=2 percent=100 ok=2 failed=0 active=0 remaining=0" in stdout


def test_gaussian_slot_runs_only_its_shard(tmp_path: Path) -> None:
    for index in range(6):
        (tmp_path / f"task-{index}.gjf").write_text("input")
    (tmp_path / "g16").write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$1\" >>ran.txt\n")
    (tmp_path / "g16").chmod(0o755)
    result = subprocess.run(
        ["bash", "-c", _serial_gaussian_tail("dpa")], cwd=tmp_path,
        capture_output=True, text=True, timeout=10,
        env={**os.environ, "GAUSSIAN_CMD": str(tmp_path / "g16"),
             "DPA_WORKER_SLOT": "1", "DPA_WORKER_SLOTS": "3"},
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "ran.txt").read_text().splitlines() == [
        "./task-1.gjf", "./task-4.gjf",
    ]
    assert "slot=1 task=task-1.gjf start" in result.stdout
    assert "slot=1 total=2" in result.stdout
    assert "slot=1 task=task-1.gjf status=OK exit_code=0 completed=1 total=2 remaining=1" in result.stdout
    assert "slot=1 task=task-4.gjf status=OK exit_code=0 completed=2 total=2 remaining=0" in result.stdout
    assert (tmp_path / "results/g16-current-1.txt").read_text() == ""


def test_gaussian_slot_exposes_current_file_while_running(tmp_path: Path) -> None:
    (tmp_path / "task.gjf").write_text("input")
    command = tmp_path / "g16"
    command.write_text("#!/usr/bin/env bash\nsleep 1\n")
    command.chmod(0o755)
    process = subprocess.Popen(
        ["bash", "-c", _serial_gaussian_tail("dpa")], cwd=tmp_path,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**os.environ, "GAUSSIAN_CMD": str(command)},
    )
    current = tmp_path / "results/g16-current.txt"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not current.is_file():
        time.sleep(0.02)
    assert current.read_text().strip() == "task.gjf"
    assert process.poll() is None
    stdout, stderr = process.communicate(timeout=5)
    assert process.returncode == 0, stderr
    assert "completed=1 total=1 remaining=0" in stdout
    assert current.read_text() == ""


@pytest.mark.parametrize("mode", ["plain", "fixed-only", "link1"])
def test_gaussian_molecule_section_contains_xyz_atoms(tmp_path: Path, mode: str) -> None:
    xyz = tmp_path / "water.xyz"
    xyz.write_text("3\n1,2\nO 0 0 0\nH 0.758 0 0.504\nH -0.758 0 0.504\n")
    text = render_gjf(
        xyz,
        title="water",
        charge="0",
        multiplicity="1",
        nproc="1",
        mem="1GB",
        route_line="#p HF/STO-3G opt",
        chk_name="water.chk",
        fixed_route_line="#p HF/STO-3G opt=modredundant",
        final_route_line="#p HF/STO-3G opt geom=allcheck guess=read",
        link1_mode=mode,
    )
    # Gaussian ends the Cartesian molecule at the first blank line after charge/spin.
    lines = text.splitlines()
    molecule = []
    for line in lines[lines.index("0 1") + 1:]:
        if not line.strip():
            break
        molecule.append(line.split())
    assert [atom[0] for atom in molecule] == ["O", "H", "H"]
    assert [[float(v) for v in atom[1:]] for atom in molecule] == [
        [0.0, 0.0, 0.0], [0.758, 0.0, 0.504], [-0.758, 0.0, 0.504],
    ]
