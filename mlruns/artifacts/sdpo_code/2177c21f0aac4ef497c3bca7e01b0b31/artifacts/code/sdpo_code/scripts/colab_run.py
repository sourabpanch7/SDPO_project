#!/usr/bin/env python
"""
Drive Open-dCoder baseline (and later SDPO) on a Colab GPU from your laptop.

    python scripts/colab_run.py up                 # T4 + Drive + code + deps
    python scripts/colab_run.py quick             # 8 problems/benchmark smoke
    python scripts/colab_run.py baseline          # full HumanEval + MBPP Pass@1
    python scripts/colab_run.py logs --follow
    python scripts/colab_run.py download
    python scripts/colab_run.py down
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

PROJECT_FOLDER = Path(__file__).resolve().parents[1]  # the sdpo_code module folder
# The module is unpacked as /content/SDPO_project/sdpo_code so `import sdpo_code` works from the scripts.
REMOTE_PROJECT_ROOT = "/content/SDPO_project"
REMOTE_CODE_DIR = f"{REMOTE_PROJECT_ROOT}/sdpo_code"
REMOTE_ARCHIVE = "/content/sdpo_code.tar.gz"
REMOTE_RESULTS_ARCHIVE = "/content/sdpo_code_results.tar.gz"
DEFAULT_ROOT = "/content/drive/MyDrive/sdpo_code_runs"
SKIP_NAMES = {"__pycache__", ".pytest_cache", "colab_results", "results", ".DS_Store",
              ".git", "sdpo_code_runs"}


def colab(*arguments, stdin_text=None, capture=False, check=True):
    command = ["colab", "--auth=adc", *arguments]
    if not capture:
        print(f"$ {' '.join(shlex.quote(p) for p in command)}", flush=True)
    result = subprocess.run(command, input=stdin_text, text=True, capture_output=capture)
    if check and result.returncode != 0:
        message = (result.stderr or "").strip() if capture else ""
        raise SystemExit(f"`colab {' '.join(arguments)}` failed ({result.returncode}). {message}")
    return result.stdout if capture else ""


def run_python(session, code, timeout="0", capture=False):
    return colab("exec", "-s", session, "--timeout", str(timeout),
                 stdin_text=code, capture=capture)


def run_shell(session, command, timeout="0", cwd=REMOTE_CODE_DIR):
    code = f"""
import os, subprocess
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
result = subprocess.run({command!r}, shell=True, cwd={cwd!r}, env=env)
if result.returncode:
    raise SystemExit(result.returncode)
"""
    return run_python(session, code, timeout=timeout)


def upload_code(session):
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "sdpo_code.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for path in PROJECT_FOLDER.rglob("*"):
                if not path.is_file():
                    continue
                if any(part in SKIP_NAMES for part in path.parts):
                    continue
                tar.add(path, arcname=str(Path("sdpo_code") / path.relative_to(PROJECT_FOLDER)))
        print(f"Uploading code ({archive.stat().st_size / 1e6:.1f} MB) ...", flush=True)
        colab("upload", "-s", session, str(archive), REMOTE_ARCHIVE)
    run_shell(session, f"rm -rf {REMOTE_CODE_DIR} && mkdir -p {REMOTE_PROJECT_ROOT} "
                       f"&& tar -xzf {REMOTE_ARCHIVE} -C {REMOTE_PROJECT_ROOT}", cwd="/content")


def install_libraries(session):
    # Pin transformers: Open-dCoder custom modeling breaks on 5.x.
    run_shell(session,
              "pip install -q -r requirements-colab.txt "
              "&& pip install -q 'transformers==4.51.3'",
              cwd=REMOTE_CODE_DIR)


def session_is_alive(session):
    result = subprocess.run(["colab", "--auth=adc", "status", "-s", session],
                            capture_output=True, text=True)
    text = (result.stdout or "") + (result.stderr or "")
    return result.returncode == 0 and "not found" not in text.lower() and "lost" not in text.lower()


def job_paths(root):
    folder = f"{root}/colab_jobs"
    return folder, {
        "log": f"{folder}/log.txt",
        "status": f"{folder}/last_exit_code.txt",
        "pid": f"{folder}/last_pid.txt",
    }


def start_job(session, command, root):
    folder, files = job_paths(root)
    run_shell(session, f"mkdir -p {shlex.quote(folder)} && rm -f {shlex.quote(files['status'])}")
    launcher = f"""
import os, subprocess
command = {command!r}
log = open({files['log']!r}, "a")
log.write("\\n===== " + command + " =====\\n")
log.flush()
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
process = subprocess.Popen(
    "(" + command + ") >> " + {files['log']!r} + " 2>&1; echo $? > " + {files['status']!r},
    shell=True, cwd={REMOTE_CODE_DIR!r}, env=env,
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    start_new_session=True)
open({files['pid']!r}, "w").write(str(process.pid))
print("Started job", process.pid)
"""
    print(run_python(session, launcher, timeout="120", capture=True).strip(), flush=True)


def job_is_running(session, root):
    _, files = job_paths(root)
    code = f"""
import pathlib
status = pathlib.Path({files['status']!r})
pid_path = pathlib.Path({files['pid']!r})
if status.exists():
    print("@@RUNNING@@ no")
elif not pid_path.exists():
    print("@@RUNNING@@ no")
else:
    pid = pid_path.read_text().strip()
    print("@@RUNNING@@ yes" if pathlib.Path(f"/proc/{{pid}}").exists() else "@@RUNNING@@ no")
"""
    return "@@RUNNING@@ yes" in run_python(session, code, timeout="120", capture=True)


def follow_job(session, root, start=0):
    _, files = job_paths(root)
    line_start = start
    while True:
        code = f"""
lines = open({files['log']!r}, errors="replace").read().splitlines()
for line in lines[max({line_start}, 0):]:
    print(line)
try:
    print("@@STATUS@@", open({files['status']!r}).read().strip())
except FileNotFoundError:
    print("@@STATUS@@ running")
print("@@LINES@@", len(lines))
"""
        out = run_python(session, code, timeout="120", capture=True)
        status = "running"
        for line in out.splitlines():
            if line.startswith("@@STATUS@@"):
                status = line.replace("@@STATUS@@", "").strip()
            elif line.startswith("@@LINES@@"):
                try:
                    line_start = int(line.replace("@@LINES@@", "").strip())
                except ValueError:
                    pass
            else:
                print(line, flush=True)
        if status != "running":
            print(f"\nJob finished with exit code {status}.", flush=True)
            return int(status) if status.isdigit() else 1
        time.sleep(5)


def command_up(args):
    if session_is_alive(args.session):
        print(f"Reusing existing session '{args.session}'.")
    else:
        colab("new", "-s", args.session, "--gpu", args.gpu)
        print("\nMounting Google Drive (browser may open the first time).")
        colab("drivemount", "-s", args.session)
    colab("restart-kernel", "-s", args.session, check=False)
    upload_code(args.session)
    install_libraries(args.session)
    run_shell(args.session, f"mkdir -p {shlex.quote(args.root)}")
    print(run_python(args.session, """
import torch, json
print(json.dumps({
  "cuda": torch.cuda.is_available(),
  "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}, indent=2))
""", capture=True))
    print(f"\nRuntime '{args.session}' ready. Results -> {args.root}")


def command_quick(args):
    if job_is_running(args.session, args.root):
        raise SystemExit("A job is already running. Use logs --follow or wait.")
    start_job(args.session,
              f"python scripts/00_baseline_eval.py --root {args.root} "
              f"--run-name baseline_quick --quick",
              args.root)
    print("Smoke baseline started. Following log ...")
    follow_job(args.session, args.root)


def command_baseline(args):
    if job_is_running(args.session, args.root):
        raise SystemExit("A job is already running. Use logs --follow or wait.")
    extra = ""
    if args.max_problems:
        extra += f" --max-problems {args.max_problems}"
    if args.benchmarks:
        extra += " --benchmarks " + " ".join(args.benchmarks)
    start_job(args.session,
              f"python scripts/00_baseline_eval.py --root {args.root} "
              f"--run-name baseline{extra}",
              args.root)
    print("Full baseline started. Following log ...")
    follow_job(args.session, args.root)


def command_logs(args):
    if args.follow:
        follow_job(args.session, args.root)
    else:
        _, files = job_paths(args.root)
        run_shell(args.session, f"tail -n {args.lines} {shlex.quote(files['log'])}", cwd="/content")


def command_status(args):
    colab("status", "-s", args.session, check=False)


def command_download(args):
    destination = Path(args.destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    run_shell(args.session,
              f"cd {shlex.quote(args.root)} && tar --exclude='._*' -czf {REMOTE_RESULTS_ARCHIVE} "
              f"$(find runs colab_jobs -type f 2>/dev/null)",
              cwd="/content")
    colab("download", "-s", args.session, REMOTE_RESULTS_ARCHIVE,
          str(destination / "sdpo_code_results.tar.gz"))
    with tarfile.open(destination / "sdpo_code_results.tar.gz") as tar:
        members = [m for m in tar.getmembers() if ".." not in Path(m.name).parts]
        tar.extractall(destination, members=members)
    print(f"Results in {destination}")


def command_down(args):
    colab("stop", "-s", args.session)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", default="sdpo-code")
    parser.add_argument("--root", default=DEFAULT_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)

    up = sub.add_parser("up", help="create GPU runtime, mount Drive, upload code, install deps")
    up.add_argument("--gpu", default="T4", choices=("T4", "L4", "A100", "H100", "G4"))
    up.set_defaults(function=command_up)

    sub.add_parser("quick", help="smoke baseline (8 problems per benchmark)").set_defaults(
        function=command_quick)

    base = sub.add_parser("baseline", help="full Pass@1 baseline before fine-tuning")
    base.add_argument("--max-problems", type=int, default=None)
    base.add_argument("--benchmarks", nargs="+", default=["humaneval", "mbpp"])
    base.set_defaults(function=command_baseline)

    logs = sub.add_parser("logs", help="show job log")
    logs.add_argument("--follow", action="store_true")
    logs.add_argument("--lines", type=int, default=80)
    logs.set_defaults(function=command_logs)

    sub.add_parser("status", help="session hardware").set_defaults(function=command_status)
    dl = sub.add_parser("download", help="copy metrics to this computer")
    dl.add_argument("--destination", default=str(PROJECT_FOLDER / "results" / "colab_results"))
    dl.set_defaults(function=command_download)
    sub.add_parser("down", help="release the GPU").set_defaults(function=command_down)
    return parser


def main():
    if shutil.which("colab") is None:
        raise SystemExit("Install google-colab-cli and sign in with gcloud ADC (see proposal).")
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
