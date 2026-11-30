"""
Run the whole experiment on a Colab TPU from your own computer's terminal.

This is a thin wrapper around the official Colab CLI (`google-colab-cli`), Google's
supported client for the Colab API. The CLI does the hard parts: signing in,
allocating a TPU runtime, mounting Google Drive, moving files and running code in
the runtime's Jupyter kernel. This script only strings those pieces together for
SDPO.

One-time setup on your computer (macOS or Linux, Python 3.12+)
--------------------------------------------------------------
    pip install google-colab-cli
    gcloud auth application-default login --scopes=openid,\
https://www.googleapis.com/auth/cloud-platform,\
https://www.googleapis.com/auth/userinfo.email,\
https://www.googleapis.com/auth/colaboratory

Typical use
-----------
    python scripts/colab_run.py up                   # TPU runtime + Drive + code + libraries
    python scripts/colab_run.py data                 # steps 00 + 01: download and convert (once)
    python scripts/colab_run.py quick-test           # a few minutes: does everything run?
    python scripts/colab_run.py evaluate --stage 0   # the pretrained model
    python scripts/colab_run.py train --stage 1      # Stage 1 (long)
    python scripts/colab_run.py train --stage 2
    python scripts/colab_run.py train --stage 3
    python scripts/colab_run.py more-seeds           # seeds 1+2, then average with seed 0
    python scripts/colab_run.py download             # copy metrics to this computer
    python scripts/colab_run.py down                 # release the TPU

How long jobs work
------------------
Every job runs on the runtime in its own process and writes everything to a log
file in your Drive (sdpo_runs/colab_jobs/log.txt). Your terminal shows the log live.
You can press Ctrl+C at any time: that only stops *watching*, the job keeps going.
Watch again later with

    python scripts/colab_run.py logs --follow

Only one job can run at a time. If one is still going, `train` refuses to start a
second one; check it with `logs` or `status`. Colab runtimes also have a maximum
lifetime, so a very long Stage 1 may be cut off: then run `up` and the same `train`
command again, and training continues from its last checkpoint in Drive.
"""

import argparse
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

PROJECT_FOLDER = Path(__file__).resolve().parents[1]  # the sdpo_dna module folder

# Where things live inside the Colab runtime.
# The module is unpacked as /content/SDPO_project/sdpo_dna so `import sdpo_dna` works from the scripts.
REMOTE_PROJECT_ROOT = "/content/SDPO_project"
REMOTE_CODE_DIR = f"{REMOTE_PROJECT_ROOT}/sdpo_dna"
REMOTE_ARCHIVE = "/content/sdpo_dna.tar.gz"
REMOTE_RESULTS_ARCHIVE = "/content/sdpo_results.tar.gz"
DEFAULT_ROOT = "/content/drive/MyDrive/sdpo_runs"

# Things in this folder we do not upload.
SKIP_NAMES = {"__pycache__", ".pytest_cache", "sdpo_runs", "colab_results", "results", ".DS_Store"}


# ---------------------------------------------------------------------------
# Small helpers around the `colab` command
# ---------------------------------------------------------------------------
def colab(*arguments, stdin_text=None, capture=False, check=True):
    """Run the `colab` command line tool.

    capture=False shows its output in our terminal as it arrives (nice for prompts,
    e.g. the Drive sign-in). capture=True returns the text instead, so the caller can
    pick out the interesting lines.
    """
    command = ["colab", *arguments]
    if not capture:
        print(f"$ {' '.join(shlex.quote(part) for part in command)}", flush=True)
    result = subprocess.run(command, input=stdin_text, text=True,
                            capture_output=capture)
    if check and result.returncode != 0:
        message = (result.stderr or "").strip() if capture else ""
        raise SystemExit(f"`{' '.join(command)}` failed (exit code {result.returncode}). {message}\n"
                         "If it says you are not signed in, run the two setup commands "
                         "at the top of this file.")
    return result.stdout if capture else ""


def run_python(session, code, timeout="0", capture=False):
    """Run Python code in the runtime's kernel. timeout "0" means: never give up."""
    return colab("exec", "-s", session, "--timeout", str(timeout),
                 stdin_text=code, capture=capture)


def run_shell(session, command, timeout="0", cwd=REMOTE_CODE_DIR):
    """Run a shell command in the runtime and show its output.

    `colab exec` always starts in /content, so we change into the code folder first;
    otherwise the relative paths scripts/... would not be found.

    PYTHONUNBUFFERED=1 so the child's prints show up line by line (without it, a
    failing script often looks silent and only the CalledProcessError appears).
    """
    code = f"""
import os, subprocess, sys
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
result = subprocess.run({command!r}, shell=True, cwd={cwd!r}, env=env)
if result.returncode:
    raise SystemExit(result.returncode)
"""
    return run_python(session, code, timeout=timeout)


# ---------------------------------------------------------------------------
# Sending this folder's code to the runtime
# ---------------------------------------------------------------------------
def upload_code(session):
    """Pack this folder into a .tar.gz, upload it and unpack it in the runtime.

    We upload instead of `git clone` so the code does not have to be pushed anywhere
    and your local edits are included.
    """
    def skip(entry):
        return None if set(Path(entry.name).parts) & SKIP_NAMES else entry

    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "sdpo_dna.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for item in sorted(PROJECT_FOLDER.iterdir()):
                if item.name not in SKIP_NAMES:
                    tar.add(item, arcname=f"sdpo_dna/{item.name}", filter=skip)
        print(f"Uploading the code ({archive.stat().st_size / 1e6:.1f} MB) ...")
        colab("upload", "-s", session, str(archive), REMOTE_ARCHIVE)

    run_shell(session, f"rm -rf {REMOTE_CODE_DIR} && mkdir -p {REMOTE_PROJECT_ROOT} "
                       f"&& tar -xzf {REMOTE_ARCHIVE} -C {REMOTE_PROJECT_ROOT} "
                       f"&& ls {REMOTE_CODE_DIR}",
              cwd="/content")          # not REMOTE_CODE_DIR: it does not exist yet on a fresh runtime


# IMPORTANT: never `import jax` inside the Jupyter kernel on a Colab TPU.
# The first process that touches the TPU keeps it. Our jobs run as separate
# `python` processes, so the kernel must not claim the chip.
CHECK_TPU_COMMAND = (
    "python -c \"import jax; d=jax.devices()[0]; "
    "print('JAX', jax.__version__, '| devices:', jax.device_count(), 'x', d.device_kind); "
    "assert d.platform=='tpu', 'no TPU — recreate with: up --tpu v5e1'\""
)


def install_libraries(session):
    """Add what Colab's TPU image is missing.

    The TPU image already ships JAX (built for its TPU driver), PyTorch, pandas and
    scipy. Installing `jax[tpu]` on top usually breaks the TPU, so we only add optax.
    The JAX/TPU check runs in a short-lived child process so the kernel never locks
    the TPU.
    """
    run_shell(session, "pip install -q optax")
    run_shell(session, CHECK_TPU_COMMAND, cwd="/content")


# ---------------------------------------------------------------------------
# Long jobs
# ---------------------------------------------------------------------------
# A job is a normal command (python scripts/...), started in its own process so that
# it does not depend on our connection, with everything it prints going to one log
# file in Drive. A second tiny file records the exit code when it finishes.

START_JOB_CODE = """
import os, subprocess
command = {command!r}
log = open({log!r}, "a")
log.write("\\n===== " + command + " =====\\n")
log.flush()
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
# Run in a separate process so the Jupyter kernel never holds the TPU lock.
process = subprocess.Popen(
    "(" + command + ") >> " + {log!r} + " 2>&1; echo $? > " + {status!r},
    shell=True, cwd={cwd!r}, env=env,
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    start_new_session=True)          # its own session: it survives a disconnect
open({pid!r}, "w").write(str(process.pid))
print("Started job", process.pid)
"""

POLL_JOB_CODE = """
lines = open({log!r}, errors="replace").read().splitlines()
for line in lines[max({start}, 0):]:
    print(line)
try:
    print("@@STATUS@@", open({status!r}).read().strip())
except FileNotFoundError:
    print("@@STATUS@@ running")
print("@@LINES@@", len(lines))
"""

LAST_LINES_CODE = """
lines = open({log!r}, errors="replace").read().splitlines()
for line in lines[-max({count}, 1):]:
    print(line)
try:
    print("@@STATUS@@", open({status!r}).read().strip())
except FileNotFoundError:
    print("@@STATUS@@ running")
print("@@LINES@@", len(lines))
"""


def job_files(root):
    """Where a job writes its log, exit code and process id (all in Drive)."""
    folder = f"{root}/colab_jobs"
    return folder, {"log": f"{folder}/log.txt", "status": f"{folder}/last_exit_code.txt",
                    "pid": f"{folder}/last_pid.txt"}


def start_job(session, command, root):
    folder, files = job_files(root)
    run_python(session, f"import os\nos.makedirs({folder!r}, exist_ok=True)", timeout="120")
    # Remove the old exit code, otherwise we would think the new job already ended.
    run_python(session, f"import os\np = {files['status']!r}\n"
                        f"os.path.exists(p) and os.remove(p)", timeout="120")
    code = START_JOB_CODE.format(command=command, cwd=REMOTE_CODE_DIR, **files)
    print(run_python(session, code, timeout="120", capture=True).strip())
    print(f"Log file (in your Drive): {files['log']}")


def follow_job(session, root, start=0, last_lines=None):
    """Show the job's new log lines until it finishes, then return its exit code.

    We ask the runtime for new lines now and then instead of keeping one long
    connection open, so losing the connection (sleeping laptop, Ctrl+C) never stops
    the job itself. `last_lines` shows only the end of the log and returns at once.
    """
    folder, files = job_files(root)
    printed = start
    while True:
        try:
            if last_lines is not None:
                template = LAST_LINES_CODE.format(count=last_lines, **files)
            else:
                template = POLL_JOB_CODE.format(start=printed, **files)
            text = run_python(session, template, timeout="120", capture=True)
        except SystemExit:
            print("Lost the connection to the runtime. The job keeps running; "
                  "reconnect and use `logs`.")
            return None
        status, total = "running", printed
        for line in text.splitlines():
            if line.startswith("@@STATUS@@"):
                status = line.split("@@", 2)[2].strip()
            elif line.startswith("@@LINES@@"):
                total = int(line.split("@@", 2)[2])
            else:
                print(line, flush=True)
        if last_lines is not None:
            if status == "running":
                print("The job is still running.")
            else:
                print(f"The last job finished with exit code {status}.")
            return None
        printed = total
        if status != "running":
            print(f"\nJob finished with exit code {status}.")
            return int(status)
        time.sleep(10)


def job_is_running(session, root):
    """True if a job started earlier is still running on the runtime.

    A finished job writes last_exit_code.txt; if that file exists, we are done even
    if Linux has already reused the old process id. We also check /proc/pid/cmdline
    so a reused PID that belongs to some other process is not mistaken for our job.
    """
    folder, files = job_files(root)
    code = f"""
import os
status, pid_path = {files['status']!r}, {files['pid']!r}
running = False
if not os.path.exists(status):
    try:
        pid = int(open(pid_path).read())
        cmdline = open(f"/proc/{{pid}}/cmdline", "rb").read().decode("latin1")
        running = any(name in cmdline for name in
                      ("03_evaluate.py", "04_train_stage.py", "05_run_paper_pipeline.py"))
    except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
        running = False
print("@@RUNNING@@", "yes" if running else "no")
"""
    return "@@RUNNING@@ yes" in run_python(session, code, timeout="120", capture=True)


# ---------------------------------------------------------------------------
# The commands you type
# ---------------------------------------------------------------------------
def session_is_alive(session):
    """True if `colab status` can still talk to this session."""
    result = subprocess.run(["colab", "status", "-s", session],
                            capture_output=True, text=True)
    text = (result.stdout or "") + (result.stderr or "")
    return result.returncode == 0 and "not found" not in text.lower() and "lost" not in text.lower()


def command_up(args):
    if session_is_alive(args.session):
        print(f"Reusing existing session '{args.session}'.")
    else:
        colab("new", "-s", args.session, "--tpu", args.tpu)
        print("\nMounting Google Drive. A browser window may open the first time.")
        colab("drivemount", "-s", args.session)
    # A previous JAX import in the kernel can lock the TPU for every child process.
    colab("restart-kernel", "-s", args.session, check=False)
    upload_code(args.session)
    install_libraries(args.session)
    print(f"\nRuntime '{args.session}' is ready. Results go to {args.root}")


def command_data(args):
    run_shell(args.session, f"python scripts/00_download_data.py --root {args.root}")
    run_shell(args.session, f"python scripts/01_convert_checkpoints.py --root {args.root}")


def command_quick_test(args):
    """Tiny versions of every step, sharing the already downloaded data."""
    quick_root = "/content/sdpo_quick_test"
    run_shell(args.session, f"mkdir -p {quick_root} && ln -sfn {args.root}/data {quick_root}/data "
                            f"&& ln -sfn {args.root}/jax_weights {quick_root}/jax_weights")
    run_shell(args.session, f"python scripts/03_evaluate.py --root {quick_root} "
                            f"--stage 0 --quick-test")
    run_shell(args.session, f"python scripts/04_train_stage.py --root {quick_root} --stage 1 "
                            f"--quick-test --epochs 1 --max-train-rows 500")
    run_shell(args.session, f"python scripts/04_train_stage.py --root {quick_root} --stage 2 "
                            f"--quick-test --epochs 1 --num-relabeled-samples 100 --batch-size 50")
    print("\nQuick test finished. Now run:  data, evaluate --stage 0, train --stage 1, ...")


def command_evaluate(args):
    if job_is_running(args.session, args.root):
        raise SystemExit("A job is already running on this runtime. Wait for it to finish first.")
    command = f"python scripts/03_evaluate.py --root {args.root} --stage {args.stage}"
    if args.jaspar:
        command += " --jaspar"
    start_job(args.session, command, args.root)
    print("\nShowing the log now. Press Ctrl+C to stop watching; the job keeps running.")
    follow_job(args.session, args.root)


def command_train(args, extra_options):
    if job_is_running(args.session, args.root):
        raise SystemExit("A job is already running on this runtime (they share one kernel). "
                         "Wait for it to finish, or release the runtime with `down`.")
    command = f"python scripts/04_train_stage.py --root {args.root} --stage {args.stage}"
    if extra_options:
        command += " " + " ".join(shlex.quote(option) for option in extra_options)
    start_job(args.session, command, args.root)
    print("\nShowing the log now. Press Ctrl+C to stop watching; the job keeps running.")
    follow_job(args.session, args.root)


def command_pipeline(args):
    if job_is_running(args.session, args.root):
        raise SystemExit("A job is already running on this runtime. Wait for it to finish first.")
    seeds = " ".join(str(seed) for seed in args.seeds)
    start_job(args.session, f"python scripts/05_run_paper_pipeline.py --root {args.root} "
                            f"--seeds {seeds}", args.root)
    print("\nShowing the log now. Press Ctrl+C to stop watching; the job keeps running.")
    follow_job(args.session, args.root)


def command_more_seeds(args):
    """Train seeds 1 and 2 (default), then average with seed 0 against the paper."""
    if job_is_running(args.session, args.root):
        raise SystemExit("A job is already running on this runtime. Wait for it to finish first.")
    seeds = " ".join(str(seed) for seed in args.seeds)
    average_with = " ".join(str(seed) for seed in args.average_with)
    command = (f"python scripts/06_run_more_seeds_and_average.py --root {args.root} "
               f"--seeds {seeds} --average-with {average_with}")
    if args.average_only:
        command += " --average-only"
    start_job(args.session, command, args.root)
    print("\nShowing the log now. Press Ctrl+C to stop watching; the job keeps running.")
    follow_job(args.session, args.root)


def command_logs(args):
    """Print the log. With --follow, keep printing new lines until the job ends."""
    if args.follow:
        print("Showing new log lines. Press Ctrl+C to stop watching (the job keeps running).")
        follow_job(args.session, args.root, start=0)
    else:
        follow_job(args.session, args.root, last_lines=args.lines)


def command_status(args):
    colab("status", "-s", args.session, check=False)
    follow_job(args.session, args.root, last_lines=5)


def command_download(args):
    """Copy metrics, sequences and logs out of Drive onto this computer."""
    destination = Path(args.destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    patterns = " -o ".join(f"-name '{name}'" for name in
                           ("*_metrics.json", "*_sequences.txt", "stage_config.json", "log.txt"))
    run_shell(args.session, f"cd {shlex.quote(args.root)} "
                            f"&& tar --exclude='._*' -czf {REMOTE_RESULTS_ARCHIVE} "
                            f"$(find runs colab_jobs -type f \\( {patterns} \\))")
    colab("download", "-s", args.session, REMOTE_RESULTS_ARCHIVE,
          str(destination / "sdpo_results.tar.gz"))
    with tarfile.open(destination / "sdpo_results.tar.gz") as tar:
        members = [member for member in tar.getmembers() if ".." not in Path(member.name).parts]
        tar.extractall(destination, members=members)
    print(f"Results are in {destination}")


def command_down(args):
    colab("stop", "-s", args.session)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", default="sdpo", help="name of the Colab session")
    parser.add_argument("--root", default=DEFAULT_ROOT,
                        help="folder on the runtime (in Drive) for data and results")
    subparsers = parser.add_subparsers(dest="command", required=True)

    up = subparsers.add_parser("up", help="create a TPU runtime, mount Drive, upload the code")
    up.add_argument("--tpu", default="v5e1", choices=("v5e1", "v6e1"),
                    help="TPU type offered by Colab (one chip either way; "
                         "v5e1 is more often available than v6e1)")
    up.set_defaults(function=command_up)

    subparsers.add_parser("data", help="steps 00 and 01: download the data, convert the checkpoints"
                          ).set_defaults(function=command_data)
    subparsers.add_parser("quick-test", help="run every step with tiny sizes (a few minutes)"
                          ).set_defaults(function=command_quick_test)

    evaluate = subparsers.add_parser("evaluate", help="step 03: evaluate one stage")
    evaluate.add_argument("--stage", type=int, default=0, choices=(0, 1, 2, 3))
    evaluate.add_argument("--jaspar", action="store_true",
                          help="also compute the JASPAR metric (needs `pip install grelu==1.0.2`)")
    evaluate.set_defaults(function=command_evaluate)

    train = subparsers.add_parser(
        "train", help="step 04: train one stage, in the background",
        epilog="Any other option is passed to 04_train_stage.py, e.g.\n"
               "  colab_run.py train --stage 2 --beta 0.4 --epochs 1 --skip-eval",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    train.add_argument("--stage", type=int, required=True, choices=(1, 2, 3))
    train.set_defaults(function=command_train, extra_options=True, script="04_train_stage.py")

    pipeline = subparsers.add_parser("pipeline", help="step 05: all stages and seeds, in the background")
    pipeline.add_argument("--seeds", type=int, nargs="+", default=[0])
    pipeline.set_defaults(function=command_pipeline)

    more = subparsers.add_parser(
        "more-seeds",
        help="run seeds 1 and 2, then average with seed 0 (scripts/06_run_more_seeds_and_average.py)")
    more.add_argument("--seeds", type=int, nargs="+", default=[1, 2],
                      help="extra seeds to train (default: 1 2)")
    more.add_argument("--average-with", type=int, nargs="+", default=[0, 1, 2],
                      help="seeds to average if Stage-3 metrics exist (default: 0 1 2)")
    more.add_argument("--average-only", action="store_true",
                      help="skip training; only average finished Stage-3 results")
    more.set_defaults(function=command_more_seeds)

    logs = subparsers.add_parser("logs", help="show the log of the last job")
    logs.add_argument("--follow", action="store_true", help="keep printing new lines")
    logs.add_argument("--lines", type=int, default=50)
    logs.set_defaults(function=command_logs)

    subparsers.add_parser("status", help="hardware, and whether the job is still running"
                          ).set_defaults(function=command_status)

    download = subparsers.add_parser("download", help="copy metrics and logs to this computer")
    download.add_argument("--destination", default=str(PROJECT_FOLDER / "results" / "colab_results"))
    download.set_defaults(function=command_download)

    subparsers.add_parser("down", help="stop the runtime and release the TPU"
                          ).set_defaults(function=command_down)
    return parser


def main():
    if shutil.which("colab") is None:
        raise SystemExit("The `colab` command was not found. Install it with:\n"
                         "    pip install google-colab-cli\n"
                         "then sign in (see the setup instructions at the top of this file).")
    # parse_known_args lets `train --stage 1 --beta 0.4` pass the unknown options
    # straight to 04_train_stage.py, without needing a `--` separator.
    args, extra_options = build_parser().parse_known_args()
    if extra_options and not getattr(args, "extra_options", False):
        raise SystemExit(f"unrecognized arguments: {' '.join(extra_options)}")
    if getattr(args, "extra_options", False):
        args.function(args, extra_options)
    else:
        args.function(args)


if __name__ == "__main__":
    main()
