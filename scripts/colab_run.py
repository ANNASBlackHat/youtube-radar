#!/usr/bin/env python3
"""Helper CLI to run YouTube Radar jobs on Google Colab via colab-onepercent."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIR_NAMES = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "dist",
    "build",
    "node_modules",
}
EXCLUDED_FILE_NAMES = {
    ".env",
    ".DS_Store",
}
EXCLUDED_SUFFIXES = (
    ".pyc",
    ".pyo",
    ".egg-info",
    "_output.ipynb",
)


def _should_exclude(rel_path: Path) -> bool:
    for part in rel_path.parts:
        if part in EXCLUDED_DIR_NAMES or part.endswith(".egg-info"):
            return True
    if rel_path.name in EXCLUDED_FILE_NAMES:
        return True
    if rel_path.name.endswith(EXCLUDED_SUFFIXES):
        return True
    return False


def create_project_archive(project_root: Path, archive_path: Path) -> Path:
    """Create a gzipped tarball of the project excluding secrets and build artifacts."""
    with tarfile.open(archive_path, "w:gz") as tar:
        for path in sorted(project_root.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(project_root)
            if _should_exclude(rel):
                continue
            tar.add(path, arcname=str(rel))
    return archive_path


def _run_cmd(cmd: list[str], *, dry_run: bool = False, capture: bool = False) -> subprocess.CompletedProcess[str]:
    print(f"[colab_run] $ {shlex.join(cmd)}", file=sys.stderr)
    if dry_run:
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    return subprocess.run(cmd, check=True, text=True, capture_output=capture)


def _exec_python_on_session(
    colab_bin: str,
    session: str,
    code: str,
    *,
    timeout: float,
    dry_run: bool,
) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            colab_bin,
            "exec",
            "-s",
            session,
            "--timeout",
            str(timeout),
            "-f",
            str(tmp_path),
        ]
        _run_cmd(cmd, dry_run=dry_run)
    finally:
        tmp_path.unlink(missing_ok=True)


def _session_exists(colab_bin: str, session: str, *, dry_run: bool) -> bool:
    if dry_run:
        return False
    res = _run_cmd([colab_bin, "sessions"], dry_run=False, capture=True)
    return any(session == token for line in res.stdout.splitlines() for token in line.split())


def _ensure_session(
    colab_bin: str,
    session: str,
    *,
    gpu: str | None,
    dry_run: bool,
) -> None:
    if _session_exists(colab_bin, session, dry_run=dry_run):
        return
    cmd = [colab_bin, "new", "-s", session]
    if gpu:
        cmd.extend(["--gpu", gpu])
    _run_cmd(cmd, dry_run=dry_run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sync YouTube Radar to Google Colab and run a Python module or script via colab-onepercent."
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--module",
        "-m",
        help="Python module to execute on Colab (e.g. youtube_radar.jobs.discover).",
    )
    target.add_argument(
        "--script",
        help="Local Python script path to execute on Colab.",
    )
    parser.add_argument(
        "job_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to the module/script (prefix with --).",
    )
    parser.add_argument(
        "--colab-bin",
        default="colab-onepercent",
        help="Colab CLI binary or wrapper (default: colab-onepercent).",
    )
    parser.add_argument(
        "--session",
        "-s",
        default="youtube-radar",
        help="Named Colab session to create/reuse (default: youtube-radar).",
    )
    parser.add_argument(
        "--ephemeral",
        action="store_true",
        help="Use `colab-onepercent run` to execute a standalone --script on a fresh VM and release it.",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="With --ephemeral, keep the session alive after the script finishes.",
    )
    parser.add_argument(
        "--stop-after",
        action="store_true",
        help="Stop the named session after the job finishes.",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        help="Optional GPU accelerator (e.g. T4, L4, A100). Omit for CPU runtime.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Execution timeout in seconds without output (default: 600).",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Local project root directory to archive and upload.",
    )
    parser.add_argument(
        "--remote-dir",
        default="/content/youtube-radar",
        help="Remote directory on the Colab VM (default: /content/youtube-radar).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=PROJECT_ROOT / ".env",
        help="Local .env file to upload securely in session mode (default: <repo>/.env).",
    )
    parser.add_argument(
        "--upload-env",
        action="store_true",
        help="Upload --env-file to <remote-dir>/.env (chmod 600). Never prints secret values.",
    )
    parser.add_argument(
        "--cleanup-env",
        action="store_true",
        help="Delete <remote-dir>/.env on the remote VM when execution finishes.",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Skip uploading and extracting the project archive.",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip installing the project package and dependencies on Colab.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the colab-onepercent commands without executing them.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    forwarded_args = list(args.job_args)
    if forwarded_args and forwarded_args[0] == "--":
        forwarded_args = forwarded_args[1:]

    if not args.dry_run and shutil.which(args.colab_bin) is None:
        parser.error(f"Colab CLI binary not found on PATH: {args.colab_bin}")

    if args.ephemeral:
        if args.module:
            parser.error("--ephemeral requires --script; use session mode (default) for --module.")
        if args.upload_env:
            parser.error("--upload-env is only supported in session mode to avoid passing secrets via CLI args.")
        script_path = Path(args.script).resolve()
        if not script_path.is_file():
            parser.error(f"Script not found: {script_path}")

        cmd = [args.colab_bin, "run", "--timeout", str(args.timeout)]
        if args.session:
            cmd.extend(["--session", args.session])
        if args.gpu:
            cmd.extend(["--gpu", args.gpu])
        if args.keep:
            cmd.append("--keep")
        cmd.append(str(script_path))
        cmd.extend(forwarded_args)
        _run_cmd(cmd, dry_run=args.dry_run)
        return 0

    project_root = args.project_root.resolve()
    remote_dir = args.remote_dir.rstrip("/")
    remote_archive = "/content/youtube-radar.tar.gz"
    remote_env = f"{remote_dir}/.env"

    if args.upload_env and not args.env_file.is_file() and not args.dry_run:
        parser.error(f"Env file not found: {args.env_file}")

    _ensure_session(args.colab_bin, args.session, gpu=args.gpu, dry_run=args.dry_run)

    env_uploaded = False
    try:
        if not args.skip_upload:
            with tempfile.TemporaryDirectory() as tmpdir:
                archive_path = Path(tmpdir) / "youtube-radar.tar.gz"
                create_project_archive(project_root, archive_path)
                _run_cmd(
                    [args.colab_bin, "upload", "-s", args.session, str(archive_path), remote_archive],
                    dry_run=args.dry_run,
                )
            extract_code = (
                "import tarfile\n"
                "from pathlib import Path\n"
                f"remote_dir = Path({remote_dir!r})\n"
                f"archive = Path({remote_archive!r})\n"
                "remote_dir.mkdir(parents=True, exist_ok=True)\n"
                "with tarfile.open(archive, 'r:gz') as tar:\n"
                "    tar.extractall(remote_dir)\n"
                "archive.unlink(missing_ok=True)\n"
                "print(f'Synced project to {remote_dir}')\n"
            )
            _exec_python_on_session(
                args.colab_bin,
                args.session,
                extract_code,
                timeout=args.timeout,
                dry_run=args.dry_run,
            )

        if not args.skip_install:
            install_code = (
                "import subprocess, sys\n"
                f"remote_dir = {remote_dir!r}\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-e', remote_dir])\n"
                "print('Installed youtube-radar dependencies')\n"
            )
            _exec_python_on_session(
                args.colab_bin,
                args.session,
                install_code,
                timeout=args.timeout,
                dry_run=args.dry_run,
            )

        if args.upload_env:
            _run_cmd(
                [args.colab_bin, "upload", "-s", args.session, str(args.env_file.resolve()), remote_env],
                dry_run=args.dry_run,
            )
            chmod_code = (
                "import os\n"
                f"os.chmod({remote_env!r}, 0o600)\n"
                "print('Secured remote .env permissions (0600)')\n"
            )
            _exec_python_on_session(
                args.colab_bin,
                args.session,
                chmod_code,
                timeout=args.timeout,
                dry_run=args.dry_run,
            )
            env_uploaded = True

        if args.module:
            run_code = (
                "import os, subprocess, sys\n"
                f"os.chdir({remote_dir!r})\n"
                f"cmd = [sys.executable, '-u', '-m', {args.module!r}, *{forwarded_args!r}]\n"
                "env = os.environ.copy()\n"
                f"env['PYTHONPATH'] = {os.path.join(remote_dir, 'src')!r} + os.pathsep + env.get('PYTHONPATH', '')\n"
                "proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
                "assert proc.stdout is not None\n"
                "for line in proc.stdout:\n"
                "    print(line, end='', flush=True)\n"
                "rc = proc.wait()\n"
                "if rc != 0:\n"
                "    raise SystemExit(rc)\n"
            )
        else:
            script_path = Path(args.script).resolve()
            if not script_path.is_file():
                parser.error(f"Script not found: {script_path}")
            remote_script = f"{remote_dir}/_job_{script_path.name}"
            _run_cmd(
                [args.colab_bin, "upload", "-s", args.session, str(script_path), remote_script],
                dry_run=args.dry_run,
            )
            run_code = (
                "import os, subprocess, sys\n"
                f"os.chdir({remote_dir!r})\n"
                f"cmd = [sys.executable, '-u', {remote_script!r}, *{forwarded_args!r}]\n"
                "env = os.environ.copy()\n"
                f"env['PYTHONPATH'] = {os.path.join(remote_dir, 'src')!r} + os.pathsep + env.get('PYTHONPATH', '')\n"
                "proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
                "assert proc.stdout is not None\n"
                "for line in proc.stdout:\n"
                "    print(line, end='', flush=True)\n"
                "rc = proc.wait()\n"
                "if rc != 0:\n"
                "    raise SystemExit(rc)\n"
            )

        _exec_python_on_session(
            args.colab_bin,
            args.session,
            run_code,
            timeout=args.timeout,
            dry_run=args.dry_run,
        )
    finally:
        if args.cleanup_env and (env_uploaded or args.dry_run):
            cleanup_code = (
                "from pathlib import Path\n"
                f"Path({remote_env!r}).unlink(missing_ok=True)\n"
                "print('Removed remote .env')\n"
            )
            _exec_python_on_session(
                args.colab_bin,
                args.session,
                cleanup_code,
                timeout=args.timeout,
                dry_run=args.dry_run,
            )
        if args.stop_after:
            _run_cmd([args.colab_bin, "stop", "-s", args.session], dry_run=args.dry_run)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
