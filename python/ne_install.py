"""Standard-library bootstrap for the NE-owned Python environment.

Invoked as a separate process before MATLAB loads Python. No global pip install,
activation, interpreter termination, or deletion of existing environments.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys
import sysconfig
import tempfile
import venv

sys.dont_write_bytecode = True


def probe():
    """Return interpreter facts without importing scientific packages."""
    return dict(executable=str(Path(sys.executable).resolve()),
                version=platform.python_version(), minor=f"{sys.version_info.major}.{sys.version_info.minor}",
                implementation=platform.python_implementation(), bits=struct.calcsize("P") * 8,
                machine=platform.machine().lower(), basePrefix=sys.base_prefix,
                microsoftStore="windowsapps" in str(Path(sys.base_prefix)).lower(),
                freeThreaded=bool(sysconfig.get_config_var("Py_GIL_DISABLED")))


def resolve_requirements(files):
    """Use immutable GitHub archives so bootstrap does not require Git."""
    lines = []
    digest = hashlib.sha256()
    for filename in files:
        path = Path(filename).resolve()
        content = path.read_bytes()
        digest.update(str(path).encode() + b"\0" + content.replace(b"\r\n", b"\n"))
        for line in content.decode("utf-8-sig").splitlines():
            match = re.fullmatch(r"([^#]+?)\s*@\s*git\+https://github.com/([^/]+)/([^/@]+?)(?:\.git)?@([a-f0-9]{40})", line.strip())
            if match:
                name, owner, repo, commit = match.groups()
                line = f"{name.strip()} @ https://github.com/{owner}/{repo}/archive/{commit}.zip"
            lines.append(line)
    return "\n".join(lines) + "\n", digest.hexdigest()


def environment_python(folder):
    return Path(folder) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def check_environment(requirements, backend_dir, verify_gpfa):
    """Check exact pins, dependency consistency, and upstream source identities."""
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    for line in requirements.splitlines():
        match = re.fullmatch(r"([\w.-]+)==([^\s;#]+)", line.strip())
        if match:
            name, expected = match.groups()
            actual = importlib.metadata.version(name)
            # A CUDA local-version suffix satisfies the same public torch pin.
            if actual.split("+")[0] != expected:
                raise RuntimeError(f"{name}: expected {expected}, found {actual}.")
    info = {"interpreter": probe()}
    if verify_gpfa:
        sys.path.insert(0, str(Path(backend_dir).resolve()))
        from ne_gpfa_bridge.common import backend_info
        info["backends"] = backend_info()
        for name, source in info["backends"]["sources"].items():
            if not source["available"] or not source["matchesPin"]:
                raise RuntimeError(f"{name} is missing or does not match its pinned sources.")
        # Force imports so shared-library/ABI failures are installation failures.
        import numpy, scipy, sklearn, torch, blockinvgpfa, mgplvm  # noqa: F401
    return info


def prepare(args):
    folder = Path(args.environment).absolute()
    target = environment_python(folder)
    marker = folder / "ne-installation.json"
    content, digest = resolve_requirements(args.requirements)
    if args.action == "install":
        if folder.exists() and any(folder.iterdir()) and not marker.is_file():
            raise RuntimeError(f"Refusing to modify an unmarked environment: {folder}. Choose a new Environment folder.")
        if marker.is_file():
            state = json.loads(marker.read_text())
            if state.get("owner") != "NeuralEmbedding":
                raise RuntimeError(f"Environment marker does not belong to NeuralEmbedding: {folder}")
        if not target.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            # Keep ownership even after an interrupted venv/pip operation.
            marker.write_text(json.dumps({"owner": "NeuralEmbedding", "status": "creating"}))
            venv.EnvBuilder(with_pip=True).create(folder)
        resolved = folder / "requirements-resolved.txt"
        resolved.write_text(content, encoding="utf-8")
        if any(line.strip() and not line.lstrip().startswith("#") for line in content.splitlines()):
            subprocess.run([str(target), "-m", "pip", "install", "--disable-pip-version-check",
                            "-r", str(resolved)], check=True)
        with (folder / "pip-freeze.txt").open("w", encoding="utf-8") as output:
            subprocess.run([str(target), "-m", "pip", "freeze", "--all"], check=True, stdout=output)
    if not target.is_file():
        raise RuntimeError(f"Environment Python not found: {target}")
    # Verification runs under the target, never under the base interpreter.
    with tempfile.TemporaryDirectory(prefix="ne-python-check-") as temporary:
        result_file = Path(temporary) / "report.json"
        cmd = [str(target), str(Path(__file__).resolve()), "verify", "--report", str(result_file),
               "--backend-dir", args.backend_dir]
        for requirement in args.requirements:
            cmd.extend(["--requirements", requirement])
        if args.verify_gpfa:
            cmd.append("--verify-gpfa")
        completed = subprocess.run(cmd)
        info = json.loads(result_file.read_text())
        if completed.returncode:
            raise RuntimeError(info.get("message", "Python verification failed."))
    info.update(environment=str(folder), requirementsSha256=digest, ready=True, status="ready")
    if args.action == "install":
        marker.write_text(json.dumps(dict(owner="NeuralEmbedding", status="ready",
                                         requirementsSha256=digest, interpreter=info["interpreter"]), indent=2))
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["probe", "install", "check", "verify"])
    parser.add_argument("--report", required=True)
    parser.add_argument("--environment")
    parser.add_argument("--requirements", action="append", default=[])
    parser.add_argument("--backend-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--verify-gpfa", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "probe":
            info = probe()
        elif args.action == "verify":
            content, _ = resolve_requirements(args.requirements)
            info = check_environment(content, args.backend_dir, args.verify_gpfa)
        else:
            info = prepare(args)
        Path(args.report).write_text(json.dumps(info, indent=2), encoding="utf-8")
    except Exception as error:
        Path(args.report).write_text(json.dumps(dict(ready=False, status="failed", message=str(error)), indent=2))
        print(f"NE Python setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
