"""Local orchestrator to run Stage 1B on a Colab T4 GPU and download results + 10 forensic PNG cards + Stage 1C bundles."""

from __future__ import annotations

import os
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SESSION = "door24-s1b"
REMOTE_WORK = "/content/stage1b_work"
LOCAL_EVAL_DIR = ROOT / "results" / "eval"
LOCAL_BUNDLES_DIR = ROOT / "results" / "cache" / "stage1c_bundles"


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    res = subprocess.run(cmd, text=True, capture_output=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res


def _colab_exec(code: str, timeout: int = 0, capture: bool = False) -> subprocess.CompletedProcess:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        script_path = tf.name
    try:
        cmd = ["colab", "exec", "-s", SESSION, "--timeout", str(timeout), "-f", script_path]
        return subprocess.run(cmd, text=True, capture_output=capture, check=True)
    finally:
        try:
            os.remove(script_path)
        except OSError:
            pass


def main() -> None:
    load_dotenv(ROOT / ".env")
    tabpfn_token = os.environ.get("TABPFN_TOKEN", "")
    if not tabpfn_token:
        raise RuntimeError("TABPFN_TOKEN missing in .env")

    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "stage1b_pkg.tgz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for p in (ROOT / "orthomm").glob("*.py"):
                tf.add(p, arcname=f"orthomm/{p.name}")
            tf.add(ROOT / "colab" / "run_stage1b_vision_vlm_forensics.py", arcname="run_stage1b_vision_vlm_forensics.py")

        env_path = Path(td) / "ephemeral_token.env"
        env_path.write_text(f"TABPFN_TOKEN={tabpfn_token}\nTABPFN_NO_BROWSER=1\n")

        print(f"[drive1b] Launching Colab GPU session '{SESSION}' (trying T4 then L4)...", flush=True)
        for gpu_try in ("T4", "L4", "T4", "L4"):
            try:
                _run(["colab", "new", "-s", SESSION, "--gpu", gpu_try], check=True)
                print(f"[drive1b] Allocated {gpu_try} cleanly!", flush=True)
                break
            except RuntimeError as e:
                print(f"[drive1b] {gpu_try} alloc busy, waiting 15s ({e})...", flush=True)
                time.sleep(15)
        else:
            raise RuntimeError("Could not allocate Colab L4 or T4 for Stage 1B")

        try:
            _colab_exec(f"import os; os.makedirs('{REMOTE_WORK}', exist_ok=True); print('DIR_OK', flush=True)", timeout=60, capture=False)
            _run(["colab", "upload", "-s", SESSION, str(tar_path), f"{REMOTE_WORK}/stage1b_pkg.tgz"], check=True)
            _run(["colab", "upload", "-s", SESSION, str(env_path), f"{REMOTE_WORK}/ephemeral_token.env"], check=True)

            setup_cmd = f"""
import os, subprocess, sys
subprocess.run(['tar', '-xzf', '{REMOTE_WORK}/stage1b_pkg.tgz', '-C', '{REMOTE_WORK}'], check=True)
for pip_args in (
    ['multabench==0.2.4', 'sentence-transformers', 'transformers>=4.49', 'accelerate', 'qwen-vl-utils', 'pyarrow', 'matplotlib', 'Pillow'],
    ['-U', 'tabpfn>=10.5.0'],
):
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *pip_args], text=True, capture_output=True)
    if r.returncode != 0:
        print('PIP STDOUT:', r.stdout, 'PIP STDERR:', r.stderr, flush=True)
        raise RuntimeError(f'pip failed on {{pip_args}}')
import torch, tabpfn
from tabpfn.constants import ModelVersion
assert hasattr(ModelVersion, 'V3_5_FAST'), f'Expected tabpfn>=10.5.0, got {{tabpfn.__version__}}'
print('STAGE 1B GPU READY:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', 'tabpfn=', tabpfn.__version__, flush=True)
"""
            print("[drive1b] Installing deps on Colab T4...", flush=True)
            _colab_exec(setup_cmd, timeout=600)

            run_cmd = f"""
import os, subprocess, sys, pathlib
env = os.environ.copy()
for line in pathlib.Path('{REMOTE_WORK}/ephemeral_token.env').read_text().splitlines():
    if '=' in line:
        k, v = line.split('=', 1)
        env[k.strip()] = v.strip()
env['PYTHONPATH'] = '{REMOTE_WORK}'
env['STAGE1B_WORK_DIR'] = '{REMOTE_WORK}'
env['OMP_NUM_THREADS'] = '4'
proc = subprocess.Popen(
    [sys.executable, '-u', '{REMOTE_WORK}/run_stage1b_vision_vlm_forensics.py'],
    cwd='{REMOTE_WORK}',
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f'Stage 1B exited with code {{rc}}')
try:
    os.remove('{REMOTE_WORK}/ephemeral_token.env')
except FileNotFoundError:
    pass
subprocess.run(['tar', '-czf', '{REMOTE_WORK}/stage1b_eval.tgz', '-C', '{REMOTE_WORK}/out', 'phase1_visual_forensics.json', 'forensic_cards'], check=True)
subprocess.run(['tar', '-czf', '{REMOTE_WORK}/stage1b_bundles.tgz', '-C', '{REMOTE_WORK}/out', 'stage1c_bundles'], check=True)
print('STAGE1B_PACKED_DONE', flush=True)
"""
            print("[drive1b] Running Stage 1B (5 Raw-Image Dual Vision + L6 VLM + 10 Forensic Cards) on Colab T4...", flush=True)
            _colab_exec(run_cmd, timeout=0)

            eval_tgz = Path(td) / "stage1b_eval.tgz"
            bun_tgz = Path(td) / "stage1b_bundles.tgz"
            print("[drive1b] Downloading Stage 1B forensics, 10 PNG cards, and Stage 1C bundles...", flush=True)
            _run(["colab", "download", "-s", SESSION, f"{REMOTE_WORK}/stage1b_eval.tgz", str(eval_tgz)], check=True)
            _run(["colab", "download", "-s", SESSION, f"{REMOTE_WORK}/stage1b_bundles.tgz", str(bun_tgz)], check=True)

            LOCAL_EVAL_DIR.mkdir(parents=True, exist_ok=True)
            LOCAL_BUNDLES_DIR.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(eval_tgz, "r:gz") as tf:
                tf.extractall(LOCAL_EVAL_DIR, filter="data")
            with tarfile.open(bun_tgz, "r:gz") as tf:
                tf.extractall(LOCAL_BUNDLES_DIR.parent, filter="data")
            print(f"[drive1b] Extracted {LOCAL_EVAL_DIR / 'phase1_visual_forensics.json'} and 10 cards!", flush=True)

        finally:
            print(f"[drive1b] Cleaning up & terminating Colab session '{SESSION}'...", flush=True)
            try:
                _colab_exec(f"import os; os.path.exists('{REMOTE_WORK}/ephemeral_token.env') and os.remove('{REMOTE_WORK}/ephemeral_token.env')", timeout=30, capture=True)
            except Exception:
                pass
            subprocess.run(["colab", "stop", "-s", SESSION], capture_output=True)
            chk = _run(["colab", "sessions"], check=False)
            print(chk.stdout.strip(), flush=True)


if __name__ == "__main__":
    main()
