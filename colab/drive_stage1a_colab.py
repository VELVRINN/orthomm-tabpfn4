"""Local orchestrator to run Stage 1A on a Colab T4 GPU with incremental checkpoint sync & guaranteed cleanup."""

from __future__ import annotations

import json
import os
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SESSION = "door24-s1a"
REMOTE_WORK = "/content/stage1a_work"
LOCAL_OUT_JSON = ROOT / "results" / "eval" / "phase1_tabpfn35_ablation.json"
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

    # Package orthomm/ + runner + strable_12_manifest.json cleanly (ZERO secrets in tarball!)
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "stage1a_pkg.tgz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for p in (ROOT / "orthomm").glob("*.py"):
                tf.add(p, arcname=f"orthomm/{p.name}")
            tf.add(ROOT / "colab" / "run_stage1a_ablation_and_bundles.py", arcname="run_stage1a_ablation_and_bundles.py")
            tf.add(ROOT / "results" / "data_manifest" / "strable_12_manifest.json", arcname="strable_12_manifest.json")

        # Ephemeral env file uploaded strictly to Colab /content (deleted before termination)
        env_path = Path(td) / "ephemeral_token.env"
        env_path.write_text(f"TABPFN_TOKEN={tabpfn_token}\nTABPFN_NO_BROWSER=1\n")

        print(f"[drive1a] Launching Colab L4 session '{SESSION}'...", flush=True)
        for alloc_try in range(1, 4):
            try:
                _run(["colab", "new", "-s", SESSION, "--gpu", "L4"], check=True)
                break
            except RuntimeError as e:
                if alloc_try == 3:
                    raise
                print(f"[drive1a] L4 alloc retry {alloc_try}/3 after 20s ({e})...", flush=True)
                time.sleep(20)

        try:
            _colab_exec(f"import os; os.makedirs('{REMOTE_WORK}', exist_ok=True)", timeout=60, capture=True)
            _run(["colab", "upload", "-s", SESSION, str(tar_path), f"{REMOTE_WORK}/stage1a_pkg.tgz"], check=True)
            _run(["colab", "upload", "-s", SESSION, str(env_path), f"{REMOTE_WORK}/ephemeral_token.env"], check=True)

            setup_cmd = f"""
import os, subprocess, sys
os.makedirs('{REMOTE_WORK}', exist_ok=True)
subprocess.run(['tar', '-xzf', '{REMOTE_WORK}/stage1a_pkg.tgz', '-C', '{REMOTE_WORK}'], check=True)
for pip_args in (
    ['multabench==0.2.4', 'strable==0.6.9', 'skrub==0.12.0', 'sentence-transformers', 'nltk', 'lightgbm', 'pyarrow'],
    ['-U', 'tabpfn>=10.5.0'],
):
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *pip_args], text=True, capture_output=True)
    if r.returncode != 0:
        print('PIP STDOUT:', r.stdout, 'PIP STDERR:', r.stderr, flush=True)
        raise RuntimeError(f'pip failed on {{pip_args}}')
import torch, tabpfn
from tabpfn.constants import ModelVersion
assert hasattr(ModelVersion, 'V3_5_FAST'), f'Expected tabpfn>=10.5.0, got {{tabpfn.__version__}}'
print('COLAB GPU READY:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', 'tabpfn=', tabpfn.__version__, flush=True)
"""
            print("[drive1a] Installing deps on Colab T4...", flush=True)
            _colab_exec(setup_cmd, timeout=600)

            run_cmd = f"""
import os, subprocess, sys, pathlib
env = os.environ.copy()
for line in pathlib.Path('{REMOTE_WORK}/ephemeral_token.env').read_text().splitlines():
    if '=' in line:
        k, v = line.split('=', 1)
        env[k.strip()] = v.strip()
env['PYTHONPATH'] = '{REMOTE_WORK}'
env['STAGE1A_WORK_DIR'] = '{REMOTE_WORK}'
env['OMP_NUM_THREADS'] = '4'
# Pre-verify tabpfn token & license status (booleans only, never print secret!)
chk_code = \"\"\"
import os
from tabpfn.browser_auth import get_cached_token, verify_token, check_license_accepted, _get_license_name, save_token
from tabpfn.settings import settings
tok = os.environ.get('TABPFN_TOKEN', '')
ct = get_cached_token()
print('PREFLIGHT: env_tok_len=', len(tok), 'cached_tok_present=', ct is not None, flush=True)
if tok:
    vt = verify_token(tok, settings.tabpfn.auth_api_url)
    print('PREFLIGHT: verify_token=', vt, flush=True)
    if vt is True:
        save_token(tok)
    for repo in ('Prior-Labs/tabpfn_3_5', 'Prior-Labs/tabpfn_2_5', 'Prior-Labs/TabPFN-v2.5'):
        try:
            ln = _get_license_name(repo)
            la = check_license_accepted(tok, settings.tabpfn.auth_api_url, ln)
            print(f'PREFLIGHT: repo={{repo}} lic={{ln}} accepted={{la}}', flush=True)
        except Exception as ex:
            print(f'PREFLIGHT: repo={{repo}} err={{ex}}', flush=True)
\"\"\"
subprocess.run([sys.executable, '-c', chk_code], env=env, check=False)
proc = subprocess.Popen(
    [sys.executable, '-u', '{REMOTE_WORK}/run_stage1a_ablation_and_bundles.py'],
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
    raise RuntimeError(f'Stage 1A exited with code {{rc}}')
# Pack outputs cleanly (remove ephemeral token first!)
try:
    os.remove('{REMOTE_WORK}/ephemeral_token.env')
except FileNotFoundError:
    pass
subprocess.run(['tar', '-czf', '{REMOTE_WORK}/stage1a_results.tgz', '-C', '{REMOTE_WORK}/out', 'phase1_tabpfn35_ablation.json', 'strable12_tabpfn35_ref.json'], check=True)
subprocess.run(['tar', '-czf', '{REMOTE_WORK}/stage1c_bundles.tgz', '-C', '{REMOTE_WORK}/out', 'stage1c_bundles'], check=True)
print('PACKED_DONE', flush=True)
"""
            print("[drive1a] Running Stage 1A (40 Core x 3 folds + STRABLE-12 bundles) on Colab T4...", flush=True)
            _colab_exec(run_cmd, timeout=0)

            # Download results + compact Stage 1C bundles
            res_tgz = Path(td) / "stage1a_results.tgz"
            bun_tgz = Path(td) / "stage1c_bundles.tgz"
            print("[drive1a] Downloading Stage 1A summary & Stage 1C bundles...", flush=True)
            _run(["colab", "download", "-s", SESSION, f"{REMOTE_WORK}/stage1a_results.tgz", str(res_tgz)], check=True)
            _run(["colab", "download", "-s", SESSION, f"{REMOTE_WORK}/stage1c_bundles.tgz", str(bun_tgz)], check=True)

            LOCAL_OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            LOCAL_BUNDLES_DIR.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(res_tgz, "r:gz") as tf:
                tf.extractall(LOCAL_OUT_JSON.parent)
            with tarfile.open(bun_tgz, "r:gz") as tf:
                tf.extractall(LOCAL_BUNDLES_DIR.parent)
            print(f"[drive1a] Extracted {LOCAL_OUT_JSON} and {LOCAL_BUNDLES_DIR}", flush=True)

        finally:
            print(f"[drive1a] Cleaning up & terminating Colab session '{SESSION}'...", flush=True)
            try:
                _colab_exec(f"import os; os.path.exists('{REMOTE_WORK}/ephemeral_token.env') and os.remove('{REMOTE_WORK}/ephemeral_token.env')", timeout=30, capture=True)
            except Exception:
                pass
            subprocess.run(["colab", "stop", "-s", SESSION], capture_output=True)
            chk = _run(["colab", "sessions"], check=False)
            print(chk.stdout.strip(), flush=True)


if __name__ == "__main__":
    main()
