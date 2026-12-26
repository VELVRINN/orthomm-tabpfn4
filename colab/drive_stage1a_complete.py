"""Fast Colab L4 driver for Stage 1A completion (merges 120 recovered folds + exports Core-40 & STRABLE-12 bundles)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SESSION = "door24-s1a-fin"
REMOTE_WORK = "/content/stage1a_fin"
LOCAL_OUT_JSON = ROOT / "results" / "eval" / "phase1_tabpfn35_ablation.json"
LOCAL_BUNDLES_DIR = ROOT / "results" / "cache" / "stage1c_bundles"
RECOVERED_JSON = ROOT / "results" / "cache" / "s1a_recovered_120.json"
TASK_4829_OUT = Path("/Users/nishuu/.gemini/antigravity/brain/6e1148ba-f66b-4984-920a-bfd116bb5bc6/.system_generated/steps/4829/output.txt")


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
        return subprocess.run(["colab", "exec", "-s", SESSION, "--timeout", str(timeout), "-f", script_path], text=True, capture_output=capture, check=True)
    finally:
        try:
            os.remove(script_path)
        except OSError:
            pass


def _extract_recovered_120() -> Path:
    txt = TASK_4829_OUT.read_text()
    pat = re.compile(r"\] (\S+) f(\d): L0=([-\d.]+) L3a=([-\d.]+) L3b=([-\d.]+) L4=([-\d.]+) L5=([-\d.]+) \(gate=(True|False), k=(\d+)/(\d+), ([\d.]+)s\)")
    rows: dict[str, dict[str, dict]] = {}
    for m in pat.finditer(txt):
        ds, f = m.group(1), m.group(2)
        rows.setdefault(ds, {})[f] = {
            "L0": float(m.group(3)),
            "L3a": float(m.group(4)),
            "L3b": float(m.group(5)),
            "L4": float(m.group(6)),
            "L5": float(m.group(7)),
            "gate": m.group(8) == "True",
            "k5": int(m.group(9)),
            "k3a": int(m.group(10)),
            "sec": float(m.group(11)),
        }
    assert len(rows) == 40 and sum(len(v) for v in rows.values()) == 120, f"Expected 40x3=120, got {len(rows)}"
    RECOVERED_JSON.parent.mkdir(parents=True, exist_ok=True)
    RECOVERED_JSON.write_text(json.dumps(rows, indent=2))
    return RECOVERED_JSON


def main() -> None:
    load_dotenv(ROOT / ".env")
    tabpfn_token = os.environ.get("TABPFN_TOKEN", "")
    if not tabpfn_token:
        raise RuntimeError("TABPFN_TOKEN missing in .env")

    rec_path = _extract_recovered_120()
    print(f"[drive1a-fin] Recovered 40x3=120 folds -> {rec_path}", flush=True)

    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "stage1a_fin_pkg.tgz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for p in (ROOT / "orthomm").glob("*.py"):
                tf.add(p, arcname=f"orthomm/{p.name}")
            tf.add(ROOT / "colab" / "run_stage1a_ablation_and_bundles.py", arcname="run_stage1a_ablation_and_bundles.py")
            tf.add(ROOT / "colab" / "run_stage1a_complete_and_bundles.py", arcname="run_stage1a_complete_and_bundles.py")
            tf.add(ROOT / "results" / "data_manifest" / "strable_12_manifest.json", arcname="strable_12_manifest.json")
            tf.add(rec_path, arcname="s1a_recovered_120.json")

        env_path = Path(td) / "ephemeral_token.env"
        env_path.write_text(f"TABPFN_TOKEN={tabpfn_token}\nTABPFN_NO_BROWSER=1\n")

        existing = _run(["colab", "sessions"], check=False).stdout
        if f"[{SESSION}]" in existing:
            print(f"[drive1a-fin] Reusing live Colab L4 session '{SESSION}'...", flush=True)
        else:
            print(f"[drive1a-fin] Launching Colab L4 session '{SESSION}'...", flush=True)
            for attempt in range(1, 4):
                try:
                    _run(["colab", "new", "-s", SESSION, "--gpu", "L4"], check=True)
                    break
                except RuntimeError as e:
                    if attempt == 3:
                        raise
                    print(f"[drive1a-fin] L4 alloc retry {attempt}/3 after 20s...", flush=True)
                    time.sleep(20)

        try:
            _colab_exec(f"import os; os.makedirs('{REMOTE_WORK}', exist_ok=True); print('DIR_OK', flush=True)", timeout=60, capture=False)
            _run(["colab", "upload", "-s", SESSION, str(tar_path), f"{REMOTE_WORK}/stage1a_fin_pkg.tgz"], check=True)
            _run(["colab", "upload", "-s", SESSION, str(env_path), f"{REMOTE_WORK}/ephemeral_token.env"], check=True)

            setup_cmd = f"""
import os, subprocess, sys
subprocess.run(['tar', '-xzf', '{REMOTE_WORK}/stage1a_fin_pkg.tgz', '-C', '{REMOTE_WORK}'], check=True)
for pip_args in (
    ['multabench==0.2.4', 'strable==0.6.9', 'skrub==0.12.0', 'sentence-transformers', 'nltk', 'lightgbm', 'pyarrow'],
    ['-U', 'tabpfn>=10.5.0'],
):
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *pip_args], text=True, capture_output=True)
    if r.returncode != 0:
        print('PIP ERR:', r.stderr, flush=True)
        raise RuntimeError('pip failed')
import torch, tabpfn
print('READY:', torch.cuda.get_device_name(0), 'tabpfn=', tabpfn.__version__, flush=True)
"""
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
proc = subprocess.Popen(
    [sys.executable, '-u', '{REMOTE_WORK}/run_stage1a_complete_and_bundles.py'],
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
    raise RuntimeError(f'Stage 1A completion exited with code {{rc}}')
os.path.exists('{REMOTE_WORK}/ephemeral_token.env') and os.remove('{REMOTE_WORK}/ephemeral_token.env')
subprocess.run(['tar', '-czf', '{REMOTE_WORK}/stage1a_final.tgz', '-C', '{REMOTE_WORK}/out', 'phase1_tabpfn35_ablation.json'], check=True)
subprocess.run(['tar', '-czf', '{REMOTE_WORK}/stage1c_bundles.tgz', '-C', '{REMOTE_WORK}/out', 'stage1c_bundles'], check=True)
print('ALL_PACKED_OK', flush=True)
"""
            _colab_exec(run_cmd, timeout=0)

            res_tgz = Path(td) / "stage1a_final.tgz"
            bun_tgz = Path(td) / "stage1c_bundles.tgz"
            print("[drive1a-fin] Downloading phase1_tabpfn35_ablation.json & stage1c_bundles.tgz...", flush=True)
            _run(["colab", "download", "-s", SESSION, f"{REMOTE_WORK}/stage1a_final.tgz", str(res_tgz)], check=True)
            _run(["colab", "download", "-s", SESSION, f"{REMOTE_WORK}/stage1c_bundles.tgz", str(bun_tgz)], check=True)

            LOCAL_OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            LOCAL_BUNDLES_DIR.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(res_tgz, "r:gz") as tf:
                tf.extractall(LOCAL_OUT_JSON.parent)
            with tarfile.open(bun_tgz, "r:gz") as tf:
                tf.extractall(LOCAL_BUNDLES_DIR.parent)
            print(f"[drive1a-fin] SUCCESS -> {LOCAL_OUT_JSON} & {LOCAL_BUNDLES_DIR}", flush=True)
        finally:
            print(f"[drive1a-fin] Terminating Colab session '{SESSION}'...", flush=True)
            try:
                _colab_exec(f"import os; os.path.exists('{REMOTE_WORK}/ephemeral_token.env') and os.remove('{REMOTE_WORK}/ephemeral_token.env')", timeout=30, capture=True)
            except Exception:
                pass
            subprocess.run(["colab", "stop", "-s", SESSION], capture_output=True)
            print(_run(["colab", "sessions"], check=False).stdout.strip(), flush=True)


if __name__ == "__main__":
    main()
