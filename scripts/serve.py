#!/usr/bin/env python3
"""Build a local-only Strata API config from explicit user assets."""
import argparse
import json
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
work = Path(os.environ.get("WORK", root / "work")).resolve()
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("profile", choices=["gsq", "gyro"])
p.add_argument("--model", type=Path, required=True)
p.add_argument("--tokenizer", type=Path, required=True)
p.add_argument("--draft", type=Path, required=True)
p.add_argument("--vision", type=Path)
p.add_argument("--expert-profile", type=Path)
p.add_argument("--port", type=int, default=8010)
p.add_argument("--check", action="store_true", help="Validate paths and API argument routing without starting a model")
p.add_argument("--pack", type=Path, required=True)
p.add_argument("--engram", type=Path, required=True)
p.add_argument("--draft-vocab", type=Path)
p.add_argument("--dual", action="store_true", help="Use temperature 1 for thinking and 0.6 for answers and tools")
p.add_argument("--reserve", type=int, help="VRAM headroom in MiB")
terminal = work / "src/qwen-api/terminal"
name = "qwen4-volta"
def executable(profile):
    return "qwen-" + profile

a = p.parse_args()
gyro = a.profile == "gyro"
os.umask(0o077)
if not 1024 <= a.port <= 65535:
    p.error("Choose a user TCP port")
def asset(path, directory=False):
    if path is None or not (path.is_dir() if directory else path.is_file()):
        p.error(f"Missing {'directory' if directory else 'file'}: {path}")
    return str(path.absolute())

model = asset(a.model)
tokenizer = asset(a.tokenizer, True)
for part in ("tokenizer.json", "vocab.json", "merges.txt"):
    asset(a.tokenizer / part)
engine = asset(work / "bin" / executable(a.profile))
if not os.access(engine, os.X_OK):
    p.error("Engine needs execute permission")
env = os.environ.copy()
env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
           STRATA_DATA_DIR=str(work / "state"), XDG_CACHE_HOME=str(work / "cache"),
           XDG_CONFIG_HOME=str(work / "config"), XDG_DATA_HOME=str(work / "data"),
           CUDA_CACHE_PATH=str(work / "cache/cuda"))
cuda = Path(env.get("CUDA_HOME", "/usr/local/cuda-12.9"))
env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(cuda / "lib64"), env.get("LD_LIBRARY_PATH")]))
run = work / "run" / f"{a.profile}-{a.port}"
run.mkdir(exist_ok=True, parents=True)
config = dict(exe=engine, cwd=str(run), log=str(run / "engine.log"), tokenizer=tokenizer,
              model_name=name, host="127.0.0.1", port=a.port, open_browser=False, reasoning_effort="high")
module = "serve.server"
sys.path.insert(0, str(terminal))
reserve = a.reserve if a.reserve is not None else (256 if a.dual and not gyro else 64)
if reserve < 0:
    p.error("--reserve must be non-negative")
args = ["--pack", asset(a.pack, True), "--native", model, "--native-dense-gguf", model,
        "--ple-gguf", asset(a.engram), "--ple-io", "ram",
        "--expert-cache", "auto", "--prefill", "auto:32768", "--max-context", "400000",
        "--kv", "int8", "--kv-resident", "32768", "--vram-reserve-mib", str(reserve),
        "--mtp", asset(a.draft, True), "--spec", "4", "--spec-min-p", "0.5", "--suffix-draft", "0"]
if a.expert_profile:
    args.extend(["--expert-profile", asset(a.expert_profile)])
if a.draft_vocab:
    args.extend(["--mtp-draft-vocab", asset(a.draft_vocab)])
if a.vision:
    args.append("--vision")
    config["vision"] = dict(exe=asset(work / "bin/strata-vision"), model=model,
                            mmproj=asset(a.vision), gpu=False, threads=10, max_tokens=300)
if a.dual:
    module = "serve.server_dual"
    config["thinking_temperature"] = 1.0
config.update(drafting="mtp", fit_max_tokens=False, lib_dirs=[str(cuda / "lib64")],
              env={"STRATA_NO_ARENA_THP": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                   "CUDA_CACHE_PATH": env["CUDA_CACHE_PATH"]},
              sampling=dict(temperature=0.6 if a.dual else 1.0, top_p=0.95, top_k=20,
                            min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0, frequency_penalty=0.0))
extra = ["--tokenizer", tokenizer, "--gpu", "0", "--parallel", "1", "--strict-model"]
config["args"] = args
if a.check:
    import importlib.util
    if importlib.util.find_spec(module) is None:
        p.error("Run prepare.py first")
    print("Validated", executable(a.profile), module, "on loopback", a.port)
    sys.exit(0)
for key in ("STRATA_DATA_DIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "CUDA_CACHE_PATH"):
    Path(env[key]).mkdir(exist_ok=True, parents=True)
cfg = run / "config.json"
cfg.write_text(json.dumps(config, indent=2))
os.chdir(terminal)
os.execve(sys.executable, [sys.executable, "-B", "-m", module, "--engine", "strata",
           "--config", str(cfg), "--host", "127.0.0.1", "--port", str(a.port),
           "--no-api-key", *extra], env)
