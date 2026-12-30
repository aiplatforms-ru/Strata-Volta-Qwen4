"""Wrap only the Qwen Gyro grouped-expert symbol. Reuse Ninja's generated link flags."""
import shlex
import subprocess as sp
import sys
from pathlib import Path

engine, build, output = map(Path, sys.argv[1:])
wrapper = Path(__file__).resolve().parents[1] / "kernels/qwen/fast.cu"
table = sp.check_output(["nm", str(build / "libstrata_kernels.a")], text=True)
symbols = [s.split()[-1] for s in table.splitlines() if " T " in s and "native_expert_groupedE" in s]
if len(symbols) != 1:
    raise SystemExit("Unexpected Strata ABI. Check the pinned AgentionAI revision.")
sym = symbols[0]
obj = build / "fast.o"
sp.run(["nvcc", '-DEXP_SYMBOL="' + sym + '"', "-std=c++20", "-O3", "-arch=sm_70", "-lineinfo",
        *["-I" + str(p) for p in (engine / "include", engine / "src/kernels/cuda",
                                   engine / "third_party/ggml", build / "strata_geometry")],
        "-c", wrapper, "-o", obj], check=True)
commands = sp.check_output(["ninja", "-t", "commands", "strata"], cwd=build, text=True)
link = shlex.split(commands.splitlines()[-1].split("&&")[1])
i = link.index("-o")
assert link[i+1] == "strata"
link[i+1] = str(output)
link[i:i] = ["-Wl,--wrap=" + sym, str(obj)]
sp.run(link, cwd=build, check=True)
