# Strata Volta | Qwen4-35B-A3B

[Русский](README.ru.md) · [Measurements](#bench) · [MIT](LICENSE)

Run Qwen4-35B-A3B on a single 16 GiB Tesla V100. The two builds share a local OpenAI-compatible API, a 400,000-token limit, INT8 KV with 32,768 positions resident on the GPU, and four-token MTP speculation.

| Weights | Executable | Profile |
|---|---|---|
| GSQ-RCO IQ3_XXS | `qwen-gsq` | 40-layer trunk, separate Engram table. SC117 uses `--dual` |
| Gyro-L Fast | `qwen-gyro` | TQP6/TQP7 grouped CUDA experts, fused SwiGLU, Hadamard transform and activation quantization. Gyro Abliterated uses `--dual` |

This is an independent source distribution from AI Platforms. The scripts fetch specific Strata commits, apply the included patches and build on your host. Obtain compatible model files separately under their own licenses.

## Build on Linux

Reference system - Ubuntu 24.04 x86_64, GCC 13, CMake 3.28, Python 3.12, CUDA Toolkit 12.9 (sm_70), Tesla V100-SXM2 16 GiB, Xeon E5-2673 v3 (AVX2, 12C/24T), 64 GiB RAM.

Install the NVIDIA driver and CUDA toolkit first. Use a fresh checkout with no spaces in the path.

```bash
sudo apt install git build-essential cmake ninja-build binutils python3-venv
git clone https://github.com/aiplatforms-ru/Strata-Volta-Qwen4.git
cd Strata-Volta-Qwen4
export CUDA_HOME=/usr/local/cuda-12.9
python3 scripts/prepare.py
JOBS=4 bash scripts/build.sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r work/src/qwen-api/terminal/requirements.txt
bash scripts/verify.sh
```

For a single variant, pass `qwen-gsq` or `qwen-gyro` to both prepare.py and build.sh. Pass the corresponding executable name to verify.sh. After changing patches use a new absolute `WORK` for every command and adjust the requirements path. If you have local clones named after the keys in revisions.json, use `python scripts/prepare.py --offline /path/to/clones`.

## Model files and local API

Use a Strata-compatible pack directory with the matching tokenizer in `pack/tokenizer` (vocabulary, merges, tokenizer metadata, token types and chat template). Supply the Q8_0 Engram table separately. The draft path is a runtime directory. Convert a matching Q8_0 MTP sidecar with the pinned utility below. For an unsplit source check the layout with `tools/qwen4_intake.py` before using `tools/qwen4_split_gguf.py`. Skip conversion for ready-made trunk40 or noPLE files.

```bash
A="$PWD/models"
python work/src/qwen-api/terminal/tools/mtp_qwen4_rt.py \
  --gguf "$A/mtp-Qwen4-35B-A3B-Q8_0.gguf" --out "$A/mtp/rt"
ulimit -l
```

For locked Engram pages check the process memlock limit in KiB. Reference settings were 8388608 for GSQ and 25165824 for Gyro.

Replace example paths with your files. Run one command with `--check` to validate paths and frontend selection, then remove that flag to start. Omit `--vision` and its path for text only.

```bash
A="$PWD/models"
python scripts/serve.py gsq --check \
  --model "$A/qwen4-gsq-rco-iq3-xxs-trunk40.gguf" \
  --pack "$A/pack" --tokenizer "$A/pack/tokenizer" \
  --engram "$A/engram-Q8_0.gguf" --draft "$A/mtp/rt" \
  --vision "$A/mmproj-Qwen4-35B-A3B-BF16.gguf"

python scripts/serve.py gyro --check \
  --model "$A/Qwen4-35B-A3B-Gyro-L-fast-noPLE.gguf" \
  --pack "$A/pack" --tokenizer "$A/pack/tokenizer" \
  --engram "$A/engram-Q8_0.gguf" --draft "$A/mtp/rt" \
  --draft-vocab "$A/draft_vocab.bin" --vision "$A/mmproj-F16.gguf"
```

The default temperature is 1.0, top_p 0.95 and top_k 20. With `--dual`, reasoning runs at 1.0 and answers and tools at 0.6. Use one GPU and one slot. The default reserve is 64 MiB or 256 MiB for GSQ with dual sampling. Override with `--reserve`. For the measured profile add `--expert-profile FILE` and use the matching 58,963-token Gyro draft vocabulary. Without a custom vocabulary the runtime uses its own defaults. The Vision helper runs on 10 CPU threads.

The API listens on loopback without authentication. Keep the port local. Stop with Ctrl+C before switching profiles. Logs and generated configuration stay under `work/run/`.

```bash
curl -fsS http://127.0.0.1:8010/v1/models
curl -fsS http://127.0.0.1:8010/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-volta","messages":[{"role":"user","content":"Write a Python gcd function."}],"max_tokens":512}'
```

## Frontend tests without model weights

Run from the repository root with the virtual environment active. 26 message and tool formatting tests passed.

```bash
(cd work/src/qwen-api/terminal && python -B -m unittest serve.test_frontend)
```

<a id="bench"></a>
## Reference results

High reasoning, tokens/s. One warm-up, three different prompts per category, seed 44 and a 1,152-token cap per answer. Category scores are medians. The six-task result uses total decoded tokens divided by total decode time. With reasoning off (seed 42, limit 512) the six-task scores were 172.4 and 154.8 tokens/s. These are generation tests on short prompts with the 400k limit configured. No claim is made for a full 400k prompt.

| Profile | Python | Algorithms | All 6 code tasks | Russian prose |
|---|---:|---:|---:|---:|
| GSQ-RCO IQ3_XXS | 182.6 | 143.8 | 161.7 | 118.2 |
| Gyro-L Fast | 161.2 | 138.9 | 147.2 | 113.4 |

24 December 2026. GSQ based on 0.1.93 and Gyro based on 0.1.92 with custom CUDA and draft vocabulary. Both used window 4, acceptance threshold 0.5, temperature 1 and 64 MiB reserve. Vocabulary and reserve changed together. Their separate effects were not measured.

These are historical tuning runs. Throughput varies with the prompt, memory bandwidth, PCIe link, cache state and MTP acceptance. The build check verifies library resolution, SM70 kernels and frontend imports. It does not measure throughput or validate weight compatibility.

## Source and attribution

- `qwen-gsq` - [Niko1221/Strata @ b931c30634](https://github.com/Niko1221/Strata/tree/b931c30634583e5db46bb8ef95433b13d588c249)
- `qwen-gyro` - [agentionai/Strata @ 2a67c490ba](https://github.com/agentionai/Strata/tree/2a67c490bad01335f871d61d08e96da17dee0757)
- `qwen-api` - [Niko1221/Strata @ ac85058cad](https://github.com/Niko1221/Strata/tree/ac85058cad203cbd5aa2ea726fe2156a162eb0ef)

Upstream copyright and license terms are preserved. See [LICENSE](LICENSE) and the notices in the downloaded source trees.
