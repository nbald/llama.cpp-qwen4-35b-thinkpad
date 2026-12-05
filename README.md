# llama.cpp-qwen4-35b-thinkpad

Run **`Qwen/Qwen4-35B-A3B`** (`56.4B` total parameters including the `20.5B` per-layer N-gram / PLE table) **100% on an Intel Meteor Lake laptop iGPU (`Xe-LPG`, Mesa Vulkan 1.4)** with **`< 500 MiB` host RAM RSS** and **`1.69x–2.25x` faster sustained decode** than stock `llama.cpp` — no discrete GPU, no `sudo` kernel tweaks, and zero silent CPU fallbacks.

Built on top of upstream [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`df636cd`, `qwen4exp`) with 6 focused code commits covering Intel Meteor Lake Vulkan kernel optimization, hybrid `2P+8E` core affinity, bounded userspace PLE row caching (`--ple-cache-mib`), and multi-call recurrent rollback.

---

## Measured Results (ThinkPad X1 Carbon Gen 12)

**Test hardware:** Lenovo ThinkPad X1 Carbon Gen 12 — Intel Core Ultra 7 155U (`2P + 8E + 2LP-E`, AVX2 + AVX-VNNI, `performance` power profile), `32 GB` LPDDR5-6400 (`30.87 GiB` usable), Intel Meteor Lake `Xe-LPG` iGPU (`0x7d45`, 4 Xe-cores), Debian 13 Trixie, Mesa `25.0.7` ANV (Vulkan `1.4.305`).

### 1. End-to-End Speed: Stock `llama.cpp` vs. This Branch (`-ngl 999 -fa on --ple-cache-mib 256`)

| Quant (`unsloth/Qwen4-35B-A3B-GGUF`) | Benchmark | Stock `llama.cpp` | **This Branch** | Speedup | Footprint (`c=4096`) |
|---|---|---:|---:|---:|---|
| **`UD-IQ2_XXS`** *(recommended)* | `tg64` (`bs=1`, cool boost) | `6.87 tok/s` | **`9.60 tok/s`** | **`1.40x`** | `11.01 GiB` VRAM, **`465 MiB` RSS**, `23.40 GB` disk |
| **`UD-IQ2_XXS`** | `tg64` (`bs=1`, warm sustained) | `5.13 tok/s` | **`8.66 tok/s`** | **`1.69x`** | All `42/42` layers on `Vulkan0` |
| **`UD-IQ2_XXS`** | `tg128` (`bs=1`, sustained) | `3.64 tok/s` | **`7.15 tok/s`** | **`1.96x`** | Default `-ub 512`, 100% stable |
| **`UD-IQ2_XXS`** | `pp4` / `pp6 @ d128` *(batched verify)* | `10.26` / `11.68 tok/s` | **`13.12` / `16.41 tok/s`** | **`1.28x` / `1.40x`** | `305 ms` (`B=4`) / `366 ms` (`B=6`) |
| **`UD-IQ2_XXS`** | `pp128` / `pp512` *(prompt prefill)* | `13.34` / `38.25 tok/s` | **`18.17` / `38.55 tok/s`** | **`1.36x` / `1.01x`** | |
| **`UD-IQ2_XS`** *(max standalone quality)* | `tg64` (`bs=1`, `-ub 256`) | `2.80 tok/s` | **`6.13 tok/s`** | **`2.19x`** | `12.26 GiB` VRAM, **`494 MiB` RSS**, `24.47 GB` disk |
| **`UD-IQ2_XS`** | `tg128` (`bs=1`, sustained, `-ub 256`) | `2.81 tok/s` | **`6.33 tok/s`** | **`2.25x`** | Requires **`-ub 256`** on Mesa ANV |
| **`UD-IQ2_XS`** | `pp128` / `pp512` (`-ub 256`) | `9.54` / `18.00 tok/s` | **`11.59` / `17.52 tok/s`** | **`1.21x` / `0.97x`** | |
| **CPU-only `UD-IQ2_XXS`** (`-ngl 0`) | `pp64` / `tg32` | `9.82` / `3.78 tok/s` (`-t 2`) | **`13.06` / `4.29 tok/s`** (`-t 10`) | **`1.33x` / `1.14x`** | Auto `2P+8E` affinity (`-C 0xff5`) |

> **Why partial GPU+CPU hybrid offloading is slower on Intel UMA:** Splitting layers (`-ngl 32`: `0.75 tok/s`) or offloading a few MoE layers to CPU (`-ot`: `1.42 tok/s`) incurs heavy CPU↔Vulkan sync overhead on unified memory and is `3x–12x` slower than both full-GPU (`6.1–9.6 tok/s`) and pure 10-core CPU (`4.29 tok/s`). Always use `-ngl 999` with `--ple-cache-mib 256`.

### 2. Standalone 1-Node Quality (`Qwen4-35B-A3B`, Shared `11.52 GB` `IQ4_NL` Engram)

Evaluated on a frozen 172-prompt verifiable suite (64 GSM8K, 100 ARC-Challenge MC & Gen, 8 French Math+Code, greedy decoding, zero loops across all runs):

| Quant | Core Size (+ `11.52 GB` Engram) | GSM8K (64) | ARC-MC (100) | ARC-Gen (100) | French Math+Code | Loops (172) | ThinkPad Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| *FP16 reference* | *~70.1 GB* | *56/64 (87.5%)* | *92%* | *86%* | *6/8* | *0* | *Baseline* |
| **`UD-IQ2_XXS`** | **`11.88 GB`** (`23.40 GB` tot.) | **`61/64 (95.3%)`** | **`96%`** | **`89%`** | `5/8` (`4/4` Code) | **`0`** | **Best overall (fastest + stable `-ub 512`)** |
| **`UD-IQ2_XS`** | **`12.95 GB`** (`24.47 GB` tot.) | **`61/64 (95.3%)`** | **`95%`** | **`92%`** | `5/8` (`4/4` Code) | **`0`** | **Best standalone quality (use `-ub 256`)** |
| `UD-Q2_K_XL` | `16.16 GB` (`27.68 GB` tot.) | `60/64 (93.8%)` | `94%` | `80%` | `6/8` | `0` | *Not recommended (too big for iGPU; `Q5_K` shared expert)* |
| `UD-Q4_K_M` | `23.66 GB` (`35.18 GB` tot.) | `61/64 (95.3%)` | `90%` | `90%` | `6/8` | `0` | *Server / 24–32 GB GPU reference* |

### 3. `PleRowCache` (`--ple-cache-mib`) Memory Savings

Stock `llama.cpp` `mmap`s the entire `11.52 GB` `per_layer_token_embd` table into the OS page cache, ballooning host RSS to `9.5 GiB` and starving the iGPU Vulkan heap on 32 GB laptops. `--ple-cache-mib 256` replaces that `mmap` with a **bit-exact** (`0` mismatches across all `248,320` float32 logits) bounded 8-way LRU `pread()` cache:

| `--ple-cache-mib` | `per_layer_token_embd` `mmap` | Peak Host RSS (`UD-IQ2_XXS`) | Free Vulkan Budget (`32 GB` Laptop) | Full-GPU Fit (`42/42` layers) |
|---:|---:|---:|---:|---|
| `0` *(stock `mmap`)* | `10,986.57 MiB` | `9,525.4 MiB` | Tight / swaps under desktop load | Risk of spill |
| **`256`** *(recommended)* | **`0.00 MiB`** | **`465.4 MiB` (`20.5x` smaller)** | **`13.89 GiB` free** | **100% fit (`UD-IQ2_XXS` & `UD-IQ2_XS`)** |
| `512` | `0.00 MiB` | `724.1 MiB` (`13.2x` smaller) | `~13.6 GiB` free | **100% fit** |

### 4. What Changed Under the Hood (6 Code Commits Above Upstream `df636cd`)

1. **4-byte aligned `u32` MMVQ loads for `Q6_K`, `Q8_0`, and `IQ2`/`IQ3` (`fbf15ec92`):** Profiling with `GGML_VK_PERF_LOGGER=1` showed Mesa ANV emitting uncoalesced scalar 16-bit LSC loads on 2-byte-aligned structs (`210 B` `Q6_K`, `34 B` `Q8_0`, `66–98 B` `IQ2`/`IQ3`), throttling `Q6_K` to `12.9 GB/s`. Parity-branched `data_a_u32[]` loads sped up **`Q6_K` by `2.81x–4.03x` (`54.7 GB/s`)**, **`Q8_0` up to `2.68x`**, and **all 120 MoE `IQ2`/`IQ3` tensors by `2.32x` (`52.5 -> 22.6 ms/tok`)**.
2. **DP4a `q8_1` Vulkan MMVQ kernels for `IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS` & Meteor Lake tuning (`c9708fac4`):** Adds `dotPacked4x8EXT` + branchless `iq_apply_sign4` + direct-L1 MMVQ shaders (`2.3x–4.6x` faster on `IQ2`/`IQ3`), explicit Meteor Lake / Arrow Lake `shader_core_count`, and fixes the `mul_mat_vec_id` `n=1` dispatch bug (`IQ4_XS` `2.36x` faster at `B=4`). *(Note: Mesa ANV's emulated `coopmat1` regressed prefill `3.8x–17x` and was intentionally left disabled.)*
3. **Intel hybrid `2P+8E` physical core affinity (`053941bc2`):** Auto-detects L3-sharing physical cores (`-t 10 -C 0xff5` on Core Ultra 7 155U instead of upstream's `-t 2`, skipping P-core SMT siblings and L3-less LP-E cores; opt-out via `LLAMA_NO_HYBRID_AFFINITY=1`).
4. **Bounded 8-way LRU `PleRowCache` (`1f2276495`):** `--ple-cache-mib <N>` (or `LLAMA_PLE_CACHE_MIB=<N>`) with `0`-bit logit diff vs `mmap` and `20.5x` RSS reduction.
5. **Unquantized `qwen4exp` control tensors (`b350e3634`):** Keeps `hc_`, `ssm_beta`, `ssm_alpha`, and `ple_conv1d` unquantized (upstream PR `#33685`).
6. **Multi-call recurrent rollback fix (`4ae37aebf`):** Fixes single-use `cell.rs_max = 0` in `llama_memory_recurrent` for multi-step speculative verification (`0.00000000` max logit diff on Qwen4).

---

## Step-by-Step Tutorial (Linux / ThinkPad Meteor Lake)

### 1. Prerequisites

On **Debian 13 (Trixie)** or **Ubuntu 24.04+** with an Intel Meteor Lake / Arrow Lake / Lunar Lake iGPU:

```bash
sudo apt update
sudo apt install -y git cmake ninja-build g++ pkg-config \
    libvulkan-dev glslc mesa-vulkan-drivers vulkan-tools
```

Verify that Mesa Vulkan sees your Intel iGPU and switch to the `performance` power profile (strongly recommended for sustained clocks):

```bash
vulkaninfo --summary | grep -E "deviceName|driverInfo|apiVersion"
# Expected: Intel(R) Graphics (MTL), Mesa 25.0+ (ANV), Vulkan 1.4+

powerprofilesctl set performance   # optional, avoids 15W balanced throttling
```

*(Need `>= 26 GB` free disk space for `UD-IQ2_XXS` and `>= 14 GB` available RAM.)*

### 2. Clone and Build

```bash
git clone https://github.com/nbald/llama.cpp-qwen4-35b-thinkpad.git
cd llama.cpp-qwen4-35b-thinkpad

cmake -B build-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_VULKAN=ON \
    -DGGML_NATIVE=OFF \
    -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON \
    -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX_VNNI=ON \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=OFF

cmake --build build-vulkan --target llama-cli llama-server llama-bench -j"$(nproc)"
```

*(If building directly on a non-Intel-VNNI x86 CPU, replace the ISA flags with `-DGGML_NATIVE=ON`.)*

### 3. Download `Qwen4-35B-A3B` GGUF (`UD-IQ2_XXS` or `UD-IQ2_XS`)

Every Unsloth quant consists of **two files**: Shard 1 (the `35B` core model) and Shard 2 (the shared `11.52 GB` `IQ4_NL` engram / PLE table). Both files must sit in the same directory so `llama.cpp` automatically loads the split.

**Option A — `UD-IQ2_XXS` (`23.40 GB` total — recommended for speed & stability):**

```bash
mkdir -p ~/qwen4-models/UD-IQ2_XXS && cd ~/qwen4-models/UD-IQ2_XXS

# Shard 1: 35B core model (11.88 GB)
curl -L -C - -O https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf

# Shard 2: shared 20.5B IQ4_NL N-gram engram table (11.52 GB)
curl -L -C - -O https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf
```

**Option B — `UD-IQ2_XS` (`24.47 GB` total — highest standalone quality, `92%` ARC-Gen):**

```bash
mkdir -p ~/qwen4-models/UD-IQ2_XS && cd ~/qwen4-models/UD-IQ2_XS

curl -L -C - -O https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
curl -L -C - -O https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf
```

*(Tip: if you download both quants, Shard 2 is byte-identical across all Unsloth quants — you can store it once and symlink `-00002-of-00002.gguf` to save `11.52 GB`.)*

### 4. Run Interactive Chat (`llama-cli`) or OpenAI-Compatible Server (`llama-server`)

**With `UD-IQ2_XXS` (recommended):**

```bash
# Interactive CLI
./build-vulkan/bin/llama-cli \
    -m ~/qwen4-models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
    -ngl 999 -fa on -c 8192 --ple-cache-mib 256

# Local Web UI + OpenAI API server on http://127.0.0.1:8080
./build-vulkan/bin/llama-server \
    -m ~/qwen4-models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
    -ngl 999 -fa on -c 8192 --ple-cache-mib 256 --host 127.0.0.1 --port 8080
```

**With `UD-IQ2_XS` (pass `-ub 256` to avoid Mesa ANV `ErrorDeviceLost` on long prefills):**

```bash
./build-vulkan/bin/llama-cli \
    -m ~/qwen4-models/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
    -ngl 999 -fa on -c 4096 -ub 256 --ple-cache-mib 256
```

**Verify throughput with `llama-bench`:**

```bash
LLAMA_PLE_CACHE_MIB=256 ./build-vulkan/bin/llama-bench \
    -m ~/qwen4-models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
    -ngl 999 -fa 1 -p 128,512 -n 64,128 -r 3
```

### 5. Troubleshooting & Tips

- **Low Vulkan free memory / heavy browser open:** Close RAM-heavy apps or keep `--ple-cache-mib 256` (which saves `~9 GiB` of OS page cache). If you want `18–24 GiB` of Vulkan heap on a 32 GB Linux laptop (e.g., for larger context or `Q3` quants), you can optionally switch Meteor Lake to the `xe` kernel driver and raise `ttm.pages_limit=6291456` (`24 GiB`) in `/etc/default/grub` (`GRUB_CMDLINE_LINUX_DEFAULT`).
- **Disabling auto `2P+8E` hybrid CPU pinning:** Export `LLAMA_NO_HYBRID_AFFINITY=1` or pass `-t` / `-C` explicitly.
- **CPU-only fallback (no Vulkan):** Prefix any command with `GGML_VK_VISIBLE_DEVICES=` and `-ngl 0` (`~4.3 tok/s` on Core Ultra 7 155U).

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
