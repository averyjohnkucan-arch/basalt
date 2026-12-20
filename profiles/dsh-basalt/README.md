# Basalt profiles for DeepSeek Harness

Saved on 2026-12-19 from a single-GPU Blackwell laptop with 24 GiB VRAM, eight performance cores and sixteen efficiency cores. This set contains all eleven saved entries, in picker order. It is an optional export. Installing the plugin leaves existing profiles in place.

The [provider](https://github.com/averyjohnkucan-arch/dsh-basalt) used the [1214.4 engine](https://github.com/averyjohnkucan-arch/basalt/commit/3376af476d55ee7916015ff5a85d656ebbd6dc5e). The Basalt repository also carries the newer 0.10.0 development source. The picker names retain the recorded speed labels. They can vary with power limits, context and concurrent activity.

## Import one profile

Use the provider revision containing this export. Earlier versions can ignore CPU placement and engine options. Save one JSON file from the table. In **DSH → Basalt → Import config**, select the file and the folder containing its weights. Choose **Find files and import profile**. The importer checks file sizes and full-file MD5 values and assigns a fresh ID. Both parts of the native 1214 pack must stay together. No weights, runtime binaries, chat data, credentials or cache contents are in this directory.

| Profile | Context | KV | Active slots | Config |
| --- | ---: | --- | ---: | --- |
| DeepSeek 1214 IQ1_M · 96 GiB | 1,048,576 | FP8 | 4 | [Import](portable/deepseek-1214-iq1-m-96g.json) |
| DeepSeek 1214 IQ1_M · 64 GiB | 1,048,576 | FP8 | 4 | [Import](portable/deepseek-1214-iq1-m-64g.json) |
| DeepSeek 1214 IQ1_M · 48 GiB | 1,048,576 | FP8 | 4 | [Import](portable/deepseek-1214-iq1-m-48g.json) |
| DeepSeek 1214 IQ1_M · 32 GiB | 1,048,576 | FP8 | 4 | [Import](portable/deepseek-1214-iq1-m-32g.json) |
| DeepSeek 1214 IQ1_M · 80 GiB | 1,048,576 | FP8 | 4 | [Import](portable/deepseek-1214-iq1-m-80g.json) |
| DeepSeek 1214 Full · 96 GiB | 1,048,576 | FP8 | 1 | [Import](portable/deepseek-1214-full-96g.json) |
| DeepSeek 1214 Full · 80 GiB | 1,048,576 | FP8 | 1 | [Import](portable/deepseek-1214-full-80g.json) |
| Qwen 3.8 Flash Next · GPTQ | 262,144 | INT8 | Default | [Import](portable/qwen38-flash-next-int8.json) |
| Qwen 3.8 Flash Next · Hybrid | 262,144 | FP16 | Default | [Import](portable/qwen38-flash-next-fp16.json) |
| NVIDIA Qwen4 35B A3B · NVFP4 | 1,048,576 | NVFP4 | 1 | [Import](portable/qwen4-35b-a3b-nvidia.json) |
| Basalt Qwen4 35B A3B · NVFP4 | 1,048,576 | NVFP4 | 1 | [Import](portable/qwen4-35b-a3b-basalt.json) |

## What the engine receives

[Engine settings](engine-settings.json) records the resolved options, CPU mask, per-model KV environment setting and vector asset identity. This file is a reference. DSH supplies the port, authentication and runtime paths when starting the server.

- DeepSeek uses DSpark K5 with a six-token verification window, dynamic vision and 16 workers. Quantized entries share a dynamic 2 GiB KV ceiling across four slots. Full entries run singly. The model IDs retain their historical 18w suffix for compatibility.
- The two Qwen4 entries use NVFP4 KV, DFlash2 K7 and dynamic vision. Flash Next inherits its preset defaults, including its eight-token window and 14 workers. Its saved vision setting is off.
- Fixed placement maps the host to CPU 0 and workers to CPUs 8–23. On a different topology, remove both the CPU set and its hybrid placement field before import or adjust them for that host. Worker counts and RAM budgets can also be constrained by the host.
- The engine uses the plugin's bundled direction files. Their presence in a launch configuration does not select a reasoning mode. This export leaves OS power and charging policies alone.

## Restore the picker with its original IDs

[profiles.json](profiles.json) retains the eleven saved entries, both shard paths and their IDs. [settings.json](settings.json) retains the provider defaults, CPU reservation and preset versions. The files use path markers so they can be staged for a different installation. The launch reference also uses `@ASSETS@` for the plugin assets and `@STATE@` for the provider data directory.

Run the following from this directory. Supply the model root, the directory containing the prepared engine, the Python executable and a new staging directory. Use the same relative pack layout or use individual imports to locate moved files.

```sh
python3 - /path/to/models /path/to/runtime /path/to/python /path/to/new-staging-folder <<'PY'
import json, sys
from pathlib import Path
models, runtime, python, out = map(lambda x: Path(x).expanduser().absolute(), sys.argv[1:])
roots = {"@MODELS@": models, "@RUNTIME@": runtime, "@PYTHON@": python}
def expand(obj):
    if isinstance(obj, dict):
        return {k: expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand(v) for v in obj]
    if isinstance(obj, str):
        base, _, tail = obj.partition("/")
        if base in roots:
            return str(roots[base] / tail)
    return obj
files = {n: expand(json.loads(Path(n).read_text())) for n in ("profiles.json", "settings.json")}
for profile in files["profiles.json"]:
    model = profile["model"]
    for part in model.get("parts", [model]):
        path = Path(part["path"])
        if path.stat().st_size != part["size"]:
            raise SystemExit(f"Unexpected pack size for {path}")
out.mkdir(mode=0o700)
for name, contents in files.items():
    (out / name).write_text(json.dumps(contents, indent=2, ensure_ascii=False) + "\n")
PY
```

Compare the staged files with the target provider data directory. The staging check tests sizes only. The individual importer verifies file hashes. To replace the entire list, stop the target harness, back up its data directory, copy both staged files into it, then start the harness. No other provider data needs to be replaced.
