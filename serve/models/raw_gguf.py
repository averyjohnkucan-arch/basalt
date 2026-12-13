"""Direct GGUF model configuration for Qwen4."""
import hashlib
import json
import os
from pathlib import Path

from serve.engine.flags import flag_value


def raw_model_config(spec, engine_bin: str) -> dict:
    """Configure a split Qwen4 GGUF from the first shard's tokenizer and model metadata."""
    from gguf_reader import GGUFFile
    from serve.engine.modelfile import cache_root, sampling_defaults, with_conversation_dir

    # Keep the path of an imported link. The sibling shard and projector are resolved relative to it.
    path = Path(spec.path).absolute()
    kv = GGUFFile(path).metadata
    if kv.get("general.architecture") != "qwen4exp" or kv.get("qwen4exp.embedding_length") != 2048:
        raise ValueError("Expected the Qwen4-35B-A3B metadata shard")
    vocab = {token: i for i, token in enumerate(kv["tokenizer.ggml.tokens"])}
    info = path.stat()
    key = f"{path}:{info.st_size}:{info.st_mtime_ns}"
    cdir = cache_root() / hashlib.sha256(key.encode()).hexdigest()[:16]
    cdir.mkdir(parents=True, exist_ok=True)
    args = ["--model", str(path)] + with_conversation_dir(list(spec.engine_words), cdir)
    tokenizer = {"vocab.json": json.dumps(vocab, ensure_ascii=False).encode(),
                 "merges.txt": "\n".join(kv.get("tokenizer.ggml.merges", [])).encode(),
                 "token_type.json": json.dumps(kv["tokenizer.ggml.token_type"]).encode(),
                 "tokenizer.json": json.dumps({"pre": kv["tokenizer.ggml.pre"]}).encode(),
                 "chat_template.jinja": kv["tokenizer.chat_template"].encode()}
    config = {"engine_bin": os.path.abspath(engine_bin), "args": args, "arch": "qwen4exp", "chat_protocol": "qwen4",
              "model_name": spec.alias or "Qwen4-35B-A3B-UD-Q8_K_XL", "log": str(cdir / "engine.log"),
              "sampling": sampling_defaults({"gguf_kv": kv}), "tokenizer": tokenizer}
    if spec.vision:
        if spec.vision != "dynamic":
            raise ValueError("Qwen4 GGUF uses the in-engine encoder: --vision dynamic")
        projector = flag_value(args, "--mmproj") or str(path.parent.parent / "mmproj-F16.gguf")
        if not Path(projector).is_file():
            raise ValueError("Published mmproj file is missing: " + projector)
        if "--mmproj" not in args:
            args.extend(["--mmproj", projector])
        args.append("--vision")
        config["vision"] = {"mode": "dynamic", "gpu": True, "engine_bin": config["engine_bin"], "model": str(path)}
    return config
