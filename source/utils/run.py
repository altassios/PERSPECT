"""Refuse to append to outputs from another configuration or input snapshot."""
import hashlib
import json
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

from perspect import config


# Settings that change model outputs. Delays, paths and reporting options are left out.
TRACKED = ("GEMINI_TEMPERATURE", "GEMINI_TOP_P", "JUDGE_", "BENCHMARK_LLM_", "SUMMARY_", "SBERT_",
           "TAG_TOKEN", "SEED")
# Options that only affect reports.
UNTRACKED_OPTIONS = {"limit", "output", "base_url", "matched", "generic", "count_only",
                     "report_only", "summarize_only"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_run(output, args, inputs, **settings):
    path = Path(str(output) + ".manifest.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {k: str(v) for k, v in vars(args).items()
               if k not in UNTRACKED_OPTIONS and k not in inputs}
    if getattr(args, "base_url", None):
        options["endpoint_digest"] = hashlib.sha256(args.base_url.encode()).hexdigest()
    versions = {}
    for name in ("transformers", "torch", "google-genai", "numpy", "openai", "sentence-transformers"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            pass
    spec = dict(options=options, settings=settings, versions=versions,
                files={k: digest(v) for k, v in inputs.items()},
                prompts={p.name: digest(p) for p in config.PROMPTS_DIR.glob("*.txt")},
                config={k: v for k, v in vars(config).items() if k.startswith(TRACKED)})
    encoded = json.dumps(spec, indent=2, sort_keys=True, default=str)
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise ValueError("Run settings changed. Choose a fresh output path.")
    elif Path(output).exists():
        raise ValueError("Existing output has no manifest. Choose a fresh output path.")
    else:
        path.write_text(encoded, encoding="utf-8")
