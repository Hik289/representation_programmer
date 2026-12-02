"""Subject-model client configuration.

Endpoints and keys are read from environment variables only:
    OPENAI_BASE_URL   (optional; default: the official OpenAI endpoint)
    OPENAI_API_KEY    (required for OpenAI-compatible subjects)
    ANTHROPIC_API_KEY (Claude subjects; optional ANTHROPIC_BASE_URL)
configs/models.yaml (copy of configs/models.example.yaml) only names the model and retry settings.
"""
import os
import re


def model_error_summary(error):
    """Return a log-safe error type and HTTP status without the SDK message or body."""
    name = type(error).__name__
    status = getattr(error, "status_code", None)
    if isinstance(status, int) and 100 <= status <= 599:
        return f"{name}:HTTP {status}"
    return name


def load_models_yaml(path="configs/models.yaml"):
    """Minimal YAML reader (top-level sections with key: value pairs). Avoids a pyyaml dependency."""
    cfg, cur = {}, None
    if not os.path.exists(path):
        path = os.path.join(os.path.dirname(path) or ".", "models.example.yaml")
    with open(path) as f:
        for line in f:
            s = line.rstrip("\n")
            if not s.strip() or s.strip().startswith("#"):
                continue
            if not s.startswith(" ") and s.endswith(":"):
                cur = s[:-1].strip(); cfg[cur] = {}
                continue
            m = re.match(r"\s+([a-z_]+):\s*(.+)", s)
            if m and cur:
                k, v = m.group(1), m.group(2).strip()
                cfg[cur][k] = v.split("#")[0].strip().strip('"').strip("'")
    return cfg


def anthropic_kwargs(sub):
    """Keyword arguments for anthropic.Anthropic(...) built from the environment."""
    kw = {"api_key": os.environ.get("ANTHROPIC_API_KEY")}
    if os.environ.get("ANTHROPIC_BASE_URL"):
        kw["base_url"] = os.environ["ANTHROPIC_BASE_URL"]
    if not kw["api_key"]:
        raise SystemExit("ANTHROPIC_API_KEY is not set (see README, 'Model access').")
    return kw


def openai_kwargs(sub):
    """Keyword arguments for openai.OpenAI(...) built from the environment."""
    kw = {"api_key": os.environ.get("OPENAI_API_KEY")}
    if os.environ.get("OPENAI_BASE_URL"):
        kw["base_url"] = os.environ["OPENAI_BASE_URL"]
    if not kw["api_key"]:
        raise SystemExit("OPENAI_API_KEY is not set (see README, 'Model access').")
    return kw
