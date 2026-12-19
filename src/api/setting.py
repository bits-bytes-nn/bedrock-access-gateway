import os


def _env_flag(name: str, default: bool) -> bool:
    """Read a boolean environment variable, refusing values that are neither true nor false."""
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise RuntimeError(f"{name} must be true or false, got {value!r}")


def _env_positive_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    try:
        number = int(value)
    except ValueError:
        raise RuntimeError(f"{name} must be a positive integer, got {value!r}") from None
    if number <= 0:
        raise RuntimeError(f"{name} must be a positive integer, got {value!r}")
    return number


def _env_namespace(name: str, default: str) -> str:
    """Read a CloudWatch metric namespace, refusing one that CloudWatch would drop.

    EMF publishes nothing for a namespace that is not 1 to 255 printable ASCII characters,
    and "AWS/" is reserved for AWS services, so a typo fails at startup instead.
    """
    value = (os.environ.get(name) or "").strip() or default
    if len(value) > 255 or not all(" " <= char <= "~" for char in value) or value.startswith("AWS/"):
        raise RuntimeError(f"{name} must be a CloudWatch namespace (printable ASCII, not AWS/), got {value!r}")
    return value


def _env_list(name: str, default: str, required: bool = False) -> list[str]:
    """Read a comma-separated environment variable, dropping empty items; a required one needs an item."""
    items = [item.strip() for item in os.environ.get(name, default).split(",") if item.strip()]
    if required and not items:
        raise RuntimeError(f"{name} must name at least one item")
    return items


def _env_tag(name: str) -> tuple[str, str] | None:
    """Read a "key=value" cost allocation tag, or None when unset."""
    value = (os.environ.get(name) or "").strip()
    if not value:
        return None
    key, separator, tag_value = value.partition("=")
    if not separator or not key.strip():
        raise RuntimeError(f"{name} must be key=value, got {value!r}")
    return key.strip(), tag_value.strip()


API_ROUTE_PREFIX = os.environ.get("API_ROUTE_PREFIX", "/api/v1")

TITLE = "Amazon Bedrock Proxy APIs"
SUMMARY = "OpenAI-Compatible RESTful APIs for Amazon Bedrock"
VERSION = "0.1.0"
DESCRIPTION = """
Use OpenAI-Compatible RESTful APIs for Amazon Bedrock models.
"""

DEBUG = _env_flag("DEBUG", False)
# The API key: from a Secrets Manager secret (JSON with an "api_key" field) or, for local
# runs, from API_KEY itself. See api/auth.py.
API_KEY_SECRET_ARN = os.environ.get("API_KEY_SECRET_ARN") or None
API_KEY = os.environ.get("API_KEY") or None
# Comma-separated origins allowed by CORS, or "*".
ALLOWED_ORIGINS = _env_list("ALLOWED_ORIGINS", "*")
AWS_REGION = os.environ.get("AWS_REGION", "us-west-2")
ENABLE_CROSS_REGION_INFERENCE = _env_flag("ENABLE_CROSS_REGION_INFERENCE", True)
ENABLE_APPLICATION_INFERENCE_PROFILES = _env_flag("ENABLE_APPLICATION_INFERENCE_PROFILES", True)
ENABLE_PROMPT_CACHING = _env_flag("ENABLE_PROMPT_CACHING", False)
# How long a cache point keeps the prefix: "5m" (Bedrock's default) or "1h", which costs more
# to write and pays off when a conversation pauses for more than five minutes. Models without
# the one-hour TTL always get the default.
PROMPT_CACHE_TTL = os.environ.get("PROMPT_CACHE_TTL", "5m").strip() or "5m"
if PROMPT_CACHE_TTL not in {"5m", "1h"}:
    raise RuntimeError(f"PROMPT_CACHE_TTL must be 5m or 1h, got {PROMPT_CACHE_TTL!r}")

# Multimodal image inputs may reference a remote URL that the gateway fetches on
# behalf of the caller. See api/image_url.py for the checks applied to that URL.
ENABLE_IMAGE_URL_FETCH = _env_flag("ENABLE_IMAGE_URL_FETCH", True)
# Optional comma-separated allowlist of hosts an image url may point at.
# Empty means any host that resolves to a globally routable address is allowed.
IMAGE_URL_ALLOWED_HOSTS = frozenset(
    host.strip().lower() for host in os.environ.get("IMAGE_URL_ALLOWED_HOSTS", "").split(",") if host.strip()
)
IMAGE_URL_MAX_SIZE_MB = _env_positive_int("IMAGE_URL_MAX_SIZE_MB", 10)

# One CloudWatch embedded metric format (EMF) line per completion and embeddings call, on
# stdout, with its token counts by model and in total (see api/metrics.py). Lambda sends
# stdout to CloudWatch Logs, which turns the lines into metrics without an API call.
ENABLE_TOKEN_METRICS = _env_flag("ENABLE_TOKEN_METRICS", False)
TOKEN_METRICS_NAMESPACE = _env_namespace("TOKEN_METRICS_NAMESPACE", "BedrockAccessGateway")

# GET /billing/bedrock (api/routers/billing.py): the Cost Explorer services counted as Bedrock,
# and the cost allocation tag ("key=value") on the gateway's role that separates its share.
BILLING_SERVICES = _env_list("BILLING_SERVICES", "Amazon Bedrock Service,Amazon Bedrock", required=True)
BILLING_TAG = _env_tag("BILLING_TAG")
