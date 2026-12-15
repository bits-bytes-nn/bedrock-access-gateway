"""The models the gateway serves: Bedrock's foundation models and inference profiles in the Region.

Listed on first use rather than at startup: listing takes about a second of every cold start,
and a chat request needs it only for an image, an application inference profile, a disabled
profile type or a model name that Bedrock does not know. Bedrock itself rejects unknown ids.
"""

import logging
import threading
import time

import boto3
from botocore.config import Config
from fastapi import HTTPException

from api.setting import (
    AWS_REGION,
    ENABLE_APPLICATION_INFERENCE_PROFILES,
    ENABLE_CROSS_REGION_INFERENCE,
)

logger = logging.getLogger(__name__)

# Control-plane calls answer in well under a second; a stalled listing must not hold the
# lock below (and every request waiting on it) for as long as a model call may take.
bedrock_client = boto3.client(
    service_name="bedrock",
    region_name=AWS_REGION,
    config=Config(connect_timeout=5, read_timeout=15, retries={"max_attempts": 2, "mode": "standard"}),
)

# A model missing from the list triggers a refresh at most this often, so a model or
# profile enabled later (or a failed listing) recovers on its own.
REFRESH_INTERVAL_SECONDS = 60
# After a failed first listing, requests that need the list get a 503 for this long without
# listing again, so an outage does not queue every request behind the listing lock.
FAILED_LISTING_BACKOFF_SECONDS = 10
_failed_at = float("-inf")

# Model id, inference profile id or application inference profile ARN -> {"modalities": [...]}.
bedrock_model_list: dict[str, dict] = {}
# Inference profile id or ARN (system defined and application) -> foundation model id,
# so model rules apply to profiles without parsing their ids.
profile_models: dict[str, str] = {}
_refreshed_at = float("-inf")
_lock = threading.Lock()


def list_bedrock_models() -> tuple[dict[str, dict], dict[str, str]]:
    """List the text models the gateway serves and the foundation model of each profile.

    Combines on-demand foundation models with the system defined (cross-Region) and
    application inference profiles for them, each when enabled by its setting.
    """
    model_list = {}
    profiles = {}
    profile_types = []
    if ENABLE_CROSS_REGION_INFERENCE:
        profile_types.append(("SYSTEM_DEFINED", "inferenceProfileId"))
    if ENABLE_APPLICATION_INFERENCE_PROFILES:
        profile_types.append(("APPLICATION", "inferenceProfileArn"))
    paginator = bedrock_client.get_paginator("list_inference_profiles")
    for profile_type, id_key in profile_types:
        for page in paginator.paginate(maxResults=1000, typeEquals=profile_type):
            for profile in page["inferenceProfileSummaries"]:
                models = profile.get("models") or [{}]
                # Every model in a profile is the same model in a different Region.
                model_arn = models[0].get("modelArn", "")
                if profile.get(id_key) and model_arn:
                    profiles[profile[id_key]] = model_arn.split("/")[-1]

    # Only text output models; filters out image generation and similar models.
    response = bedrock_client.list_foundation_models(byOutputModality="TEXT")
    for model in response["modelSummaries"]:
        model_id = model["modelId"]
        # Streaming and lifecycle filter out rerank and retired models.
        if not model.get("responseStreamingSupported", True):
            continue
        if model.get("modelLifecycle", {}).get("status", "ACTIVE") not in ("ACTIVE", "LEGACY"):
            continue
        entry = {"modalities": model["inputModalities"]}
        if "ON_DEMAND" in model.get("inferenceTypesSupported", []):
            model_list[model_id] = entry
        for profile_id, profile_model in profiles.items():
            if profile_model == model_id:
                model_list[profile_id] = entry
    return model_list, profiles


def refresh(force: bool = False) -> bool:
    """Reload the list, at most once per interval unless forced. Returns whether it ran.

    A failed listing keeps the last good list. With none yet, it raises a 503, since an empty
    list would make every model look unsupported.
    """
    global bedrock_model_list, profile_models, _refreshed_at, _failed_at
    unavailable = HTTPException(status_code=503, detail="The model list is unavailable, try again")
    with _lock:
        if not force and time.monotonic() - _refreshed_at < REFRESH_INTERVAL_SECONDS:
            return False
        if not bedrock_model_list and time.monotonic() - _failed_at < FAILED_LISTING_BACKOFF_SECONDS:
            raise unavailable
        try:
            models, profiles = list_bedrock_models()
        except Exception as error:
            logger.error("Unable to list models: %s", error)
            if not bedrock_model_list:
                _failed_at = time.monotonic()
                raise unavailable from error
            # Retry after the interval rather than on every request.
            _refreshed_at = time.monotonic()
            return False
        # Swap in the new mappings in one step so readers never see a partial one.
        bedrock_model_list, profile_models = models, profiles
        _refreshed_at = time.monotonic()
        return True


def model_ids() -> list[str]:
    """The listed model ids, loading the list or refreshing it once it is older than the interval."""
    refresh()
    return list(bedrock_model_list)


def is_listed(model_id: str) -> bool:
    """Whether a model is listed, loading or refreshing the list (rate limited) when it is not."""
    if model_id in bedrock_model_list:
        return True
    if refresh():
        logger.info("Refreshed the model list after a request for %s", model_id)
    return model_id in bedrock_model_list


def modalities(model_id: str) -> list[str]:
    """The input modalities of a model; empty when it is not listed."""
    if not is_listed(model_id):
        return []
    # .get: a concurrent refresh may have swapped in a list without it.
    return bedrock_model_list.get(model_id, {}).get("modalities", [])


def foundation_model(model_id: str) -> str:
    """The foundation model id of an inference profile, loading the list for an application
    profile ARN (which, unlike a system defined profile id, does not contain it)."""
    if model_id not in profile_models and ":application-inference-profile/" in model_id:
        is_listed(model_id)
    return profile_models.get(model_id, model_id)


def resolve_name(name: str) -> str | None:
    """The listed id for a model name without its provider, such as gpt-5.5 for openai.gpt-5.5.

    A name may match the foundation model and several inference profiles. The global profile
    is preferred (it routes to the most Regions), then a geographic profile, then the
    foundation model; ids sort alphabetically within each. None when nothing matches, or when
    the name is already a listed id.
    """
    if is_listed(name):
        return None
    lowered = name.lower()
    candidates = []
    for model_id in bedrock_model_list:
        base = profile_models.get(model_id, model_id)
        if ":application-inference-profile/" in model_id or base.split(".", 1)[-1].lower() != lowered:
            continue
        rank = 0 if model_id.startswith("global.") else 1 if model_id in profile_models else 2
        candidates.append((rank, model_id))
    return min(candidates)[1] if candidates else None
