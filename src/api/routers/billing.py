"""What the gateway's own model calls cost: the period's AWS charges for Amazon Bedrock in the
gateway's Region, from Cost Explorer, so a client that keeps a usage ledger (OpenClaw's) can check
it against the bill without AWS credentials of its own.

The filter is fixed here, not taken from the request: the gateway's Region, the Bedrock services
(`BILLING_SERVICES`), and, when asked (`tagged=true`), the cost allocation tag on the gateway's own
role (`BILLING_TAG`, "key=value"), which separates its share from other Bedrock use in the account.
Only whole days are asked; Cost Explorer's `End` is exclusive.

Each Cost Explorer request costs USD 0.01 and its data changes a few times a day, so answers are
kept for an hour per instance.
"""

import functools
import logging
import time
from datetime import date
from typing import Annotated

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from api.auth import api_key_auth
from api.setting import AWS_REGION, BILLING_SERVICES, BILLING_TAG

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/billing", dependencies=[Depends(api_key_auth)])

MAX_DAYS = 93  # a quarter at most: the ledger asks for one month
CACHE_SECONDS = 3600

# (start, end, tagged) -> (time stored, bill)
_cache: dict[tuple[date, date, bool], tuple[float, "Bill"]] = {}
_now = time.monotonic


@functools.cache
def cost_explorer():
    # Cost Explorer has one endpoint, in us-east-1, whatever the Region of the data. Created on
    # first use so that cold starts without a billing request do not pay for it.
    return boto3.client(
        "ce",
        region_name="us-east-1",
        config=Config(connect_timeout=5, read_timeout=20, retries={"max_attempts": 2, "mode": "standard"}),
    )


class Bill(BaseModel):
    start: date
    end: date
    region: str
    services: list[str]
    tag: str | None
    amount_usd: float


def query(start: date, end: date, tagged: bool) -> dict:
    terms = [
        {"Dimensions": {"Key": "REGION", "Values": [AWS_REGION]}},
        {"Dimensions": {"Key": "SERVICE", "Values": BILLING_SERVICES}},
        # Usage only: credits and refunds would make the bill disagree with a token ledger.
        {"Dimensions": {"Key": "RECORD_TYPE", "Values": ["Usage"]}},
    ]
    if tagged:
        key, value = BILLING_TAG
        terms.append({"Tags": {"Key": key, "Values": [value]}})
    return {
        "TimePeriod": {"Start": start.isoformat(), "End": end.isoformat()},
        "Granularity": "MONTHLY",
        "Metrics": ["UnblendedCost"],
        "Filter": {"And": terms},
    }


def fetch(start: date, end: date, tagged: bool) -> "Bill":
    """The bill for a period from Cost Explorer, or from the cache when asked within the hour."""
    key = (start, end, tagged)
    cached = _cache.get(key)
    if cached and _now() - cached[0] < CACHE_SECONDS:
        return cached[1]
    try:
        out = cost_explorer().get_cost_and_usage(**query(start, end, tagged))
        amount = sum(float(r["Total"]["UnblendedCost"]["Amount"]) for r in out["ResultsByTime"])
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code", "ClientError")
        logger.warning("Cost Explorer %s: %s", code, error)
        status = 429 if code == "LimitExceededException" else 502
        raise HTTPException(status_code=status, detail=f"Cost Explorer: {code}") from None
    except (BotoCoreError, KeyError, ValueError) as error:
        logger.warning("Cost Explorer request failed: %r", error)
        raise HTTPException(status_code=502, detail=f"Cost Explorer: {type(error).__name__}") from None
    bill = Bill(
        start=start,
        end=end,
        region=AWS_REGION,
        services=BILLING_SERVICES,
        tag="=".join(BILLING_TAG) if tagged else None,
        amount_usd=amount,
    )
    now = _now()
    for stale in [k for k, (stored, _) in list(_cache.items()) if now - stored >= CACHE_SECONDS]:
        _cache.pop(stale, None)
    _cache[key] = (now, bill)
    return bill


@router.get("/bedrock", response_model=Bill)
async def bedrock_bill(
    start: Annotated[date, Query(description="First day (inclusive)")],
    end: Annotated[date, Query(description="Day after the last (exclusive)")],
    tagged: Annotated[bool, Query(description="Only the gateway's own role, by BILLING_TAG")] = False,
):
    if not start < end or (end - start).days > MAX_DAYS:
        raise HTTPException(status_code=400, detail=f"start must be before end, at most {MAX_DAYS} days")
    if tagged and not BILLING_TAG:
        raise HTTPException(status_code=400, detail="tagged needs BILLING_TAG (key=value) on the gateway")
    return await run_in_threadpool(fetch, start, end, tagged)
