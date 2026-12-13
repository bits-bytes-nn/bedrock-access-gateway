"""What the gateway's own model calls cost: the month's AWS charges for Amazon Bedrock in the
gateway's Region, from Cost Explorer, so a client that keeps a usage ledger (OpenClaw's) can check
it against the bill without AWS credentials of its own.

The filter is fixed here, not taken from the request: the gateway's Region, the Bedrock services
(`BILLING_SERVICES`), and, when asked (`tagged=true`), the cost allocation tag on the gateway's own
role (`BILLING_TAG`, "key=value"), which separates its share from other Bedrock use in the account.
Only whole days are asked; Cost Explorer's `End` is exclusive.
"""

import os
from datetime import date
from typing import Annotated

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from api.auth import api_key_auth

router = APIRouter(prefix="/billing", dependencies=[Depends(api_key_auth)])

REGION = os.environ.get("AWS_REGION", "us-west-2")
SERVICES = [
    s.strip()
    for s in os.environ.get("BILLING_SERVICES", "Amazon Bedrock Service,Amazon Bedrock").split(",")
    if s.strip()
]
TAG = os.environ.get("BILLING_TAG", "")
MAX_DAYS = 93  # a quarter at most: the ledger asks for one month

# Cost Explorer has one endpoint, in us-east-1, whatever the Region of the data.
cost_explorer = boto3.client("ce", region_name="us-east-1")


class Bill(BaseModel):
    start: date
    end: date
    region: str
    services: list[str]
    tag: str | None
    amount_usd: float


def query(start: date, end: date, tagged: bool) -> dict:
    terms = [
        {"Dimensions": {"Key": "REGION", "Values": [REGION]}},
        {"Dimensions": {"Key": "SERVICE", "Values": SERVICES}},
    ]
    if tagged:
        key, _, value = TAG.partition("=")
        terms.append({"Tags": {"Key": key, "Values": [value]}})
    return {
        "TimePeriod": {"Start": start.isoformat(), "End": end.isoformat()},
        "Granularity": "MONTHLY",
        "Metrics": ["UnblendedCost"],
        "Filter": {"And": terms},
    }


@router.get("/bedrock", response_model=Bill)
async def bedrock_bill(
    start: Annotated[date, Query(description="First day (inclusive)")],
    end: Annotated[date, Query(description="Day after the last (exclusive)")],
    tagged: Annotated[bool, Query(description="Only the gateway's own role, by BILLING_TAG")] = False,
):
    if not start < end or (end - start).days > MAX_DAYS:
        raise HTTPException(status_code=400, detail=f"start must be before end, at most {MAX_DAYS} days")
    if tagged and "=" not in TAG:
        raise HTTPException(status_code=400, detail="tagged needs BILLING_TAG (key=value) on the gateway")
    try:
        out = await run_in_threadpool(cost_explorer.get_cost_and_usage, **query(start, end, tagged))
        amount = sum(float(r["Total"]["UnblendedCost"]["Amount"]) for r in out["ResultsByTime"])
    except (ClientError, BotoCoreError, KeyError, ValueError) as error:
        raise HTTPException(status_code=502, detail=f"Cost Explorer: {type(error).__name__}") from None
    return Bill(start=start, end=end, region=REGION, services=SERVICES, tag=TAG if tagged else None, amount_usd=amount)
