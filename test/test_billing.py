"""GET /billing/bedrock: the fixed Cost Explorer filter, its limits and its failures."""

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError
from fastapi.testclient import TestClient

from api.app import app
from api.routers import billing

AUTH = {"Authorization": "Bearer test-api-key"}
NOVEMBER = "start=2026-11-01&end=2026-12-01"


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def ce(monkeypatch):
    """Cost Explorer returning two months; the calls are recorded and the cache starts empty."""
    calls = []

    class FakeCostExplorer:
        result = {
            "ResultsByTime": [
                {"Total": {"UnblendedCost": {"Amount": "12.5", "Unit": "USD"}}},
                {"Total": {"UnblendedCost": {"Amount": "0.25", "Unit": "USD"}}},
            ]
        }

        def get_cost_and_usage(self, **kwargs):
            calls.append(kwargs)
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

    fake = FakeCostExplorer()
    monkeypatch.setattr(billing, "cost_explorer", lambda: fake)
    monkeypatch.setattr(billing, "_cache", {})
    fake.calls = calls
    return fake


def bill(client, query=NOVEMBER):
    return client.get(f"/api/v1/billing/bedrock?{query}", headers=AUTH)


def test_the_bill_uses_the_fixed_filter_and_sums_the_months(client, ce):
    response = bill(client)
    assert response.status_code == 200
    assert response.json() == {
        "start": "2026-11-01",
        "end": "2026-12-01",
        "region": "us-west-2",
        "services": ["Amazon Bedrock Service", "Amazon Bedrock"],
        "tag": None,
        "amount_usd": 12.75,
    }
    assert ce.calls == [
        {
            "TimePeriod": {"Start": "2026-11-01", "End": "2026-12-01"},
            "Granularity": "MONTHLY",
            "Metrics": ["UnblendedCost"],
            "Filter": {
                "And": [
                    {"Dimensions": {"Key": "REGION", "Values": ["us-west-2"]}},
                    {"Dimensions": {"Key": "SERVICE", "Values": ["Amazon Bedrock Service", "Amazon Bedrock"]}},
                    {"Dimensions": {"Key": "RECORD_TYPE", "Values": ["Usage"]}},
                ]
            },
        }
    ]


def test_tagged_adds_the_role_tag(client, ce, monkeypatch):
    monkeypatch.setattr(billing, "BILLING_TAG", ("iamPrincipal/app", "openclaw"))
    response = bill(client, NOVEMBER + "&tagged=true")
    assert response.json()["tag"] == "iamPrincipal/app=openclaw"
    assert ce.calls[0]["Filter"]["And"][3] == {"Tags": {"Key": "iamPrincipal/app", "Values": ["openclaw"]}}


def test_tagged_without_a_tag_is_refused(client, ce, monkeypatch):
    monkeypatch.setattr(billing, "BILLING_TAG", None)
    assert bill(client, NOVEMBER + "&tagged=true").status_code == 400
    assert ce.calls == []


@pytest.mark.parametrize(
    "query,status",
    [
        ("start=2026-12-01&end=2026-11-01", 400),
        ("start=2026-11-01&end=2026-11-01", 400),
        ("start=2026-01-01&end=2026-04-04", 200),  # 93 days
        ("start=2026-01-01&end=2026-04-05", 400),
    ],
)
def test_the_period_must_be_forward_and_at_most_93_days(client, ce, query, status):
    assert bill(client, query).status_code == status


def test_answers_are_kept_for_an_hour(client, ce, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(billing, "_now", lambda: now[0])
    bill(client)
    bill(client)
    assert len(ce.calls) == 1
    # tagged is part of the key.
    monkeypatch.setattr(billing, "BILLING_TAG", ("app", "openclaw"))
    bill(client, NOVEMBER + "&tagged=true")
    assert len(ce.calls) == 2
    now[0] += billing.CACHE_SECONDS
    bill(client)
    assert len(ce.calls) == 3


@pytest.mark.parametrize(
    "error,status,message",
    [
        (ClientError({"Error": {"Code": "AccessDeniedException"}}, "GetCostAndUsage"), 502, "AccessDeniedException"),
        (ClientError({"Error": {"Code": "LimitExceededException"}}, "GetCostAndUsage"), 429, "LimitExceeded"),
        (ClientError({"Error": {"Code": "ValidationException"}}, "GetCostAndUsage"), 502, "ValidationException"),
        (EndpointConnectionError(endpoint_url="https://ce.us-east-1.amazonaws.com"), 502, "EndpointConnectionError"),
        ({"ResultsByTime": [{"Total": {}}]}, 502, "KeyError"),
    ],
)
def test_cost_explorer_failures_name_the_cause_and_are_not_cached(client, ce, error, status, message):
    ce.result = error
    response = bill(client)
    assert response.status_code == status
    assert message in response.json()["error"]["message"]
    assert billing._cache == {}


def test_the_client_is_cost_explorer_in_us_east_1(monkeypatch):
    import boto3

    created = []
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: created.append((args, kwargs)) or object())
    billing.cost_explorer.cache_clear()
    try:
        billing.cost_explorer()
    finally:
        billing.cost_explorer.cache_clear()
    assert created[0][0] == ("ce",) and created[0][1]["region_name"] == "us-east-1"
