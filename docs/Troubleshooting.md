# Troubleshooting Guide

This guide helps you troubleshoot common issues you might encounter when using the Bedrock Access Gateway.

## Where to find logs

The Lambda function logs to the CloudWatch log group `/aws/lambda/<stack name>-proxy-api`, which the stack
creates with the `LogRetentionInDays` retention. Stacks deployed before that log group existed also have an
older `/aws/lambda/<stack name>-ProxyApiHandler-<id>` group.

```bash
aws logs tail /aws/lambda/<stack name>-proxy-api --since 1h --follow
```

The Fargate tasks log to `/ecs/<stack name>-proxy-api`, also with the `LogRetentionInDays` retention.

## Error format

Errors are returned in the OpenAI format with an HTTP status, so OpenAI SDKs raise the matching error
(`BadRequestError`, `AuthenticationError`, `RateLimitError`, ...) with the message:

```json
{"error": {"message": "The provided model identifier is invalid.", "type": "invalid_request_error", "code": null}}
```

Once a streaming response has started, an error can only be sent as an event inside the stream, in the same
format:

```
data: {"error": {"message": "...", "type": "rate_limit_error", "code": null}}
```

Request errors (unknown model, invalid parameters) are detected before the stream starts and return a normal
HTTP status. The gateway passes model ids to Bedrock as given; when Bedrock rejects one, a name without its
provider (`gpt-5.5`) is looked up in the model list and the call is made again with the listed id. An id that
matches nothing comes back as Bedrock's `ValidationException`; `GET /models` lists the ids that work.

| Status | Cause |
|---|---|
| `400` | Invalid request, unsupported model or parameter, or a Bedrock `ValidationException` (its message is included) |
| `401` | Missing or wrong API key (`Invalid API Key`, `Not authenticated`) |
| `403` `{"message":"Missing Authentication Token"}` | Not from the gateway: API Gateway has no route for the path. The base URL must end in `/api/v1` |
| `403` | Bedrock denied access to the model. The message is generic; the full error, including the role, is in the logs |
| `404` | Unknown model id in `GET /models/{id}`, or a Bedrock `ResourceNotFoundException` |
| `413` | A remote image is larger than `IMAGE_URL_MAX_SIZE_MB` |
| `429` | Bedrock throttling or quota exceeded, Cost Explorer throttling (`GET /billing/bedrock`), or the API Gateway stage limit (`{"message":"Too Many Requests"}`) |
| `502` / `503` / `504` | Bedrock model error, model or service unavailable or unreachable, or model timeout (also when Bedrock does not answer within the read timeout). `502 Cost Explorer: <code>` is a failed billing query (for example `AccessDeniedException` without `ce:GetCostAndUsage`); `503 The model list is unavailable` means listing the models failed before any list was loaded |
| `500` | Unexpected error; see the logs |

## Common issues

### The function fails to start

The application reads the API key when it starts and stops if it cannot:

- `API Key is not configured`: neither `API_KEY_SECRET_ARN` nor `API_KEY` is set.
- `Unable to retrieve API KEY`: the secret ARN is wrong, or the function role cannot read it. The stack needs the
  full ARN, including the 6-character suffix Secrets Manager adds to the name.
- `Please ensure the secret is a JSON string with an "api_key" field`: store the secret as key/value with the
  key `api_key`.
- `... must be true or false`, `... must be a positive integer`, `PROMPT_CACHE_TTL must be 5m or 1h`,
  `... must be a CloudWatch namespace` or `BILLING_TAG must be key=value`: a setting has an invalid value, see
  [Configuration](../README.md#configuration).

### Unknown model (`The provided model identifier is invalid`)

`GET /models` lists the foundation models and inference profiles available in the Region; a model enabled
after the function started shows up there without a restart. Many current models are only available through
an inference profile; use the profile id (`global.anthropic.claude-opus-5-5`, `global.cohere.embed-v4:0`)
rather than the foundation model id. With `ENABLE_CROSS_REGION_INFERENCE` or
`ENABLE_APPLICATION_INFERENCE_PROFILES` set to `false`, the gateway itself rejects chat model ids that are not in
that list (`Unsupported model ...`); embeddings requests are passed to Bedrock as given.

### `GET /billing/bedrock` returns 0 with `tagged=true`

Cost Explorer filters by the cost allocation tag only after it is activated in the Billing console (Cost allocation
tags), and from then on; earlier charges carry no tag. Compare with the untagged answer, which counts all Bedrock
use in the Region. Answers are kept for an hour per instance.

### Access denied (403)

- Make sure model access is enabled for the model in the Amazon Bedrock console.
- Some models need an extra opt-in. For example, Claude Fable requires a data retention setting and returns
  `data retention mode 'default' is not available for this model` until it is configured.

### Parameter errors from newer models

Newer models reject some OpenAI parameters. The gateway adjusts requests for the models it knows (see
[`src/api/models/model_rules.py`](../src/api/models/model_rules.py)): for example it drops `temperature` and
`top_p` for Claude 5, OpenAI GPT-5 and later, Grok, Kimi and Amazon Ergo models. If a model returns an error such
as `` `temperature` is deprecated for this model``, its family may need a rule; see
[Supporting a new model family](../README.md#supporting-a-new-model-family). `stop` is passed on as given, so a model that rejects it (OpenAI GPT, Amazon Ergo: ``This model doesn't support
the stopSequences field``) returns a 400 rather than ignoring the stop sequences silently.

### Errors inside a stream

Once a streaming response has started, a Bedrock failure (model error, throttling, timeout) reaches the client as
an error event inside the HTTP 200, so the API Gateway `5XXError` metric does not count it. The function logs each
one as `Stream error: ...`; with `AlarmEmail` set, the stack counts them in the `StreamErrors` metric (namespace
`TokenMetricsNamespace`) and alarms at `ServerErrorsPerHour` in an hour.

### Throttling (429)

- A `{"message":"Too Many Requests"}` body comes from API Gateway: the stage accepts `ThrottlingRateLimit`
  requests per second with bursts up to `ThrottlingBurstLimit`. Raise them through the stack parameters if the
  client needs more.
- Check the Bedrock service quotas for the model in the AWS console and request an increase if needed.
- The gateway retries throttled calls a few times; add retries with backoff in your client for sustained load.

### Remote images are rejected

Remote image URLs are only fetched when they resolve to a publicly routable address, and URLs with
credentials, backslashes or whitespace are refused. See the [Security Guide](./Security.md). Send the image as a
base64 `data:` URL if it is not publicly reachable.

## Getting Help

If you're still experiencing issues:

1. Check the CloudWatch Logs for detailed error messages
2. Verify your AWS credentials and permissions
3. Review the [Usage Guide](./Usage.md) for correct API usage
4. Open an issue in this repository with the error message, steps to reproduce, the Region and model, and the
   relevant log lines

## Additional Resources

- [Amazon Bedrock Documentation](https://docs.aws.amazon.com/bedrock/)
- [Supported models and Regions](https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html)
- [Amazon Bedrock quotas](https://docs.aws.amazon.com/bedrock/latest/userguide/quotas.html)
