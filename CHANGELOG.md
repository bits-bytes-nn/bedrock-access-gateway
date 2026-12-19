# Changelog

Changes in this fork since it diverged from upstream at `144c4bc` (upstream deprecation notice).

## Unreleased

### Security
- Lambda template: the alarm topic denies publishing without TLS and lets only CloudWatch alarms of the stack's
  account publish (`AlarmTopicPolicy`, replacing the default topic policy).
- CI: gitleaks over the full history and actionlint on the workflows; pre-commit runs `detect-private-key` and
  gitleaks too.
- Lambda template: API Gateway routes only `/v1/*` to the function; other paths (scanners on the stage root,
  FastAPI's `/docs`) get API Gateway's 403 without invoking it. The role writes only to the function's log group
  instead of `AWSLambdaBasicExecutionRole` (any log group), and inference profile ARNs are limited to the
  stack's account in both templates.
- `certifi` 2026.10.23 (GHSA-6q48-6c7w-9gw2, critical in Amazon Inspector for the Lambda image).
- Lambda template: the API accepts TLS 1.2 and later (`ApiSecurityPolicy`, default
  `SecurityPolicy_TLS13_1_2_2021_06`, with `ApiEndpointAccessMode` `BASIC`) instead of the Regional default
  `TLS_1_0`; the function's concurrency can be reserved and capped (`ReservedConcurrency`, default empty for
  unreserved, 20 recommended); CORS origins are set by `AllowedOrigins` in both templates (default `*`, as before;
  restricting them is recommended). New parameters default to the previous behavior so existing stacks in other
  accounts keep deploying.
- `scripts/deploy-lambda.sh` builds only a commit with a successful CI run on GitHub (`ALLOW_UNVERIFIED=1` skips
  the check; `IMAGE_URI` rollbacks skip it too), and uncommitted changes to `src/` or the template (including in
  an `IMAGE_URI` rollback) need `ALLOW_UNVERIFIED=1`. It sets the ECR repository to immutable tags with a
  lifecycle policy that keeps the newest `ECR_KEEP_DEPLOYED` (10) images tagged `deployed-*` and the newest
  `ECR_KEEP_IMAGES` (10) images overall, and tags the image it deployed (or rolled back to), and the image the
  stack ran before, `deployed-<UTC time>`, so preview builds cannot expire the running image or rollback
  targets. A lifecycle policy the script did not set is replaced with a notice that prints it. Image tags now
  include the build time.
- `scripts/push-to-ecr.sh` defaults to a unique `<commit>-<UTC time>` tag instead of `latest`, which a
  repository with immutable tags rejects on the second push.

### Added
- Lambda template: a `StreamErrors` metric (log filter on `Stream error:`) and alarm at `ServerErrorsPerHour`,
  for error events after a stream started (throttling included), which reach the client inside an HTTP 200 and so escape the 5XX alarm.
- The Lambda template's API Gateway Deployment is named after a hash of the routes (`ApiDeployment<hash>`), and
  `test/test_templates.py` fails when the routes change without a new name, which would leave them unpublished.
- `GET /api/v1/billing/bedrock`: the period's Bedrock charges in the gateway's Region from Cost Explorer (fixed
  filter, optional own-role cost tag in `BILLING_TAG`), for a client's usage ledger without AWS credentials. Both
  templates grant `ce:GetCostAndUsage`. Answers are kept for an hour per instance (USD 0.01 per Cost Explorer
  request); failures name the Cost Explorer error code and are logged, throttling returns 429.
- A model name without its provider (`gpt-5.5`, `claude-opus-5-5`) that Bedrock rejects is resolved from the model
  list (global profile, then a geographic profile, then the foundation model) and called with the listed id.
- Model rules: GPT-6 and later get cache points (checked on Bedrock: GPT-6, 6.1 and 6.2 write and read them,
  GPT-5.4 and Grok reject them); Claude Haiku 5.5 checked against the existing Claude 5 rules.
- Tests: template settings and routes against the code, Cost Explorer filter, limits and failures; the test
  suite runs without AWS credentials and fails any real AWS call.
- Per-call token metrics (`ENABLE_TOKEN_METRICS`, stack parameter `EnableTokenMetrics`, default `false`): one
  CloudWatch embedded metric format line on stdout after each chat completion (streaming or not) and embeddings
  call, with `InputTokens`, `OutputTokens`, `CacheReadTokens` and `CacheWriteTokens` by `Model` and in total, in
  `TOKEN_METRICS_NAMESPACE` (`TokenMetricsNamespace`, default `BedrockAccessGateway`). The line carries the model
  id and counts only. Lambda template: `TokenAlarmPerHour` (default empty, none) alarms on the hourly sum of input,
  output and cache-write tokens when `AlarmEmail` is set; a stack rule rejects it without `EnableTokenMetrics` or
  `AlarmEmail`.
- Lambda template: JSON stage access logs in `/aws/apigateway/<stack name>-access`, with the request protocol and
  API Gateway error message (`EnableAccessLogs`, default `false`, recommended `true` once the account-level API
  Gateway CloudWatch Logs role exists; `AccessLogRetentionInDays`, default 30); a Throttles alarm when
  `AlarmEmail` is set.
- CI runs weekly as well as on pushes, cancels superseded runs and limits each job's time; `.python-version`
  pins Python 3.12 for local tools, as in the Lambda base image.
- CI: a 93% coverage floor, `pip-audit`, report-only cfn-guard against the Guard Rules Registry Well-Architected
  rules, the Fargate image build and a `/health` smoke test of both images; actions pinned by commit. Weekly
  Dependabot updates for pip, Docker and GitHub Actions.
- Lambda template: optional email alarms (`AlarmEmail`) for no calls in `IdleHours`, more than
  `SpikeInvocationsPerHour` calls in an hour and at least `ServerErrorsPerHour` 5XX responses, with recovery
  notices; optional cost tag on the Lambda role (`CostTagKey`/`CostTagValue`) so Bedrock's IAM principal cost
  attribution separates the gateway's cost once the tag is activated.
- Client `cache_control` markers (on text parts, tool message parts and tools) place the cache points, instead of
  the gateway's system and last-user-message points.
- `PROMPT_CACHE_TTL` (stack parameter `PromptCacheTtl`): one-hour cache points on Claude 4.5 and later, or per
  request with `extra_body.prompt_caching.ttl`. Usage reports cache writes as
  `prompt_tokens_details.cache_write_tokens`.
- `response_format` `json_schema` is sent to Bedrock as structured outputs (`outputConfig.textFormat`);
  `json_object` adds a JSON instruction to the system prompt. JSON responses carry no `<think>` block.
- Fargate template: optional HTTPS listener (`CertificateArn`) with HTTP redirected to HTTPS, container logs in
  `/ecs/<stack name>-proxy-api`, a deployment circuit breaker, and the `LogRetentionInDays`, `EnableImageUrlFetch` and `ImageUrlAllowedHosts` parameters.
- API Gateway stage throttling, set by the `ThrottlingRateLimit` (default 10 requests per second) and
  `ThrottlingBurstLimit` (default 20) stack parameters, to bound the spend if the API key leaks.
- `IMAGE_URI` for `scripts/deploy-lambda.sh` redeploys a pushed image by digest, for rollbacks.
- `src/requirements.in`; `src/requirements.txt` is now a full lock including transitive dependencies.
- CI lints the template (cfn-lint) and scripts (shellcheck) and builds the Lambda image.
- `src/api/models/model_rules.py`: one table of per-model request rules, keyed by Claude family and version.
  Future Claude versions inherit the newest rules.
- Model list refresh when a request names a model that is not listed (at most once a minute), so a model
  enabled after cold start, or a failed first listing, no longer requires a call to `GET /models`.
- Images in tool results are sent to the model as images.
- `scripts/deploy-lambda.sh`: non-interactive build, push and stack update that pins the image digest.
- Stack parameters `EnableImageUrlFetch` and `ImageUrlAllowedHosts`.
- `requirements-dev.txt`, pytest configuration and a CI workflow (ruff and pytest).

### Changed
- Dependabot no longer proposes Python minor or major upgrades of the base images (CI and the lock target 3.12).
- Bedrock read timeouts return 504 and connection failures 503 instead of 500, also inside a stream.
- `GET /billing/bedrock` counts usage records only (no credits or refunds).
- Usage reports `prompt_tokens` as input plus cache reads and writes, summed directly rather than from the total.
- The images copy only the lock and the application's Python files (`src/.dockerignore` is an allowlist).
- **Breaking:** OpenAI model names are no longer replaced. `gpt-*` used to become `DEFAULT_MODEL` (a Claude model)
  and `text-embedding-*` `DEFAULT_EMBEDDING_MODEL`; GPT names now reach the GPT models on Bedrock (through the
  Bedrock Runtime Converse API) or fail with 400, and OpenAI embedding names return 400. `model` is required.
- `reasoning_effort` accepts any level and passes it on to models that take an effort (`max`, `xhigh`); budgeted
  Claude thinking still takes `low`, `medium` or `high`. A forced tool choice falls back to `auto` while adaptive
  thinking is on too (Opus 4.7 and 4.8, Claude 5 Haiku), not only with budgeted thinking.
- Model listing uses its own short timeouts (5 s connect, 15 s read, 2 attempts) instead of those of model calls
  (550 s read), and `GET /models` refreshes the list at most once a minute instead of on every call. A failed
  first listing returns 503 (for 10 s without listing again) instead of a list with only the default model.
- The tiktoken encoding is loaded on first use instead of at startup. Settings (`API_KEY*`, `BILLING_*`) are read
  and checked in `api/setting.py`; a malformed `BILLING_TAG` stops the application at startup.
- `scripts/deploy-lambda.sh --preview` prints the `IMAGE_URI` command that deploys the reviewed image, and a failed
  smoke test prints the full rollback command, with the stack and repository names.
- Errors use the OpenAI format `{"error": {"message", "type", "code"}}` instead of `{"detail"}`, also for errors
  inside a stream, so OpenAI SDKs raise the matching error class with the message.
- The model list is loaded on first use (`GET /models`, an image, an application inference profile) instead of
  at startup, which took about a second of every cold start. Chat requests pass model ids to Bedrock as given,
  which rejects unknown ids; the gateway checks the list only when `ENABLE_CROSS_REGION_INFERENCE` or
  `ENABLE_APPLICATION_INFERENCE_PROFILES` is `false`. A failed listing no longer rejects text requests for a
  minute (images and application profiles still need a listing).
- OpenAI GPT-5 and later, xAI Grok, Moonshot Kimi and Amazon Ergo no longer receive `temperature` and `top_p`, which they
  reject; for GPT and Grok, `reasoning_effort` becomes `reasoning_config`.
- Bedrock connect timeout 10 seconds instead of 60; unhandled errors also use the OpenAI error format.
- Lambda template: access logs record the request path, response latency and integration status instead of
  the route template; the 5XX alarm fires at `ServerErrorsPerHour` responses instead of above it, and its
  default is 5 instead of 10, which a single client's outage did not reach. Existing stacks keep their value
  until it is passed in `PARAMETERS`.
- `scripts/deploy-lambda.sh` checks the deployed API (the application's 401 without a key) and prints the
  rollback command if it does not answer; AWS errors while reading the running image now stop it instead of being ignored.
- `scripts/push-to-ecr.sh` creates repositories with immutable tags and scan on push, and defaults to
  `AWS_REGION`.
- Fargate template: 0.5 vCPU and 1 GB per task (was 1 vCPU and 2 GB); the unused `FARGATE_SPOT` provider is no
  longer associated.
- CI checks that `src/requirements.txt` is what `src/requirements.in` resolves to.
- With extended thinking (Claude 3.7 Sonnet to Opus 4.6), `temperature` is dropped and a forced tool choice
  falls back to `auto`; Bedrock rejected both combinations. Claude 3.5 and earlier ignore `reasoning_effort`
  instead of failing.
- A leading `<think>` block in assistant history is removed before the conversation is sent to Bedrock.
- `GET /models/{id}` uses the cached model list, refreshing it (at most once a minute) only for unknown ids.
- CORS no longer allows credentials; the API key is sent in the `Authorization` header.
- `ApiKeySecretArn` must be the full secret ARN, which the IAM policy needs to match.
- Fargate template: no `secretsmanager:DescribeSecret`, log permissions scoped to the log group, and partition-aware ARNs.
- Prompt caching is only applied to models that support it (Claude 3.7 Sonnet, Claude 3.5 Haiku and later,
  Nova). Claude 3 Haiku and 3.5 Sonnet previously failed every request while caching was enabled.
- Claude Opus 4.6 no longer receives `temperature` and `top_p` together.
- `stream_options.include_usage` defaults to `false`, as in the OpenAI API.
- `n` greater than 1 returns `400`.
- Bedrock stop reasons outside the OpenAI set are mapped (`guardrail_intervened` to `content_filter`,
  `model_context_window_exceeded` to `length`, others to `stop`).
- The Bedrock read timeout is 550 seconds, below the Lambda and API Gateway limits.
- The Lambda role no longer has `secretsmanager:DescribeSecret`, and Bedrock ARNs use the stack partition.

### Fixed
- OpenAI GPT-6 and Amazon Nova requests that end in a tool result no longer fail while prompt caching is on
  ("Cache point cannot be inserted after the preceding content block"): their cache point goes after the last
  user text instead, and a client mark on a tool result is not followed for them.
- `<think>` blocks that end an earlier answer are removed from the history too, not only a leading one: a stream
  can end with further reasoning blocks after its text (before a tool call).
- `reasoning_effort: "none"` turns Claude thinking off instead of failing (budgeted) or being sent as an effort
  level (adaptive); other models still get `none` as their level.
- Embedding inputs with token ids outside the encoding return 400 instead of 500; an empty `BILLING_SERVICES`
  stops the application at startup.
- Fargate template: with `CertificateArn`, the service waits for the HTTPS listener (ECS rejected a target
  group no listener used yet); health checks every 15 s with 2 to pass, and a 600 s deregistration delay so a
  replaced task finishes its streams.
- The stack output descriptions name `OPENAI_BASE_URL`, which the OpenAI SDKs read, instead of `OPENAI_API_BASE`.
- Empty text blocks (system prompt, assistant text) are no longer sent; Converse rejects them.
- Tool result text is passed through unchanged instead of being re-indented.

### Removed
- `DEFAULT_MODEL`, `DEFAULT_EMBEDDING_MODEL` and the stack parameters `DefaultModelId` and `DefaultEmbeddingModelId`
  (both templates).
- `API_KEY_PARAM_NAME` (API key in SSM Parameter Store); use `API_KEY_SECRET_ARN`.
- `docs/Usage_CN.md`, which documented removed fields and retired models.
- `api/models/base.py`, abstract classes with a single implementation.
- `mangum`, unused with the Lambda Web Adapter.
- The unused `reasoning_content` response field.

## 2026-10-10

### Security
- Remote image URLs are parsed once and fetched from the exact address that passed the checks, closing an
  SSRF bypass through URLs that parsers read differently (`http://169.254.169.254\@example.com/`) and DNS
  rebinding. Fetches have an overall deadline, and a request may reference at most 20 remote images.

### Added
- Request rules for Claude Opus 4.7/4.8 and the Claude 5 family (no sampling parameters, adaptive thinking,
  no assistant prefill) and for Claude Opus and Sonnet 5.5 (no forced tool choice).
- Cohere Embed v4, inference profile embedding ids, Titan Text V2 `dimensions`.
- Titan embeddings accept a list of inputs.
- Stack parameters `DefaultEmbeddingModelId` and `LogRetentionInDays`.

### Fixed
- Blocking calls (image fetches, stream reads, embeddings, model listing) run off the event loop.
- Streaming errors before the first event return an HTTP status; Bedrock errors map to matching statuses
  without exposing account details.
- OpenAI compatibility: tools without a description, tool call indexes, `finish_reason` with open reasoning,
  multiple text blocks, `tool_choice: none`, text-part system messages, token-array embedding inputs,
  Cohere batches over 96 inputs, encrypted reasoning blocks from OpenAI models.
- Settings are parsed strictly, API keys are compared in constant time.
