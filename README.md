# Bedrock Access Gateway

OpenAI-compatible RESTful APIs for Amazon Bedrock

> [!NOTE]
> **About this fork.** The upstream project ([aws-samples/bedrock-access-gateway](https://github.com/aws-samples/bedrock-access-gateway))
> is deprecated, because Amazon Bedrock now serves OpenAI- and Anthropic-compatible APIs natively. This fork
> is maintained for clients that still talk to the gateway. It adds request rules for current Claude and
> OpenAI models, a hardened image URL fetch, and fixes listed in the [changelog](./CHANGELOG.md).
>
> For new applications, prefer calling Amazon Bedrock directly: the `bedrock-runtime` endpoint serves the
> [Anthropic Messages API](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-messages-api.html) and
> OpenAI-compatible [Chat Completions](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-chat-completions.html).
> See [Endpoints supported by Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/endpoints.html).

## Overview

Amazon Bedrock offers a wide range of foundation models (such as Anthropic Claude, OpenAI GPT, Amazon Nova, Kimi, GLM
and many more) and a broad set of capabilities for you to build generative AI applications. Check the [Amazon Bedrock](https://aws.amazon.com/bedrock) landing page for additional information.

This gateway serves Amazon Bedrock models through the OpenAI Chat Completions, Embeddings and Models APIs, so applications and tools built on the OpenAI SDKs can use them without code changes. Every chat completion, OpenAI GPT models on Bedrock included, is a Bedrock Runtime Converse call.

**Features:**

- [x] Support streaming response via server-sent events (SSE)
- [x] Support Model APIs
- [x] Support Chat Completion APIs
- [x] Support Tool Call
- [x] Support Embedding API
- [x] Support Multimodal API
- [x] Support Cross-Region Inference
- [x] Support Application Inference Profiles
- [x] Support Reasoning
- [x] Support Interleaved thinking
- [x] Support Prompt Caching
- [x] Bedrock charges for the gateway's own usage (`GET /billing/bedrock`)

Please check [Usage Guide](./docs/Usage.md) for more details about how to use the new APIs.


## Get Started

### Prerequisites

Please make sure you have met below prerequisites:

- Access to Amazon Bedrock foundation models.

> For more information on how to request model access, please refer to the [Amazon Bedrock User Guide](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html) (Set Up > Model access)

### Architecture

The following diagram illustrates the reference architecture. It uses [Amazon API Gateway response streaming](https://aws.amazon.com/blogs/compute/building-responsive-apis-with-amazon-api-gateway-response-streaming/) with Lambda for SSE support.

![Architecture](assets/arch.png)

### Deployment Options

| Option | Pros | Cons | Best For |
|--------|------|------|----------|
| **API Gateway + Lambda** | No VPC required, pay-per-request, native streaming support, lower operational overhead | Potential cold starts | Most use cases, cost-sensitive deployments |
| **ALB + Fargate** | Lowest streaming latency, no cold starts | Higher cost, requires VPC | High-throughput, latency-sensitive workloads |

The Fargate template creates a VPC with public subnets and no NAT gateway: the ALB takes internet traffic and the
tasks reach AWS services through the internet gateway. It does not work in a Region where the account's VPC
Block Public Access blocks internet gateway traffic (`block-ingress` or `block-bidirectional`); the tasks then
fail to start with "There is a connection issue between the task and AWS Secrets Manager". Check with
`aws ec2 describe-vpc-block-public-access-options`, and use the Lambda option there.

You can also use Lambda Function URL as an alternative, see [example](https://github.com/awslabs/aws-lambda-web-adapter/tree/main/examples/fastapi-response-streaming)

### Deployment

Please follow the steps below to deploy the Bedrock Proxy APIs into your AWS account. Only supports regions where Amazon Bedrock is available (such as `us-west-2`).

The steps below use the console. For the API Gateway + Lambda option, [`scripts/deploy-lambda.sh`](scripts/deploy-lambda.sh)
replaces Steps 2 and 3 for an existing stack, see [How to upgrade?](#how-to-upgrade).

**Step 1: Create your own API key in Secrets Manager (MUST)**

> **Note:** This step is to use any string (without spaces) you like to create a custom API Key (credential) that will be used to access the proxy API later. This key does not have to match your actual OpenAI key, and you don't need to have an OpenAI API key. please keep the key safe and private.

1. Open the AWS Management Console and navigate to the AWS Secrets Manager service.
2. Click on "Store a new secret" button.
3. In the "Choose secret type" page, select:

   Secret type: Other type of secret
   Key/value pairs:
   - Key: api_key
   - Value: Enter your API key value

   Click "Next"
4. In the "Configure secret" page:
   Secret name: Enter a name (e.g., "BedrockProxyAPIKey")
   Description: (Optional) Add a description of your secret
5. Click "Next" and review all your settings and click "Store"

After creation, you'll see your secret in the Secrets Manager console. Make note of the secret ARN.

**Step 2: Build and push container images to ECR**

1. Clone this repository:
   ```bash
   git clone https://github.com/bits-bytes-nn/bedrock-access-gateway.git
   cd bedrock-access-gateway
   ```

2. Run the build and push script:
   ```bash
   cd scripts
   bash ./push-to-ecr.sh
   ```

3. Follow the prompts to configure:
   - ECR repository names (or use defaults)
   - Image tag (or use the default, `<commit>-<UTC time>`, which is new on every run)
   - AWS region (default: `AWS_REGION`, else `us-east-1`)

4. The script will build and push both Lambda and ECS/Fargate images to your ECR repositories.

5. **Important**: Copy the image URIs displayed at the end of the script output. You'll need these in the next step.
   Keep the unique default tag rather than `latest`: CloudFormation only redeploys the function when the
   image URI changes, and a repository with immutable tags (which `scripts/deploy-lambda.sh` sets) rejects a
   tag that was pushed before.

**Step 3: Deploy the CloudFormation stack**

1. Download the CloudFormation template you want to use:
   - For API Gateway + Lambda: [`deployment/BedrockProxy.template`](deployment/BedrockProxy.template)
   - For ALB + Fargate: [`deployment/BedrockProxyFargate.template`](deployment/BedrockProxyFargate.template)

2. Sign in to AWS Management Console and navigate to the CloudFormation service in your target region.

3. Click "Create stack" → "With new resources (standard)".

4. Upload the template file you downloaded.

5. On the "Specify stack details" page, provide the following information:
   - **Stack name**: Enter a stack name (e.g., "BedrockProxyAPI")
   - **ApiKeySecretArn**: Enter the full secret ARN from Step 1, including its 6-character suffix
   - **ContainerImageUri**: Enter the ECR image URI from Step 2 output
   - **EnablePromptCaching**: (Optional) Add cache points for models that support prompt caching
   - **PromptCacheTtl**: (Optional) `5m` (default) or `1h` cache points on Claude 4.5 and later
   - **EnableImageUrlFetch**, **ImageUrlAllowedHosts**: (Optional) Controls for remote image URLs, see the [Security Guide](./docs/Security.md)
   - **LogRetentionInDays**: (Optional) How long the logs are kept (default 90)
   - **ThrottlingRateLimit**, **ThrottlingBurstLimit** (Lambda template only): (Optional) Requests per second and
     burst the API accepts (default 10 and 20), which caps the Bedrock spend if the API key leaks
   - **ReservedConcurrency** (Lambda template only): (Optional) Concurrent executions reserved for and capped at
     the function (default empty, unreserved). `20` is recommended to bound the spend of a leaked key; Lambda
     keeps at least 100 unreserved concurrent executions per account, so accounts with a low concurrency quota
     cannot reserve any. With `AlarmEmail` set, throttled calls raise an alarm
   - **EnableTokenMetrics**, **TokenMetricsNamespace**, **TokenAlarmPerHour** (Lambda template only): (Optional)
     per-call token metrics (default off) and an hourly token alarm (default none), see
     [Token metrics and alarm](#token-metrics-and-alarm). `true` and `10000000` are recommended with `AlarmEmail`
   - **ApiSecurityPolicy**, **ApiEndpointAccessMode** (Lambda template only): (Optional) TLS policy of the API
     endpoint (default `SecurityPolicy_TLS13_1_2_2021_06`, TLS 1.2 and 1.3, in `BASIC` mode). Switch to `STRICT`
     once the access logs show every client on the execute-api host name
   - **EnableAccessLogs**, **AccessLogRetentionInDays** (Lambda template only): (Optional) JSON access logs of the
     API stage (default off, kept 30 days). `true` is recommended once the account's API Gateway CloudWatch Logs
     role exists (`AWS::ApiGateway::Account`, set once per Region and not part of this stack, for example by
     [`deployment/AccountGuardrails.template`](deployment/AccountGuardrails.template)); without it the stack
     update fails
   - **AllowedOrigins**: (Optional) Comma-separated browser origins allowed by CORS (default `*`, any; empty
     allows none). Restrict it to your web app's origins, or leave it empty if no browser calls the API;
     server-side clients do not use CORS
   - **AlarmEmail** (Lambda template only): (Optional) Email for the alarms (default empty, no alarms; the address
     must confirm the SNS subscription): no call for **IdleHours** (default 24), more than
     **SpikeInvocationsPerHour** calls in an hour (default 600), at least **ServerErrorsPerHour** 5XX responses in
     an hour (default 5), as many errors inside streaming responses (which reach clients in an HTTP 200), and any
     Lambda throttling
   - **CostTagKey**, **CostTagValue** (Lambda template only): (Optional) Tag on the function role. Bedrock bills
     each call to the calling principal, so once activated as a cost allocation tag it separates the gateway's
     Bedrock cost in Cost Explorer
   - **CertificateArn** (Fargate template only): ACM certificate for an HTTPS listener, with HTTP redirected to
     HTTPS. Without it the ALB serves plain HTTP and the API key travels unencrypted; see the
     [Security Guide](./docs/Security.md#1-https-on-the-alb)

   Click "Next".

6. On the "Configure stack options" page, you can leave the default settings or customize them according to your needs. Click "Next".

7. On the "Review" page, review all details. Check the "I acknowledge that AWS CloudFormation might create IAM resources" checkbox at the bottom. Click "Submit".

That is it! Once deployed, click the CloudFormation stack and go to **Outputs** tab, you can find the API Base URL from `APIBaseUrl`. For API Gateway + Lambda it looks like `https://xxxx.execute-api.<region>.amazonaws.com/api/v1`; for ALB + Fargate, `https://<your domain>/api/v1` with a certificate (point the domain at the `ALBDnsName` output)
or `http://xxxx.xxx.elb.amazonaws.com/api/v1` without one.

### Troubleshooting

If you encounter any issues, please check the [Troubleshooting Guide](./docs/Troubleshooting.md) for more details.

### SDK/API Usage

All you need is the API Key and the API Base URL. If you didn't set up your own key following Step 1, the application will fail to start with an error message indicating that the API Key is not configured.

Now, you can try out the proxy APIs. Let's say you want to test Claude Opus 5.5 through its global inference profile (model ID: `global.anthropic.claude-opus-5-5`)...

**Example API Usage**

```bash
export OPENAI_API_KEY=<API key>
export OPENAI_BASE_URL=<API base url>
```

```bash
curl $OPENAI_BASE_URL/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -d '{
    "model": "global.anthropic.claude-opus-5-5",
    "messages": [
      {
        "role": "user",
        "content": "Hello!"
      }
    ]
  }'
```

**Example SDK Usage**

```python
from openai import OpenAI

client = OpenAI()
completion = client.chat.completions.create(
    model="global.anthropic.claude-opus-5-5",
    messages=[{"role": "user", "content": "Hello!"}],
)

print(completion.choices[0].message.content)
```

Please check [Usage Guide](./docs/Usage.md) for more details about how to use embedding API, multimodal API and tool call.

### Application Inference Profiles

The proxy supports **Application Inference Profiles**, which allow you to track usage and costs for your model invocations. You can use application inference profiles created in your AWS account for cost tracking and monitoring purposes.

**Using Application Inference Profiles:**

```bash
# Use an application inference profile ARN as the model ID
curl $OPENAI_BASE_URL/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -d '{
    "model": "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/your-profile-id",
    "messages": [
      {
        "role": "user",
        "content": "Hello!"
      }
    ]
  }'
```

**SDK Usage with Application Inference Profiles:**

```python
from openai import OpenAI

client = OpenAI()
completion = client.chat.completions.create(
    model="arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/your-profile-id",
    messages=[{"role": "user", "content": "Hello!"}],
)

print(completion.choices[0].message.content)
```

**Benefits of Application Inference Profiles:**
- **Cost Tracking**: Track usage and costs for specific applications or use cases
- **Usage Monitoring**: Monitor model invocation metrics through CloudWatch
- **Tag-based Cost Allocation**: Use AWS cost allocation tags for detailed billing analysis

For more information about creating and managing application inference profiles, see the [Amazon Bedrock User Guide](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-create.html).

### Prompt Caching

The gateway supports Bedrock **prompt caching**, which bills a repeated prompt prefix at a fraction of the input price after the first call.

**Supported Models:**
- Claude 3.7 Sonnet, Claude 3.5 Haiku and every later Claude model (Claude 4.x, Claude 5.x)
- Nova models (Nova Micro, Nova Lite, Nova Pro, Nova Premier)
- OpenAI GPT-6 and later on Bedrock (GPT-5, Grok and Kimi reject cache points)

Cache points are never added for other models, even when caching is enabled, because Bedrock rejects them
(for example Claude 3 Haiku and Claude 3.5 Sonnet).

**Enabling Prompt Caching:**

You can enable prompt caching in two ways:

1. **Globally** with the `EnablePromptCaching` stack parameter (the `ENABLE_PROMPT_CACHING` environment variable).

2. **Per-request via `extra_body`** :

**Python SDK:**
```python
from openai import OpenAI

client = OpenAI()

# Cache system prompts
response = client.chat.completions.create(
    model="global.anthropic.claude-haiku-4-5-20251001-v1:0",
    messages=[
        {"role": "system", "content": "You are an expert assistant with knowledge of..."},
        {"role": "user", "content": "Help me with this task"},
    ],
    # The SDK merges extra_body into the top-level request, so nest it once more
    # to send the gateway's own "extra_body" field.
    extra_body={"extra_body": {"prompt_caching": {"system": True}}},
)

# Check cache hit
if response.usage.prompt_tokens_details:
    cached_tokens = response.usage.prompt_tokens_details.cached_tokens
    print(f"Cached tokens: {cached_tokens}")
```

**cURL:**
```bash
curl $OPENAI_BASE_URL/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -d '{
    "model": "global.anthropic.claude-haiku-4-5-20251001-v1:0",
    "messages": [
      {"role": "system", "content": "Long system prompt..."},
      {"role": "user", "content": "Question"}
    ],
    "extra_body": {
      "prompt_caching": {"system": true}
    }
  }'
```

**Cache Options:**
- `"prompt_caching": {"system": true}` - Cache system prompts
- `"prompt_caching": {"messages": true}` - Cache user messages: a point after the last user message, or for
  OpenAI GPT and Amazon Nova, which reject a point right after a tool result, after the last user text
- `"prompt_caching": {"system": true, "messages": true}` - Cache both
- `"prompt_caching": {"ttl": "1h"}` - Keep this request's cache points for an hour (or `"5m"`), overriding
  `PROMPT_CACHE_TTL`. It does not turn caching on by itself, and a model without the one-hour TTL gets the default

**Requirements:**
- A prompt prefix shorter than the model's minimum (1,024 tokens for most Claude models) is not cached
- Cache TTL is 5 minutes (resets on each cache hit), or one hour with the `PromptCacheTtl` stack parameter
  (`PROMPT_CACHE_TTL=1h`) on Claude 4.5 and later. A one-hour write costs 2x the input price instead of 1.25x,
  so it pays off when a conversation pauses for more than five minutes
- A client can mark the cache points itself with Anthropic-style `cache_control` on text parts, tool message
  parts and tools (OpenClaw's `cacheControlFormat: "anthropic"`). The gateway then puts a cache point right after
  each marked part (except a tool result for GPT and Nova) and adds none of its own; the marker's `ttl` overrides the TTL setting. Clients that re-send a
  note at the end of every request should do this: a point on the last user message would move every call.
  Markers are followed only while caching is on (`ENABLE_PROMPT_CACHING` or the request's `prompt_caching`); a
  request with markers gets no automatic points, so mark the system prompt too. Send a mid-conversation note as a
  user message, not a developer one: developer messages are moved into the system prompt, ahead of the history
- Usage reports cache reads as `prompt_tokens_details.cached_tokens` and cache writes as
  `prompt_tokens_details.cache_write_tokens`; both are part of `prompt_tokens`
- See the guide below for the per-model minimums and limits

For more information, see the [Amazon Bedrock Prompt Caching Guide](https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html).

### Bedrock bill (`GET /api/v1/billing/bedrock`)

`GET /api/v1/billing/bedrock?start=YYYY-MM-DD&end=YYYY-MM-DD[&tagged=true]` (API key required) returns the period's
Amazon Bedrock usage charges in the gateway's Region from Cost Explorer (`amount_usd`, usage records only, without
credits or refunds; `end` is exclusive, at most 93
days), so a client that keeps its own usage ledger can check it against the bill without AWS credentials. The filter
is fixed by the gateway: its Region, the services in `BILLING_SERVICES` (default `Amazon Bedrock Service,Amazon
Bedrock`), and with `tagged=true` the cost allocation tag on its own role (`BILLING_TAG`, set by the Lambda template
as `iamPrincipal/<CostTagKey>=<CostTagValue>`, the IAM principal tag's name in Cost Explorer). Activate the tag in
Billing first: until then `tagged=true` returns `0`. The role gets `ce:GetCostAndUsage`, which Cost Explorer does not
scope to resources, so it can read the account's costs; the gateway only ever asks for the filter above. Cost Explorer
charges USD 0.01 per request and updates a few times a day, so each instance keeps an answer for an hour. A Cost
Explorer failure returns 502 (429 when Cost Explorer throttles) with its error code, for example
`Cost Explorer: AccessDeniedException`. The current month is an estimate until AWS finalizes the bill.

### Token metrics and alarm

Bedrock's own `AWS/Bedrock` token metrics are per model for the whole account and Region, so they also count
other workloads, and the gateway's invocation alarms do not see how large each call is. With
`ENABLE_TOKEN_METRICS=true` (stack parameter `EnableTokenMetrics`) the gateway writes one line in
[CloudWatch embedded metric format](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/CloudWatch_Embedded_Metric_Format_Specification.html)
(EMF) to stdout after each chat completion (streaming or not) and embeddings call. Lambda sends stdout to the
function's log group and CloudWatch Logs extracts the metrics from it, with no agent, API call or IAM permission
([EMF with Lambda](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/CloudWatch_Embedded_Metric_Format_Lambda.html)).
The image runs uvicorn without the Lambda runtime client and the template keeps the `Text` log format, so each
line reaches the log as written, which EMF requires (a JSON object with nothing before or after it).

Metrics, all `Count`, in the namespace `TOKEN_METRICS_NAMESPACE` (default `BedrockAccessGateway`):

| Metric | Bedrock usage field |
|---|---|
| `InputTokens` | `inputTokens` (uncached input) |
| `OutputTokens` | `outputTokens` |
| `CacheReadTokens` | `cacheReadInputTokens` |
| `CacheWriteTokens` | `cacheWriteInputTokens` |

Each is published with the dimension `Model` and without dimensions; the dimensionless metric is the total for
all models. `Model` is the model or profile id Bedrock served the call with (a resolved name, see
[Which models are supported?](#which-models-are-supported)); a line is written only after Bedrock accepted the call,
so arbitrary client input never becomes a dimension. It keeps inference profiles apart (`global.` and regional profiles are priced
differently). Embeddings report `InputTokens` only; Nova embeddings counts are estimated with `cl100k_base`. The
line holds the model id and the counts only, no prompt, response, API key or client detail. A stream the client
abandons before Bedrock's final usage event records nothing for that call.

Custom metrics are billed per metric and month: 4 per model used plus 4 totals. A line that fails EMF validation
shows in the `AWS/Logs` `EMFParsingErrors` and `EMFValidationErrors` metrics of the log group.

`TokenAlarmPerHour` (with `AlarmEmail` and `EnableTokenMetrics=true`, which the stack checks) adds an alarm on
`InputTokens + OutputTokens + CacheWriteTokens` summed over an hour; cache reads, at a tenth of the input price,
are left out. It emails the alarm topic when the threshold is crossed and when the hour after is back under it.
`10000000` is a starting point for one heavy client, whose busy hours use a few million tokens including cache
writes; a client that rewrites the prompt cache on every call can reach that. Set it above the busiest hour of a
few weeks of the gateway's own metrics:

```bash
# Hourly sums of the three alarmed metrics; add them up per hour and take a margin above the busiest one.
for metric in InputTokens OutputTokens CacheWriteTokens; do
  aws cloudwatch get-metric-statistics --namespace BedrockAccessGateway --metric-name "$metric" \
    --statistics Sum --period 3600 --start-time <ISO time> --end-time <ISO time> \
    --query 'sort_by(Datapoints, &Sum)[-3:]'
done
```

## Other Examples

### LangChain

Make sure you use `ChatOpenAI(...)` instead of `OpenAI(...)`

```python
# pip install langchain-openai
import os

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

chat = ChatOpenAI(
    model="global.anthropic.claude-opus-5-5",
    temperature=0,
    openai_api_key=os.environ["OPENAI_API_KEY"],
    openai_api_base=os.environ["OPENAI_BASE_URL"],
)

template = """Question: {question}

Answer: Let's think step by step."""

prompt = PromptTemplate.from_template(template)
chain = prompt | chat

question = "What NFL team won the Super Bowl in the year Justin Beiber was born?"
response = chain.invoke({"question": question})
print(response.content)
```

## FAQs

### About Privacy

This application does not collect any of your data, and it does not log request or response content (unless
`DEBUG` is on). With `EnableAccessLogs`, API Gateway logs each request's source IP, method, path, status and
latency, without headers or bodies; with `EnableTokenMetrics`, the function logs each call's model id and token
counts.

### Why choose API Gateway vs ALB?

**API Gateway + Lambda** uses [API Gateway response streaming](https://aws.amazon.com/blogs/compute/building-responsive-apis-with-amazon-api-gateway-response-streaming/) with [Lambda Web Adapter](https://github.com/awslabs/aws-lambda-web-adapter) to support SSE streaming without requiring a VPC. This is a cost-effective, serverless option with up to 10 minutes timeout.

**ALB + Fargate** provides the lowest streaming latency with no cold starts, ideal for high-throughput workloads.

### Which regions are supported?

All Regions where Amazon Bedrock and the Converse API are available.

Note that not all models are available in those regions.

### Which models are supported?

`GET /models` lists the foundation models and inference profiles available in the Region (see the
[Models API](./docs/Usage.md#models-api)); a chat request may name any of them. A name without its provider, such as
`gpt-5.5` for `openai.gpt-5.5` or `claude-opus-5-5`, is resolved from that list when Bedrock rejects it: to the
`global.` profile if there is one, else a geographic profile, else the foundation model. The response's `model` shows
the id used. A name that matches nothing returns a 400 (Bedrock's `The provided model identifier is invalid`, or the gateway's
`Unsupported model` when a profile type is disabled); the gateway does not substitute another model. With an image,
the name is resolved before the call, since the image check needs the listed id. Embeddings take Bedrock embedding model ids only, see the
[Usage Guide](./docs/Usage.md#embedding-api).

### Can I run this locally

Yes. With AWS credentials in your environment and an API key of your choice, run under the `src` folder:

```bash
API_KEY=<any key> AWS_REGION=<region> uvicorn api.app:app --host 0.0.0.0 --port 8080
```

The API base url should look like `http://localhost:8080/api/v1`. See [Configuration](#configuration) for the other settings.

### Any performance sacrifice or latency increase by using the proxy APIs

Compared with direct AWS SDK calls, the proxy architecture will add some latency. The default API Gateway + Lambda deployment provides good streaming performance with Lambda response streaming.

For lowest latency on streaming responses, consider the ALB + Fargate deployment option which eliminates cold starts and provides consistent performance.

### Any plan to support Bedrock custom models?

Fine-tuned models and models with Provisioned Throughput are currently not supported. You can clone the repo and make the customization if needed.

### How to upgrade?

For the API Gateway + Lambda stack, build the image from the current commit and deploy it through the stack:

```bash
# Creates a change set to review without applying it
AWS_REGION=<region> STACK_NAME=<stack name> scripts/deploy-lambda.sh --preview
# Builds, pushes and deploys
AWS_REGION=<region> STACK_NAME=<stack name> scripts/deploy-lambda.sh
```

The script builds only a commit whose CI run succeeded on GitHub (checked with the `gh` CLI in the `fork` remote's
repository, or `origin`'s, or `CI_REPO`); push the commit and wait for CI first, or set `ALLOW_UNVERIFIED=1` to
skip the check. Uncommitted changes to `src/` or the template are not covered by CI either, so they need
`ALLOW_DIRTY=1` and `ALLOW_UNVERIFIED=1`. It tags the image with the git commit and build time, pins
`ContainerImageUri` to the pushed digest, applies the current template and keeps every other parameter's value
(`aws cloudformation deploy` uses the stack's current value for each parameter not passed). Pass overrides with
`PARAMETERS="Key=Value ..."`.

The script sets the ECR repository to immutable tags and a lifecycle policy that keeps the newest
`ECR_KEEP_DEPLOYED` (default 10) deployed images and the newest `ECR_KEEP_IMAGES` (default 10) images overall.
After the stack update completes it adds a `deployed-<UTC time>` tag to the image the function runs (also for
rollbacks), and before each run it tags the image the stack runs if it has no such tag, so builds and
`--preview` runs cannot expire the running image or the earlier deployed ones. It replaces a lifecycle policy it
did not set with a notice that prints the old one. The policy ranks deployed images by push time, so the script
warns when a rolled-back image is older than the newest `ECR_KEEP_DEPLOYED` deployed images.
To roll back, redeploy an earlier image by digest, which skips the build and the CI check (images are tagged
with their commit, and deployed ones with `deployed-*`, in ECR). Uncommitted template changes still need
`ALLOW_UNVERIFIED=1`:

```bash
AWS_REGION=<region> IMAGE_URI=<account>.dkr.ecr.<region>.amazonaws.com/bedrock-proxy-api@sha256:<digest> \
  scripts/deploy-lambda.sh --preview
```

After the deploy the script calls `GET <APIBaseUrl>/models` without a key and expects the application's 401 in
the OpenAI error format, which shows API Gateway routes to the new image and that it read its settings and API
key secret. Any other answer (API Gateway's own 403 for an unrouted path included) fails the script and prints
the `IMAGE_URI=...` command that rolls back to the image the stack ran before; that keeps the deployed template.

Rebuilding an old commit does not reproduce its image exactly, because the build applies the latest OS patches.

Parameters added to the template since the stack was created take their template defaults on the first run.
If you set the matching environment variables on the function by hand (for example `ENABLE_IMAGE_URL_FETCH`),
check them with `aws lambda get-function-configuration` first and pass them through `PARAMETERS`, because a
stack update replaces the function's whole environment.

For the Fargate stack, push a new image with `scripts/push-to-ecr.sh` (its default tag is unique), then update the stack
with the new `ContainerImageUri`. A deployment whose tasks fail to start is rolled back automatically. The
Fargate stack has no request throttling or alarms; restrict who can reach the ALB (its security group) if the
key could leak.

### Account guardrails

[`deployment/AccountGuardrails.template`](deployment/AccountGuardrails.template) is a separate, optional stack
for the account the gateway runs in: a monthly cost budget (`MonthlyBudgetUsd`) that emails `AlertEmail` at 80%
and 100% of actual spend and when the forecast exceeds it, an IAM Access Analyzer for unintended external
access, and the account's API Gateway CloudWatch Logs role that `EnableAccessLogs` needs
(`CreateApiGatewayLogsRole`, default `true`; set `false` if another stack already owns `AWS::ApiGateway::Account`
in the Region). The budget is account-wide while the analyzer and the logs role are per Region, so deploy it in
one Region; in another Region where you enable access logs, set the account's API Gateway CloudWatch Logs role
there yourself:

```bash
aws cloudformation deploy --region <region> --stack-name AccountGuardrails \
  --template-file deployment/AccountGuardrails.template --capabilities CAPABILITY_IAM \
  --parameter-overrides AlertEmail=<email> MonthlyBudgetUsd=<amount>
```

## Configuration

The application reads these environment variables. The templates set most of them from their parameters.

| Variable | Default | Description |
|---|---|---|
| `API_KEY_SECRET_ARN` | | Secrets Manager secret holding `{"api_key": "..."}`. `API_KEY_SECRET_ARN` or `API_KEY` is required. |
| `API_KEY` | | The API key itself, for local runs |
| `AWS_REGION` | `us-west-2` | Region used for Bedrock calls |
| `API_ROUTE_PREFIX` | `/api/v1` | Path prefix of the API routes |
| `ENABLE_CROSS_REGION_INFERENCE` | `true` | List system-defined inference profiles as models; `false` also rejects them in chat requests (embeddings take ids as given) |
| `ENABLE_APPLICATION_INFERENCE_PROFILES` | `true` | List application inference profiles as models; `false` also rejects them in chat requests (embeddings take ids as given) |
| `ENABLE_PROMPT_CACHING` | `false` | Add cache points for models that support prompt caching |
| `PROMPT_CACHE_TTL` | `5m` | Cache point TTL, `5m` or `1h` (Claude 4.5 and later) |
| `ENABLE_IMAGE_URL_FETCH` | `true` | Allow remote http(s) image URLs |
| `IMAGE_URL_ALLOWED_HOSTS` | | Comma-separated hosts remote image URLs may point at |
| `IMAGE_URL_MAX_SIZE_MB` | `10` | Maximum size of a fetched image |
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins; empty allows none. Both templates set it from `AllowedOrigins` (default `*`). |
| `ENABLE_TOKEN_METRICS` | `false` | Write per-call token counts as CloudWatch EMF lines to stdout, see [Token metrics and alarm](#token-metrics-and-alarm) |
| `TOKEN_METRICS_NAMESPACE` | `BedrockAccessGateway` | CloudWatch namespace of the token metrics |
| `BILLING_SERVICES` | `Amazon Bedrock Service,Amazon Bedrock` | Cost Explorer services counted by `GET /billing/bedrock` |
| `BILLING_TAG` | | Cost allocation tag (`key=value`) on the gateway's role for `tagged=true`; the Lambda template sets it from `CostTagKey`/`CostTagValue` |
| `DEBUG` | `false` | Log requests and responses, including prompts. Do not enable with sensitive data. |

Boolean settings accept `true`/`false` (also `1`/`0`, `yes`/`no`, `on`/`off`); any other value stops the application at startup.

## Development

```bash
pip install -r requirements-dev.txt   # or: uv pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest
cfn-lint deployment/*.template
shellcheck scripts/*.sh               # a system tool: brew install shellcheck, apt install shellcheck
pre-commit install                    # ruff, detect-private-key and gitleaks on each commit
```

The tests replace the AWS clients with mocks and never call AWS. CI runs the same commands on pushes to `main`
and on pull requests, with a coverage floor of 93% and `pip-audit` on the pinned dependencies. It also builds
both images and checks that they answer `/health`, and reports (without failing) cfn-guard findings against the
Well-Architected rules of the AWS Guard Rules Registry. Dependabot proposes pip, Docker and GitHub Actions
updates weekly. CI also checks that `src/requirements.txt` is what `src/requirements.in` resolves to, scans
the history with gitleaks and lints the workflows with actionlint, and runs weekly as well.

Runtime dependencies are declared in [`src/requirements.in`](src/requirements.in) and locked, transitive
dependencies included, in `src/requirements.txt`. After changing `requirements.in`, regenerate the lock with the
command at the top of that file.

### Supporting a new model family

Per-model request rules (sampling parameters, thinking, assistant prefill, tool choice, prompt caching) live in
[`src/api/models/model_rules.py`](src/api/models/model_rules.py). Claude models are matched by family and version,
and a version newer than every rule inherits the newest rules. To support a model that behaves differently, call it
directly through the Converse API to find what it accepts, add a row to
[`test/test_model_rules.py`](test/test_model_rules.py), then update `model_rules.py` until the test passes.

## Security

See the [Security Guide](./docs/Security.md) for how to enable HTTPS on the ALB and how to configure the
controls around remote image URL fetching in the multimodal API. If you deployed an image built before
the current fetch checks, read [If you deployed an earlier version](./docs/Security.md#if-you-deployed-an-earlier-version).

To report a security issue, see [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications).

## License

This library is licensed under the MIT-0 License. See the LICENSE file.
