import hmac
import json
from typing import Annotated

import boto3
from botocore.exceptions import ClientError
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api import setting

# Read once at startup; a rotated key takes effect when new instances start.
if setting.API_KEY_SECRET_ARN:
    sm = boto3.client("secretsmanager")
    try:
        response = sm.get_secret_value(SecretId=setting.API_KEY_SECRET_ARN)
        api_key = json.loads(response["SecretString"])["api_key"]
    except ClientError as e:
        raise RuntimeError("Unable to retrieve API KEY, please ensure the secret ARN is correct") from e
    except (KeyError, TypeError, json.JSONDecodeError):
        # The secret value itself is deliberately not chained into the traceback.
        raise RuntimeError('Please ensure the secret is a JSON string with an "api_key" field') from None
elif setting.API_KEY:
    api_key = setting.API_KEY
else:
    raise RuntimeError("API Key is not configured. Please set up your API Key.")

security = HTTPBearer()


async def api_key_auth(
    credentials: Annotated[HTTPAuthorizationCredentials, Depends(security)],
):
    # Constant-time comparison so response timing does not reveal the key.
    if not hmac.compare_digest(credentials.credentials.encode(), api_key.encode()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API Key")
