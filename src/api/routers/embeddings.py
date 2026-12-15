from typing import Annotated

from fastapi import APIRouter, Body, Depends
from starlette.concurrency import run_in_threadpool

from api.auth import api_key_auth
from api.models.bedrock import get_embeddings_model
from api.schema import EmbeddingsRequest, EmbeddingsResponse

router = APIRouter(
    prefix="/embeddings",
    dependencies=[Depends(api_key_auth)],
)


@router.post("", response_model=EmbeddingsResponse)
async def embeddings(
    embeddings_request: Annotated[
        EmbeddingsRequest,
        Body(
            examples=[
                {
                    "model": "amazon.titan-embed-text-v2:0",
                    "input": ["Your text string goes here"],
                }
            ],
        ),
    ],
):
    # Raises a 400 for a model without an embeddings adapter.
    model = get_embeddings_model(embeddings_request.model)
    # boto3 calls block, so run them off the event loop.
    return await run_in_threadpool(model.embed, embeddings_request)
