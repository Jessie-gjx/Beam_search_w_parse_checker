import asyncio
from typing import Any

from fastapi import HTTPException
from pydantic import BaseModel, Field
from src.payload_models import VERSION_PAYLOAD_MODELS
from src.v1.index import run_v1
from src.v2.index import run_v2


class RequestBody(BaseModel):
    version: int = Field(..., description="Version of the request")
    payload: Any = Field(..., description="Payload data for the request")


async def main(request: Any = None):
    result = None
    try:
        validated_request = RequestBody(**(request or {}))

        version_payload_model = VERSION_PAYLOAD_MODELS.get(validated_request.version)

        if not version_payload_model:
            return {
                "status": "error",
                "message": "Invalid version",
                "result": None,
            }

        payload = version_payload_model(**validated_request.payload)

        match validated_request.version:
            case 1:
                result = await run_v1(payload)
            case 2:
                result = await run_v2(payload)

    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "result": None,
        }

    return {
        "status": "success",
        "result": result,
        "message": "Generation completed successfully",
    }
