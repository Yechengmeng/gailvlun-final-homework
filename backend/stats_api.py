"""Local endpoints for the statistical decision compass and CSV calculations."""

import json
from math import isfinite

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

from backend.tools.csv_statistics import CSVRequest, MAX_BYTES, analyze
from backend.tools.stats_compass import CompassRequest, decide


router = APIRouter(prefix="/api/tools")
# Each byte can use up to six characters when JSON escapes a CSV string.
MAX_JSON_BYTES = 6 * MAX_BYTES + 10_000


@router.post("/compass")
def compass(spec: CompassRequest):
    return decide(spec)


@router.post("/csv-check", openapi_extra={"requestBody": {"required": True, "content": {
    "application/json": {"schema": CSVRequest.model_json_schema()},
}}})
async def check_csv(request: Request):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_JSON_BYTES:
            raise HTTPException(422, "CSV 请求过大，请将文件控制在 1 MB 内。")
        body.extend(chunk)
    try:
        spec = CSVRequest.model_validate(json.loads(body))
    except (ValueError, RecursionError) as error:
        if isinstance(error, ValidationError):
            first = error.errors(include_url=False, include_input=False, include_context=False)[0]
            field = first["loc"][0] if first["loc"] else "JSON"
            if field == "csv" and first["type"] == "string_too_long":
                raise HTTPException(422, f"CSV 最多 {MAX_BYTES:,} 字节。") from None
            raise HTTPException(422, f"请检查字段 {field} 的类型、范围或取值。") from None
        raise HTTPException(422, "CSV 请求需要有效的 JSON。") from None

    try:
        result = await run_in_threadpool(analyze, spec)
    except ValueError as error:
        if isinstance(error, UnicodeError):
            raise HTTPException(422, "CSV 内容必须是有效的 UTF-8 文本。") from None
        raise HTTPException(422, str(error)) from None
    except ArithmeticError:
        raise HTTPException(422, "数据或参数超出浮点计算范围，请调整数据单位或参数。") from None
    if not _finite_numbers(result):
        raise HTTPException(422, "数据或参数超出浮点计算范围，请调整数据单位或参数。")
    return result


def _finite_numbers(value) -> bool:
    if isinstance(value, float):
        return isfinite(value)
    if isinstance(value, dict):
        return all(map(_finite_numbers, value.values()))
    if isinstance(value, (list, tuple)):
        return all(map(_finite_numbers, value))
    return True
