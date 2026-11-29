from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import Field

from backend.phase3_api import CalculationInput, DEFAULT_SEED, Seed
from backend.tools.dual_verify import verify_case
from backend.tools.flipper import compare_conditions
from backend.tools.labs import power_lab

router = APIRouter(prefix="/api", tags=["Phase 5"])


class PowerInput(CalculationInput):
    n: int = Field(default=25, ge=1, le=10000)
    alpha: float = Field(default=.05, gt=0, lt=1)
    effect: float = Field(default=.4, ge=-5, le=5)
    alternative: Literal["two-sided", "greater", "less"] = "two-sided"
    compare: bool = True
    sigma_known: bool = True


class DistributionInput(CalculationInput):
    case: Literal["square_transform", "exponential_extrema"]
    threshold: float = 1.0
    rate: float = Field(default=1.0, gt=0)
    n: int = Field(default=2, ge=1, le=100)
    statistic: Literal["min", "max"] = "min"
    n_trials: int = Field(default=50000, ge=1, le=200000)
    seed: Seed = DEFAULT_SEED


class FlipperInput(CalculationInput):
    group: Literal["sampling", "alarm", "interval", "test"]
    params: dict = Field(default_factory=dict, max_length=16)


@router.post("/tools/flipper")
def flipper(data: FlipperInput):
    try:
        return compare_conditions(data.group, data.params)
    except (TypeError, ValueError) as error:
        raise HTTPException(422, str(error)) from error


@router.post("/labs/power")
def power(data: PowerInput):
    try:
        return power_lab(**data.model_dump())
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@router.post("/labs/distribution")
def distribution(data: DistributionInput):
    parameters = {"threshold": data.threshold}
    if data.case == "exponential_extrema":
        parameters.update(n=data.n, rate=data.rate, statistic=data.statistic)
    try:
        return verify_case(data.case, n_trials=data.n_trials, seed=data.seed, parameters=parameters)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
