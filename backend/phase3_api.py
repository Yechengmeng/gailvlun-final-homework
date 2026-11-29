from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.storage import Store
from backend.tools.dual_verify import BAYES_PARAMETERS, MAX_NORMAL_DRAWS, MAX_TRIALS
from backend.tools.labs import CI_GROUPS, bayes_update, confidence_interval_coverage, mastery_density, monty_hall, quantile
from backend.tools.textbook import get_item


Degrees = Annotated[int, Field(ge=1, le=2**31 - 1)]
Probability = Annotated[float, Field(ge=0, le=1)]
Trials = Annotated[int, Field(ge=1, le=MAX_TRIALS)]
Seed = Annotated[int, Field(ge=0, le=2**63 - 1)]
DEFAULT_SEED = 20_261_128


class CalculationInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class QuantileInput(CalculationInput):
    distribution: Literal["z", "t", "chi2", "f"]
    operation: Literal["critical", "cdf"]
    side: Literal["upper", "lower", "two"]
    value: float
    df: Degrees | None = None
    df1: Degrees | None = None
    df2: Degrees | None = None


class BayesInput(CalculationInput):
    prior: Probability = BAYES_PARAMETERS["prior"]
    sensitivity: Probability = BAYES_PARAMETERS["sensitivity"]
    false_positive_rate: Probability = BAYES_PARAMETERS["false_positive_rate"]
    n_trials: Trials = 50_000
    seed: Seed = DEFAULT_SEED
    compare: bool = False


class MontyHallInput(CalculationInput):
    rule: Literal["informed", "random_goat"] = "informed"
    n_trials: Trials = 10_000
    seed: Seed = DEFAULT_SEED


class CoverageInput(CalculationInput):
    n: int = Field(default=8, ge=2, le=MAX_NORMAL_DRAWS // CI_GROUPS)
    confidence: float = Field(default=0.95, gt=0, lt=1)
    variance_known: bool = False
    counterfactual: Literal["none", "z", "wrong_df", "biased_variance"] = "none"
    seed: Seed = DEFAULT_SEED
    mean: float = 0.0
    sigma: float = Field(default=1.0, gt=0)


def phase3_router(store: Store):
    router = APIRouter(prefix="/api", tags=["Phase 3"])

    @router.post("/tools/quantile")
    def calculate_quantile(data: QuantileInput):
        try:
            return quantile(**data.model_dump())
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @router.post("/labs/bayes")
    def run_bayes(data: BayesInput):
        try:
            return bayes_update(**data.model_dump())
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @router.post("/labs/monty-hall")
    def run_monty_hall(data: MontyHallInput):
        return monty_hall(**data.model_dump())

    @router.post("/labs/ci-coverage")
    def run_coverage(data: CoverageInput):
        try:
            return confidence_interval_coverage(**data.model_dump())
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @router.get("/mastery/{knowledge_id}/density")
    def get_mastery_density(knowledge_id: str):
        if get_item(knowledge_id) is None:
            raise HTTPException(404, "知识点不存在。")
        mastery = store.get_mastery(knowledge_id)
        return {"knowledge_id": knowledge_id, "points": mastery_density(mastery["alpha"], mastery["beta"])}

    return router
