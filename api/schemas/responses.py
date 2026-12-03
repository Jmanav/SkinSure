from pydantic import BaseModel, Field

from api.schemas.predictions import (
    ClinicalSummary,
    DiseaseClass,
    Predictions,
    ScreeningStatus,
    Severity,
)


class TreatmentInfo(BaseModel):
    general_info: str = ""
    common_treatments: list[str] = Field(default_factory=list)
    when_to_see_doctor: str = ""
    sources_used: list[str] = Field(default_factory=list)
    disclaimer: str = "This is general information only. Please consult a dermatologist."


class TreatmentInfoRequest(BaseModel):
    condition: DiseaseClass
    severity: Severity


class PredictResponse(BaseModel):
    ''' What POST /predict returns. Deliberately omits patient_name, the raw XAI data and the
    internal triage rule log; predictions are only included when a result is actually shown.'''
    status: ScreeningStatus
    summary: ClinicalSummary | None = None          # only when status == completed
    predictions: Predictions | None = None          # only when status == completed
    messages: list[str] = Field(default_factory=list)  # why a photo was rejected / needs a retake
    warnings: list[str] = Field(default_factory=list)
    escalated: bool = False                         # a safety rule raised the LLM's severity
    degraded: bool = False                           # template fallback was used instead of LLM
    treatment_advice_allowed: bool = False
    treatment_info: TreatmentInfo | None = None     # only when treatment_advice_allowed
