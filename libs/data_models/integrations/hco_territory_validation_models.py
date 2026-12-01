from typing import List, Optional

from pydantic import BaseModel, Field


class HcoTerritoryValidationRequest(BaseModel):
    """Request model for validating HCOs in user territory"""

    provider_user_id: str = Field(
        ..., description="Provider user ID (TAM user ID / unix_id)"
    )
    hco_provider_ids: List[str] = Field(
        ...,
        description="List of HCO Crm Account IDs to validate against TAM territory",
    )


class HcoTerritoryValidationResponse(BaseModel):
    """Response model for HCO territory validation"""

    aligned: bool = Field(
        ..., description="True if at least one HCO is aligned to the TAM's territory"
    )
    aligned_hco_ids: List[str] = Field(
        ..., description="List of HCO Crm Account IDs aligned to the TAM's territory"
    )
    aligned_hco_names: List[str] = Field(
        ..., description="List of HCO names aligned to the TAM's territory"
    )
    error: Optional[str] = Field(
        None, description="Error message if validation couldn't be performed"
    )
    navigation: Optional[str] = Field(
        None, description="URL to navigate to Crm CRM when HCOs are not aligned"
    )
