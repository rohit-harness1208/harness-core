from typing import List, Optional

from pydantic import BaseModel, Field


class HcpData(BaseModel):
    """Individual HCP data for territory validation"""

    hcp_mdm_id: str = Field(..., description="HCP MDM ID (acme ID)")
    hcp_name: Optional[str] = Field(None, description="HCP name (optional)")


class HcpTerritoryValidationRequest(BaseModel):
    """Request model for validating HCPs in user territory"""

    provider_user_id: str = Field(
        ..., description="Provider user ID (TAM user ID / unix_id)"
    )
    hcps: List[HcpData] = Field(..., description="List of HCPs to validate")


class InvalidHcpDetail(BaseModel):
    """Details about an invalid HCP not in user's territory"""

    mdm_id: str = Field(..., description="HCP MDM ID")
    name: str = Field(..., description="HCP name")


class HcpTerritoryValidationResponse(BaseModel):
    """Response model for HCP territory validation"""

    valid_hcp_ids: List[str] = Field(
        ..., description="List of HCP MDM IDs that are in user's territory"
    )
    invalid_hcp_ids: List[str] = Field(
        ..., description="List of HCP MDM IDs that are not in user's territory"
    )
    invalid_hcp_details: List[InvalidHcpDetail] = Field(
        ...,
        description="List of details for HCPs not in territory (mdm_id and name)",
    )
    navigation: Optional[str] = Field(
        None,
        description="Crm CRM dashboard URL (only present when invalid HCPs are found)",
    )
    error: Optional[str] = Field(
        None, description="Error message if validation couldn't be performed"
    )
