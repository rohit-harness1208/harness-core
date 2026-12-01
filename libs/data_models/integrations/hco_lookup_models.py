"""
Data models for HCO Lookup API
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class HcoLookupRequest(BaseModel):
    """Request model for HCO lookup endpoint."""

    hcp_provider_ids: List[str] = Field(
        ...,
        description="List of HCP Crm Account IDs",
        min_items=1,
        example=["0015f00000UYP4kAAH", "0015f00000UYP4lAAH"],
    )


class HcoAddress(BaseModel):
    """HCO address information."""

    line_1: Optional[str] = Field(default=None, description="Address line 1")
    line_2: Optional[str] = Field(default=None, description="Address line 2")
    city: Optional[str] = Field(default=None, description="City")
    state: Optional[str] = Field(default=None, description="State")
    zip_code: Optional[str] = Field(default=None, description="ZIP code")
    full_address: Optional[str] = Field(default=None, description="Full address string")


class HcoInfo(BaseModel):
    """HCO information response."""

    hco_id: str = Field(..., description="HCO Crm Account ID")
    hco_name: Optional[str] = Field(default=None, description="HCO name")
    address: HcoAddress = Field(..., description="HCO address details")
    crm_address_id: Optional[str] = Field(default=None, description="CRM address ID")
    call_date: Optional[str] = Field(default=None, description="Most recent call date")


class HcoLookupResponse(BaseModel):
    """Response model for HCO lookup endpoint."""

    hcos: List[HcoInfo] = Field(..., description="List of unique HCOs")
    total_count: int = Field(..., description="Total number of unique HCOs found")
