from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class PostCallExportRequestModels(BaseModel):
    type: str
    provider: str
    session_id: str


class Coordinates(BaseModel):
    latitude: Optional[float]
    longitude: Optional[float]


class Address(BaseModel):
    line_1: Optional[str]
    line_2: Optional[str]
    line_3: Optional[str]
    co_ordinates: Optional[Coordinates] = None
    zip_code: Optional[str]
    state: Optional[str]
    country: Optional[str]


class ProviderSiteInfo(BaseModel):
    crm_address_id: Optional[str]
    hco_account_id: Optional[str]
    address: Optional[Address]
    location_type: Optional[str]


class SiteInfo(BaseModel):
    site_id: Optional[str]
    provider_site_info: Optional[ProviderSiteInfo]


class AccountInfo(BaseModel):
    account_id: Optional[str]
    name: Optional[str] = ""


class ProviderAccountInfo(BaseModel):
    provider_account_id: Optional[str]


class HCOInfo(BaseModel):
    is_primary: bool
    mode_of_interaction: Optional[str]
    account_info: Optional[AccountInfo]
    provider_account_info: Optional[ProviderAccountInfo]
    site_info: Optional[SiteInfo]


class DiscussedProduct(BaseModel):
    product_description: Optional[str]
    parent_product_id: Optional[str]
    product_id: Optional[str]
    topic: Optional[str]


class Discussion(BaseModel):
    conversation: Optional[str]


class HCPInfo(BaseModel):
    is_primary: bool
    account_info: Optional[AccountInfo]
    provider_account_info: Optional[ProviderAccountInfo]
    mode_of_interaction: Optional[str]
    site_info: Optional[SiteInfo]
    discussed_product: Optional[DiscussedProduct]
    discussion: Optional[Discussion]


class TAMInfo(BaseModel):
    is_primary: bool
    account_id: Optional[str]
    name: Optional[str] = ""
    provider_account_id: Optional[str]


class Entity(BaseModel):
    type: str
    level: int
    info: List[Dict[str, Any]]


class PostCallExportResponse(BaseModel):
    status: str
    call_date_time: Optional[str]
    post_call_duration: Optional[str]
    provider: str
    entities: List[Entity]
