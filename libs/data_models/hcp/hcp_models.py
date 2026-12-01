from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class HCPListItem(BaseModel):
    hcp_mdm_id: int
    hcp_name: str
    hcp_first_name: Optional[str] = None
    hcp_last_name: Optional[str] = None
    primary_specialty: Optional[str] = None
    site_name: Optional[str] = None
    last_interaction_date: Optional[str] = None
    # MSL-only; left None for TAM so the publication metric stays persona-scoped.
    publication_count: Optional[int] = None


class SiteListItem(BaseModel):
    site_mdm_id: int
    site_name: str = ""
    site_address_1: str = ""
    site_city: str = ""
    site_state: str = ""
    site_zip: str = ""
    site_type: Optional[str] = None
    site_sub_type: Optional[str] = None
    corp_name: Optional[str] = None
    account_priority: Optional[str] = None
    total_number_of_hcp: Optional[int] = None
    number_of_unique_patients_diagnosed: Optional[int] = None
    genentech_discount_program_eligible_flag: Optional[str] = None
    # MSL-only; left None for TAM so the publication metric stays persona-scoped.
    publication_count: Optional[int] = None


class HCPInteractionHistoryEntry(BaseModel):
    crm_call_detail_id: Optional[str] = None
    crm_call_discussion_id: Optional[str] = None
    crm_call_notes: Optional[str] = None
    crm_call_topic: Optional[str] = None
    crm_gt_area_of_focus: Optional[str] = None
    crm_gt_tam_discussion_topics: Optional[str] = None
    crm_product_name: Optional[str] = None
    crm_product_indication: Optional[str] = None


class HCPInteractionHistoryItem(BaseModel):
    interaction_id: str
    session_id: Optional[str] = None
    is_harness_logged: bool = False
    crm_call_id: Optional[str] = None
    crm_parent_call_id: Optional[str] = None
    crm_call_name: Optional[str] = None
    hcp_mdm_id: Optional[str] = None
    hcp_name: Optional[str] = None
    crm_call_datetime: Optional[str] = None
    call_date: Optional[str] = None
    crm_call_status: Optional[str] = None
    crm_user_id: Optional[str] = None
    crm_user_name: Optional[str] = None
    crm_position_name: Optional[str] = None
    crm_field_force_name: Optional[str] = None
    crm_ecosystem_code: Optional[str] = None
    crm_ecosystem_name: Optional[str] = None
    crm_flag_person_account: Optional[bool] = None
    therapeutic_area: Optional[str] = None
    call_gt_external_id: Optional[str] = None
    crm_products: List[str] = Field(default_factory=list)
    crm_product_indications: List[str] = Field(default_factory=list)
    crm_call_topics: List[str] = Field(default_factory=list)
    crm_gt_areas_of_focus: List[str] = Field(default_factory=list)
    crm_gt_tam_discussion_topics: List[str] = Field(default_factory=list)
    crm_call_notes: List[str] = Field(default_factory=list)
    row_count: int = 0
    entries: List[HCPInteractionHistoryEntry] = Field(default_factory=list)


# --- Site Detail ---


class SiteCorpInfo(BaseModel):
    corp_mdm_id: Optional[int] = None
    corp_name: str = ""
    corp_address_1: str = ""
    corp_address_2: str = ""
    corp_city: str = ""
    corp_state: str = ""
    corp_zip: str = ""
    corp_type: Optional[str] = None
    corp_sub_type: Optional[str] = None


class SitePublicationSummary(BaseModel):
    total_publications: Optional[int] = None
    lupus_nephritis_publications: Optional[int] = None
    clinical_trial_publications: Optional[int] = None
    hcps_with_publications: Optional[int] = None
    latest_publication_date: Optional[str] = None
    latest_publication_title: Optional[str] = None
    latest_publication_journal: Optional[str] = None


class SiteMetrics(BaseModel):
    account_priority: Optional[str] = None
    number_of_unique_patients_diagnosed: Optional[int] = None
    number_of_unique_standard_therapy_patients: Optional[int] = None
    number_of_unique_advanced_therapy_patients: Optional[int] = None
    number_of_all_rheums: Optional[int] = None
    number_of_all_nephs: Optional[int] = None
    total_number_of_hcp: Optional[int] = None
    benlysta_sc: Optional[int] = None
    benlysta_iv: Optional[int] = None
    rtx_or_biosimilars: Optional[int] = None
    saphnelo: Optional[int] = None
    genentech_discount_program_eligible_flag: Optional[str] = None
    actemra_target_flag: Optional[str] = None
    actemra_iv_sc_sales_2h25: Optional[str] = None
    actemra_iv_sales_2h25: Optional[str] = None
    actemra_sc_sales_2h25: Optional[str] = None
    actemra_iv_ms_q4_25: Optional[str] = None
    actemra_sc_ms_q4_25: Optional[str] = None


class SiteDetailResponse(BaseModel):
    site_mdm_id: int
    site_name: str = ""
    site_address_1: str = ""
    site_address_2: str = ""
    site_city: str = ""
    site_state: str = ""
    site_zip: str = ""
    site_type: Optional[str] = None
    site_sub_type: Optional[str] = None
    site_latitude: Optional[float] = None
    site_longitude: Optional[float] = None
    site_ecosystem_code: str = ""
    site_ecosystem_name: str = ""
    corp_info: SiteCorpInfo = Field(default_factory=SiteCorpInfo)
    site_metrics: SiteMetrics = Field(default_factory=SiteMetrics)
    hcps: Dict[str, int] = Field(default_factory=dict)
    publication_summary: Optional[SitePublicationSummary] = None


# --- HCP Detail (grouped) ---


class HCPSiteInfo(BaseModel):
    site_mdm_id: Optional[int] = None
    site_name: str = ""
    site_address_1: str = ""
    site_city: str = ""
    site_state: str = ""
    site_zip: str = ""


class HCPAttributes(BaseModel):
    total_diagnosed_ln_patient_count: Optional[int] = None
    advanced_therapy_for_ln_patients_count: Optional[int] = None
    standard_therapy_for_ln_patients_count: Optional[int] = None
    genentech_discount_program_eligible: str = ""


class HCPPublicationListItem(BaseModel):
    publication_title: str = ""
    publication_date: Optional[str] = None
    journal_name: Optional[str] = None
    pub_url: Optional[str] = None


class HCPPublicationSummary(BaseModel):
    total_publications: Optional[int] = None
    lupus_nephritis_publications: Optional[int] = None
    clinical_trial_publications: Optional[int] = None
    latest_publication_date: Optional[str] = None
    latest_publication_title: Optional[str] = None
    latest_publication_journal: Optional[str] = None
    recent_publications: List[HCPPublicationListItem] = Field(default_factory=list)


class HCPCrmFocusArea(BaseModel):
    focus_name: str = ""
    se_id: Optional[str] = None
    source_system: Optional[str] = None


class HCPCrmMedicalEvent(BaseModel):
    event_name: str = ""
    event_start_date: Optional[str] = None
    event_end_date: Optional[str] = None
    event_type: Optional[str] = None
    event_country: Optional[str] = None
    event_city: Optional[str] = None
    position: Optional[str] = None
    talk_title: Optional[str] = None
    talk_title_translation: Optional[str] = None
    source_event_id: Optional[str] = None
    source_system: Optional[str] = None


class HCPCrmLinkData(BaseModel):
    focus_areas: List[HCPCrmFocusArea] = Field(default_factory=list)
    medical_events: List[HCPCrmMedicalEvent] = Field(default_factory=list)


class HCPAdditionalDetails(BaseModel):
    hcp_npi_number: Optional[int] = None
    hcp_type: str = ""
    hcp_sub_type: str = ""
    hcp_personas: str = ""
    hcp_gender: str = ""
    hcp_years_in_practice: Optional[int] = None
    hcp_address_1: str = ""
    hcp_address_2: str = ""
    hcp_city: str = ""
    hcp_state: str = ""
    hcp_zip: str = ""
    benlysta_sc: Optional[int] = None
    benlysta_iv: Optional[int] = None
    rtx_or_biosimilars: Optional[int] = None
    saphnelo: Optional[int] = None
    hcp_ecosystem_name: str = ""
    hcp_ecosystem_code: str = ""
    has_interaction_history: bool = False


class HCPDetailResponse(BaseModel):
    hcp_mdm_id: int
    hcp_name: str
    hcp_first_name: str = ""
    hcp_last_name: str = ""
    primary_specialty: str = ""
    secondary_specialty: str = ""
    site_info: HCPSiteInfo = Field(default_factory=HCPSiteInfo)
    hcp_attributes: HCPAttributes = Field(default_factory=HCPAttributes)
    primary_drivers: List[str] = Field(default_factory=list)
    barriers: List[str] = Field(default_factory=list)
    additional_details: HCPAdditionalDetails = Field(
        default_factory=HCPAdditionalDetails
    )
    publication_summary: Optional[HCPPublicationSummary] = None
    crm_link: HCPCrmLinkData = Field(default_factory=HCPCrmLinkData)
