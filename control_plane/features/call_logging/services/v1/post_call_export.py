"""Copied from
``integrations/services/post_call_export/post_call_export_service.py``.
Changes: ``SessionService`` calls go through ``Conversations``; ``User`` is the
auth copy; the mapping repository is this feature's store (one transaction per
call); the v1 Crm SDK and config are ``connectors.crm.crm.v1``.
``HTTPException`` / ``Request`` stay as today (architecture web-framework list:
v1, removed when the client moves to v2).
"""

from __future__ import annotations

import re
import time
import zoneinfo
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

import pandas as pd
from fastapi import HTTPException, Request
from libs.commons.user_agent import is_mobile_device
from libs.data_models.integrations.hcp_territory_validation_models import (
    HcpData,
    HcpTerritoryValidationRequest,
)
from libs.data_models.integrations.post_call_export_models import (
    PostCallExportRequestModels,
    PostCallExportResponse,
)
from libs.database import user_repository
from libs.database.marketplace_repository import MarketplaceRepository
from libs.database.sync_session import SyncSessionLocal
from libs.logging.logging import get_logger
from libs.sentry import (
    add_breadcrumb,
    capture_exception,
)

from control_plane.auth import User
from control_plane.connectors.crm.crm.v1.crm_sdk import get_crm_sdk
from control_plane.events.sentry import capture_message
from control_plane.features.call_logging.services.stores import (
    external_crm_mappings as external_crm_mapping_repository,
)
from control_plane.features.call_logging.services.v1.hco_lookup import HcoLookupService
from control_plane.features.call_logging.services.v1.post_call_logging_constants import (
    MSL_PRODUCT_AND_DETAIL_PRODUCT_GROUP_MAPPING,
    PRODUCT_AND_DETAIL_PRODUCT_GROUP_MAPPING,
)
from control_plane.features.call_logging.services.v1.slack_notifier import (
    PostCallSlackNotifier,
)
from control_plane.features.call_logging.services.v1.utils import (
    download_csv_from_s3,
    sanitize_id,
)
from control_plane.features.call_logging.services.v1.validate_post_call_session import (
    validate_and_get_session,
)
from control_plane.features.call_logging.services.v1.crm_post_call import (
    AttendeeType,
    CallChannel,
    CallStatus,
    CallType,
    PostCallRequest,
    get_session_detailed_records,
    log_post_call,
)
from control_plane.features.conversations import Conversations

logger = get_logger(__name__)


class PostCallExportService:
    MSL_NO_PRODUCT_DISCUSSION = "No Product Discussed"
    MSL_HCP_LEVEL_CALL_RECORD_TYPE_ID = "0125f000000HSEfAAO"
    MSL_HCP_LEVEL_DISCUSSION_RECORD_TYPE_ID = "0125f000000HSEbAAO"

    PERSONA_CRM_CONFIG = {
        "tam": {
            "user_mapping_type": "TAM",
            "territory_mapping_type": "TAM_TERRITORY",
            "call_record_type_mapping_type": "TAM_CALL_RECORD_TYPE_PROFILE",
            "call_discussion_record_type_mapping_type": "TAM_CALL_DISCUSSION_RECORD_TYPE_ID",
            "entity_label": "TAM",
        },
        "msl": {
            "user_mapping_type": "MSL",
            "territory_mapping_type": "MSL_TERRITORY",
            "call_record_type_mapping_type": "MSL_CALL_RECORD_TYPE_PROFILE",
            "call_discussion_record_type_mapping_type": "MSL_CALL_DISCUSSION_RECORD_TYPE_ID",
            "entity_label": "MSL",
        },
    }

    @staticmethod
    def _normalize_persona(persona: Optional[str]) -> str:
        normalized = (persona or "tam").strip().lower()
        return (
            normalized
            if normalized in PostCallExportService.PERSONA_CRM_CONFIG
            else "tam"
        )

    @staticmethod
    def _get_persona_crm_config(persona: Optional[str]) -> Dict[str, str]:
        return PostCallExportService.PERSONA_CRM_CONFIG[
            PostCallExportService._normalize_persona(persona)
        ]

    @staticmethod
    def _normalize_discussion_classification_key(value: Optional[str]) -> str:
        return re.sub(r"[^a-z0-9]+", "", (value or "").lower())

    @staticmethod
    def _normalize_discussion_classification_value(value: Any) -> str:
        if value is None:
            return ""

        raw_values = value if isinstance(value, list) else [value]
        for raw_value in raw_values:
            if raw_value is None:
                continue
            for candidate in str(raw_value).split(";"):
                normalized_value = candidate.strip()
                if normalized_value:
                    return normalized_value

        return ""

    @staticmethod
    def _first_discussion_classification_value(classification: dict, *keys: str) -> str:
        for key in keys:
            value = PostCallExportService._normalize_discussion_classification_value(
                classification.get(key)
            )
            if value:
                return value
        return ""

    @staticmethod
    def _has_discussion_classification_value(value: Any) -> bool:
        return bool(
            PostCallExportService._normalize_discussion_classification_value(value)
        )

    @staticmethod
    def _discussion_classification_product_names(
        classifications: Optional[list[dict]],
    ) -> list[str]:
        if not isinstance(classifications, list):
            return []

        product_names = []
        for classification in classifications:
            if not isinstance(classification, dict):
                continue
            product = (
                classification.get("product")
                or classification.get("product_description")
                or classification.get("product_name")
                or classification.get("brand")
            )
            if product:
                product_names.append(str(product))

        return list(dict.fromkeys(product_names))

    @staticmethod
    def _merge_discussion_classifications(
        discussed_products: list[dict],
        classifications: Optional[list[dict]],
        overwrite_existing: bool = True,
    ) -> list[dict]:
        if not isinstance(classifications, list) or not classifications:
            return discussed_products

        classifications_by_product = {}
        for classification in classifications:
            if not isinstance(classification, dict):
                continue
            product_names = [
                classification.get("product"),
                classification.get("product_description"),
                classification.get("product_name"),
                classification.get("brand"),
            ]
            for product_name in product_names:
                key = PostCallExportService._normalize_discussion_classification_key(
                    product_name
                )
                if key:
                    classifications_by_product[key] = classification

        merged_products = []
        for product in discussed_products:
            if not isinstance(product, dict):
                merged_products.append(product)
                continue

            product_keys = [
                product.get("product_description"),
                product.get("product_name"),
                product.get("brand"),
            ]
            classification = next(
                (
                    classifications_by_product.get(
                        PostCallExportService._normalize_discussion_classification_key(
                            product_key
                        )
                    )
                    for product_key in product_keys
                    if product_key
                ),
                None,
            )
            if not classification:
                merged_products.append(product)
                continue

            enriched_product = dict(product)
            activity = PostCallExportService._first_discussion_classification_value(
                classification,
                "activity",
                "activity__c",
                "Activity__c",
            )
            indication = PostCallExportService._first_discussion_classification_value(
                classification,
                "indication",
                "indication__c",
                "Indication__c",
            )
            medical_topic = (
                PostCallExportService._first_discussion_classification_value(
                    classification,
                    "medical_discussion_topic",
                    "gt_medical_discussion_topic__c",
                    "GT_Medical_Discussion_Topic__c",
                )
            )

            if activity and (
                overwrite_existing
                or not PostCallExportService._has_discussion_classification_value(
                    enriched_product.get("activity")
                )
            ):
                enriched_product["activity"] = activity
            if indication and (
                overwrite_existing
                or not PostCallExportService._has_discussion_classification_value(
                    enriched_product.get("indication")
                )
            ):
                enriched_product["indication"] = indication
            if medical_topic and (
                overwrite_existing
                or not PostCallExportService._has_discussion_classification_value(
                    enriched_product.get("medical_discussion_topic")
                )
            ):
                enriched_product["medical_discussion_topic"] = medical_topic
                if not enriched_product.get("topic"):
                    enriched_product["topic"] = medical_topic

            merged_products.append(enriched_product)

        return merged_products

    @staticmethod
    def _first_crm_picklist_value(value: Any) -> str:
        if value is None:
            return ""

        raw_values = value if isinstance(value, list) else str(value).split(";")
        for raw_value in raw_values:
            normalized_value = str(raw_value).strip()
            if normalized_value:
                return normalized_value
        return ""

    @staticmethod
    def _product_mapping_by_id(persona: Optional[str]) -> dict[str, dict]:
        persona = PostCallExportService._normalize_persona(persona)
        product_mapping = (
            MSL_PRODUCT_AND_DETAIL_PRODUCT_GROUP_MAPPING
            if persona == "msl"
            else PRODUCT_AND_DETAIL_PRODUCT_GROUP_MAPPING
        )
        return {
            product.get("product_id"): product
            for product in product_mapping
            if product.get("product_id")
        }

    @staticmethod
    def _is_discussion_record(record_data: dict) -> bool:
        return any(
            record_data.get(field) is not None
            for field in (
                "GT_Discussion__c",
                "Discussion_Topics__c",
                "Activity__c",
                "Indication__c",
                "GT_Medical_Discussion_Topic__c",
            )
        )

    @staticmethod
    def _discussion_record_sort_key(record_data: dict) -> tuple[int, str]:
        external_id = str(record_data.get("GT_External_ID__c") or "")
        if ":discussion_" in external_id or ":hcp_discussion_" in external_id:
            priority = 0
        elif ":parent_discussion_" in external_id:
            priority = 1
        else:
            priority = 2
        return priority, external_id

    @staticmethod
    def _get_discussed_products_from_crm_records(
        detailed_records: list[dict],
        persona: Optional[str],
    ) -> list[dict]:
        product_by_id = PostCallExportService._product_mapping_by_id(persona)
        products_by_key = {}
        is_msl = PostCallExportService._normalize_persona(persona) == "msl"

        discussion_records = []
        for record in detailed_records or []:
            if not isinstance(record, dict) or not record.get("success", False):
                continue
            record_data = record.get("detailed_data") or {}
            if isinstance(
                record_data, dict
            ) and PostCallExportService._is_discussion_record(record_data):
                discussion_records.append(record_data)

        for record_data in sorted(
            discussion_records, key=PostCallExportService._discussion_record_sort_key
        ):
            product_id = record_data.get("Product_vod__c")
            parent_product_id = record_data.get("Detail_Group_vod__c")
            if not product_id and not parent_product_id:
                continue

            mapping = product_by_id.get(product_id) or {}
            product_key = product_id or parent_product_id
            product = products_by_key.get(product_key)
            if not product:
                product = {
                    "product_description": mapping.get("product_name") or product_id,
                    "parent_product_id": parent_product_id
                    or mapping.get("detail_product_group_id"),
                    "product_id": product_id,
                    "detail_product_group_name": mapping.get(
                        "detail_product_group_name"
                    ),
                }
                products_by_key[product_key] = product

            activity = PostCallExportService._first_crm_picklist_value(
                record_data.get("Activity__c")
            )
            indication = PostCallExportService._first_crm_picklist_value(
                record_data.get("Indication__c")
            )
            medical_topic = PostCallExportService._first_crm_picklist_value(
                record_data.get("GT_Medical_Discussion_Topic__c")
                or record_data.get("Discussion_Topics__c")
            )

            if activity and not product.get("activity"):
                product["activity"] = activity
            if indication and not product.get("indication"):
                product["indication"] = indication
            if medical_topic:
                if is_msl:
                    if not product.get("medical_discussion_topic"):
                        product["medical_discussion_topic"] = medical_topic
                elif not product.get("topic"):
                    product["topic"] = medical_topic

        return list(products_by_key.values())

    @staticmethod
    def _get_user_persona(provider_user_id: Optional[str]) -> str:
        try:
            return PostCallExportService._normalize_persona(
                user_repository.get_persona_by_provider_user_id(provider_user_id or "")
            )
        except Exception as e:
            logger.error(f"Error resolving CRM persona for {provider_user_id}: {e}")
            return "tam"

    @staticmethod
    def _field_user_entity_type(persona: Optional[str]) -> str:
        return PostCallExportService._get_persona_crm_config(persona)["entity_label"]

    @staticmethod
    def _get_field_user_entity(entities: Dict[str, Any]):
        return entities.get("FIELD_USER") or entities.get("MSL") or entities.get("TAM")

    HCP_ADDRESS_FALLBACK_SOURCE = "hcp_account_fallback"

    @staticmethod
    def _address_has_required_fields(address_info: Optional[Dict[str, Any]]) -> bool:
        if not isinstance(address_info, dict):
            return False
        return all(
            address_info.get(field)
            for field in ("line_1", "line_3", "state", "zip_code")
        )

    @staticmethod
    def _provider_site_info_has_required_address(
        provider_site_info: Optional[Dict[str, Any]],
    ) -> bool:
        if not isinstance(provider_site_info, dict):
            return False
        return PostCallExportService._address_has_required_fields(
            provider_site_info.get("address")
        )

    @staticmethod
    def _get_provider_site_info(
        entity_info: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not isinstance(entity_info, dict):
            return {}
        site_info = entity_info.get("site_info") or {}
        if not isinstance(site_info, dict):
            return {}
        provider_site_info = site_info.get("provider_site_info") or {}
        return provider_site_info if isinstance(provider_site_info, dict) else {}

    @staticmethod
    def _is_hcp_address_fallback(
        provider_site_info: Optional[Dict[str, Any]],
    ) -> bool:
        if not isinstance(provider_site_info, dict):
            return False
        return (
            provider_site_info.get("address_source")
            == PostCallExportService.HCP_ADDRESS_FALLBACK_SOURCE
            and PostCallExportService._provider_site_info_has_required_address(
                provider_site_info
            )
        )

    @staticmethod
    async def _get_site_or_hcp_address_details(
        site_provider_account_id: Optional[str],
        hcp_provider_account_id: Optional[str],
        hco_provider_account_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        provider_site_info = None
        if site_provider_account_id:
            provider_site_info = await PostCallExportService.get_hco_address_details(
                site_provider_account_id
            )
        if PostCallExportService._provider_site_info_has_required_address(
            provider_site_info
        ):
            return provider_site_info

        if not hcp_provider_account_id:
            return provider_site_info

        hcp_address_info = await PostCallExportService.get_hco_address_details(
            hcp_provider_account_id,
            hco_provider_account_id,
        )
        if PostCallExportService._provider_site_info_has_required_address(
            hcp_address_info
        ):
            return {
                **hcp_address_info,
                "address_source": PostCallExportService.HCP_ADDRESS_FALLBACK_SOURCE,
            }

        return provider_site_info or hcp_address_info

    @staticmethod
    async def get_post_call_export_details(
        request: PostCallExportRequestModels,
        user: User,
        is_test: bool = False,
        test_session_metadata: Optional[Dict[str, Any]] = None,
        http_request: Optional[Request] = None,
    ):
        """
        Get post-call export details after validating session metadata.

        Args:
            request: PostCallExportRequestModels containing session_id, type, marketplace
            user: User for authentication
            is_test: If True, skip session validation and use test_session_metadata
            test_session_metadata: Pre-generated session metadata for testing

        Returns:
            Export details if validation passes

        Raises:
            HTTPException: If validation fails or export cannot proceed
        """
        try:
            overall_start = time.time()

            # Get session metadata
            step_start = time.time()
            if is_test and test_session_metadata:
                logger.info(
                    f"Using test session metadata for session {request.session_id}"
                )
                session_metadata = test_session_metadata
            else:
                session_metadata = await validate_and_get_session(
                    request.session_id, user
                )

            step_elapsed = time.time() - step_start
            print(f"[TIMING] Session validation took: {step_elapsed:.3f}s")

            if session_metadata.get("post_call_crm_logging_status") in [
                "drafted",
                "submitted",
            ]:
                return (
                    await PostCallExportService.get_post_call_export_details_from_crm(
                        request, user, http_request=http_request
                    )
                )

            # If validation passes, proceed with export logic
            field_user_id = session_metadata.get("tam_user_id")
            field_user_persona = PostCallExportService._get_user_persona(field_user_id)
            persona_config = PostCallExportService._get_persona_crm_config(
                field_user_persona
            )

            # Extract HCPs data from hcps array
            hcps = session_metadata.get("hcps", [])
            print(f"[TIMING] Processing {len(hcps)} HCPs")

            # Build HCP info list for all HCPs
            hcp_loop_start = time.time()
            hcp_info_list = []
            for idx, hcp in enumerate(hcps):
                hcp_start = time.time()
                hcp_corp_id = sanitize_id(
                    hcp.get("hcp_corp_id") or hcp.get("hcpCorpId")
                )
                hcp_site_id = sanitize_id(
                    hcp.get("hcp_site_id") or hcp.get("hcpSiteId")
                )
                hcp_mdm_id = sanitize_id(hcp.get("hcp_mdm_id") or hcp.get("hcpMdmId"))

                # Get HCP name from mapping table
                lookup_start = time.time()
                hcp_name = (
                    await PostCallExportService._get_hcp_name_from_mdm_id(
                        hcp_mdm_id,
                        session_metadata.get("tam_user_id"),
                    )
                    or hcp.get("hcp_name", "")
                    or hcp.get("hcpName", "")
                )
                print(
                    f"[TIMING]   HCP name lookup for {hcp_mdm_id}: {time.time() - lookup_start:.3f}s"
                )

                # Get provider account ID
                lookup_start = time.time()
                provider_hcp_account_id = (
                    await PostCallExportService.get_data_from_mapping_table(
                        hcp_mdm_id, "HCP"
                    )
                )
                print(
                    f"[TIMING]   HCP provider ID lookup: {time.time() - lookup_start:.3f}s"
                )

                # Get provider account ID for HCO (use first HCP's corp_id for HCO address)
                lookup_start = time.time()
                provider_account_id = (
                    await PostCallExportService.get_data_from_mapping_table(
                        hcp_site_id, "SITE"
                    )
                )
                print(
                    f"[TIMING]   HCO provider ID lookup: {time.time() - lookup_start:.3f}s"
                )

                hcp_info_list.append(
                    {
                        "hcp_mdm_id": hcp_mdm_id,
                        "hcp_name": hcp_name,
                        "hcp_site_id": hcp_site_id,
                        "hcp_corp_id": hcp_corp_id,
                        "provider_hcp_account_id": provider_hcp_account_id,
                        "provider_account_id": provider_account_id,
                        "is_primary": idx == 0,  # First HCP is primary
                    }
                )
                print(
                    f"[TIMING]   HCP {idx + 1} total processing: {time.time() - hcp_start:.3f}s"
                )

            hcp_loop_elapsed = time.time() - hcp_loop_start
            print(f"[TIMING] All HCPs processed in: {hcp_loop_elapsed:.3f}s")

            # Use the first HCP with CRM site/corp data as the HCO anchor.
            primary_hcp_data = next(
                (
                    hcp_data
                    for hcp_data in hcp_info_list
                    if hcp_data.get("hcp_site_id") and hcp_data.get("hcp_corp_id")
                ),
                hcp_info_list[0] if hcp_info_list else {},
            )
            primary_hcp_corp_id = primary_hcp_data.get("hcp_corp_id", "")
            primary_hcp_site_id = primary_hcp_data.get("hcp_site_id", "")

            # Get HCO from Crm Child_Account_vod__c (same source as dropdown)
            step_start = time.time()
            hcp_crm_ids = [
                h.get("provider_hcp_account_id")
                for h in hcp_info_list
                if h.get("provider_hcp_account_id")
            ]
            hcos_from_crm = []
            if hcp_crm_ids:
                hco_lookup_svc = HcoLookupService()
                hcos_from_crm = await hco_lookup_svc.get_hcos_for_hcps(
                    hcp_crm_ids,
                    persona=field_user_persona,
                )
            print(
                f"[TIMING] HCO lookup (Child_Account_vod__c) took: {time.time() - step_start:.3f}s"
            )
            hco_by_hcp_provider_id = {
                hcp_provider_id: hco.get("hco_id")
                for hco in hcos_from_crm
                for hcp_provider_id in hco.get("hcp_ids", [])
                if hcp_provider_id and hco.get("hco_id")
            }

            primary_provider_account_id = None
            hco_name = ""
            if hcos_from_crm:
                primary_hcp_provider_id = primary_hcp_data.get(
                    "provider_hcp_account_id"
                )
                primary_hco_id = hco_by_hcp_provider_id.get(primary_hcp_provider_id)
                primary_hco = None
                if primary_hco_id:
                    primary_hco = next(
                        (
                            hco
                            for hco in hcos_from_crm
                            if hco.get("hco_id") == primary_hco_id
                        ),
                        None,
                    )
                elif primary_hcp_provider_id and not hco_by_hcp_provider_id:
                    primary_hco = hcos_from_crm[0]

                if primary_hco:
                    primary_provider_account_id = primary_hco.get("hco_id")
                    hco_name = primary_hco.get("hco_name", "")

            # Get field user name
            step_start = time.time()
            field_user_name = await PostCallExportService._get_tam_name_from_unix_id(
                session_metadata.get("tam_user_id")
            )
            print(
                f"[TIMING] Field user name lookup took: {time.time() - step_start:.3f}s"
            )

            meeting_timezone = session_metadata.get("meeting_timezone")

            # Get meeting date and time from session metadata
            formatted_datetime, formatted_date = (
                PostCallExportService._validate_and_format_datetime(
                    session_metadata.get("meeting_start_time_utc"), meeting_timezone
                )
            )

            post_call_duration = session_metadata.get("meeting_duration_minutes")

            # Build HCO data
            step_start = time.time()
            hco_data = None

            # Get HCO address details
            address_start = time.time()
            hco_address_details = await PostCallExportService.get_hco_address_details(
                primary_provider_account_id
            )
            print(
                f"[TIMING] HCO address details lookup took: {time.time() - address_start:.3f}s"
            )

            hco_data = [
                {
                    "is_primary": True,
                    "mode_of_interaction": session_metadata.get("mode_of_interaction"),
                    "account_info": {
                        "account_id": primary_hcp_corp_id,
                        "name": hco_name,
                    },
                    "provider_account_info": {
                        "provider_account_id": primary_provider_account_id,
                    },
                    "site_info": {
                        "site_id": primary_hcp_site_id,
                        "provider_site_info": hco_address_details,
                    },
                }
            ]
            if (
                not primary_hcp_corp_id
                or not hco_name
                or not primary_provider_account_id
                or not PostCallExportService._provider_site_info_has_required_address(
                    hco_address_details
                )
            ):
                hco_data = []

            print(f"[TIMING] HCO data building took: {time.time() - step_start:.3f}s")

            # Build field user info
            step_start = time.time()
            field_user_provider_id = (
                await PostCallExportService.get_data_from_mapping_table(
                    session_metadata.get("tam_user_id"),
                    persona_config["user_mapping_type"],
                )
            )
            print(
                f"[TIMING] Field user provider ID lookup took: {time.time() - step_start:.3f}s"
            )

            # Build HCP entities with address lookups
            step_start = time.time()
            hcp_entities = []
            discussion_classifications = (
                session_metadata.get("post_call_discussion_classifications") or []
            )
            for hcp_data in hcp_info_list:
                addr_start = time.time()
                provider_site_info = (
                    await PostCallExportService._get_site_or_hcp_address_details(
                        hcp_data.get("provider_account_id"),
                        hcp_data.get("provider_hcp_account_id"),
                        hco_by_hcp_provider_id.get(
                            hcp_data.get("provider_hcp_account_id")
                        )
                        or primary_provider_account_id,
                    )
                )
                print(f"[TIMING]   HCP address lookup: {time.time() - addr_start:.3f}s")

                # Get discussed products from session brands (use detected brands; fallback in _get_discussed_products if empty)
                brands = session_metadata.get("brands") or []
                discussed_products = PostCallExportService._get_discussed_products(
                    brands,
                    persona=field_user_persona,
                    post_call_discussion_classifications=discussion_classifications,
                )

                hcp_entities.append(
                    {
                        "is_primary": hcp_data.get("is_primary"),
                        "account_info": {
                            "account_id": hcp_data.get("hcp_mdm_id"),
                            "name": hcp_data.get("hcp_name"),
                        },
                        "provider_account_info": {
                            "provider_account_id": hcp_data.get(
                                "provider_hcp_account_id"
                            ),
                            "name": hcp_data.get("hcp_name"),
                        },
                        "mode_of_interaction": session_metadata.get(
                            "mode_of_interaction"
                        ),
                        "site_info": {
                            "site_id": hcp_data.get("hcp_site_id"),
                            "provider_site_info": provider_site_info,
                        },
                        "discussed_product": discussed_products,
                        "discussion": {
                            "conversation": session_metadata.get(
                                "conversation_summary", None
                            ),
                            "msl_insights": session_metadata.get("msl_insights"),
                            "ae_flag": session_metadata.get("ae_flag", False),
                            "pc_flag": session_metadata.get("pc_flag", False),
                            "ae_reference_number": session_metadata.get(
                                "ae_reference_number"
                            ),
                            "pc_reference_number": session_metadata.get(
                                "pc_reference_number"
                            ),
                        },
                    }
                )
            print(
                f"[TIMING] HCP entities building took: {time.time() - step_start:.3f}s"
            )

            overall_elapsed = time.time() - overall_start
            print(
                f"[TIMING] TOTAL get_post_call_export_details took: {overall_elapsed:.3f}s"
            )

            return {
                "status": "ready_for_export",
                "call_date_time": formatted_datetime,
                "timezone": meeting_timezone,
                "provider": "crm_crm",
                "post_call_duration": post_call_duration,
                "entities": [
                    {"type": "HCO", "level": 1, "info": hco_data},
                    {
                        "type": PostCallExportService._field_user_entity_type(
                            field_user_persona
                        ),
                        "level": 2,
                        "field_user_type": persona_config["entity_label"],
                        "persona": field_user_persona,
                        "info": [
                            {
                                "is_primary": True,
                                "account_id": session_metadata.get("tam_user_id"),
                                "name": field_user_name,
                                "provider_account_id": field_user_provider_id,
                            }
                        ],
                    },
                    {
                        "type": "HCP",
                        "level": 3,
                        "info": hcp_entities,
                    },
                ],
            }

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error in post call export service: {e}")

            # Capture exception in Sentry with context
            capture_exception(
                exception=e,
                tags={
                    "service": "post_call_export",
                    "operation": "get_export_details",
                    "provider": request.provider,
                    "is_test": str(is_test),
                },
                contexts={
                    "request": {
                        "session_id": request.session_id,
                        "provider": request.provider,
                        "type": request.type,
                    },
                    "user": {
                        "user_id": user.sub,
                        "email": user.email,
                    },
                },
                level="error",
            )

            raise HTTPException(
                status_code=500, detail=f"Error processing post call export: {str(e)}"
            )

    @staticmethod
    def _get_discussed_products(
        products: list[str],
        persona: str = "tam",
        post_call_discussion_classifications: Optional[list[dict]] = None,
    ):
        """
        Get discussed products from brand names.

        Args:
            products: List of brand names (e.g., ["gazyva", "actemra"])

        Returns:
            List of product dictionaries with Crm CRM fields
        """

        persona = PostCallExportService._normalize_persona(persona)
        product_mapping = (
            MSL_PRODUCT_AND_DETAIL_PRODUCT_GROUP_MAPPING
            if persona == "msl"
            else PRODUCT_AND_DETAIL_PRODUCT_GROUP_MAPPING
        )

        if persona == "msl":
            products = list(products or [])
            products.extend(
                PostCallExportService._discussion_classification_product_names(
                    post_call_discussion_classifications
                )
            )

        if not products:
            if persona == "msl":
                logger.warning(
                    "No products provided from session brands; defaulting to No Product Discussed"
                )
                products = [PostCallExportService.MSL_NO_PRODUCT_DISCUSSION]
            else:
                logger.warning("No products provided from session brands")
                return []

        products = list(dict.fromkeys(p.lower().strip() for p in products))

        discussed_products = []

        for brand_name in products:
            # Normalize brand name (case-insensitive)
            brand_name_lower = brand_name.lower().strip()

            # Find product in mapping by brand name
            matching_product = next(
                (
                    p
                    for p in product_mapping
                    if p["brand"].lower() == brand_name_lower
                    or p["product_name"].lower() == brand_name_lower
                    or p["brand"].lower().startswith(f"{brand_name_lower} ")
                    or p["brand"].lower().startswith(f"{brand_name_lower}(")
                ),
                None,
            )

            if matching_product:
                if not any(
                    p.get("product_id") == matching_product["product_id"]
                    for p in discussed_products
                ):
                    product_data = {
                        "product_description": matching_product["product_name"],
                        "parent_product_id": matching_product[
                            "detail_product_group_id"
                        ],
                        "product_id": matching_product["product_id"],
                        "detail_product_group_name": matching_product.get(
                            "detail_product_group_name"
                        ),
                        "topic": "Other",  # Default topic
                    }
                    if (
                        persona == "msl"
                        and matching_product["brand"]
                        == PostCallExportService.MSL_NO_PRODUCT_DISCUSSION
                    ):
                        product_data.update(
                            {
                                "indication": "None",
                                "medical_discussion_topic": "Other",
                            }
                        )
                    discussed_products.append(product_data)
            else:
                logger.warning(f"Product not found in mapping: {brand_name}")

        # If no valid MSL products are found, use the CRM-safe no-product option.
        if not discussed_products:
            if persona == "msl":
                logger.warning(
                    "No valid products found, defaulting to No Product Discussed"
                )
                no_product = next(
                    (
                        product
                        for product in product_mapping
                        if product["brand"]
                        == PostCallExportService.MSL_NO_PRODUCT_DISCUSSION
                    ),
                    None,
                )
                if not no_product:
                    return []
                discussed_products = [
                    {
                        "product_description": no_product["product_name"],
                        "parent_product_id": no_product["detail_product_group_id"],
                        "product_id": no_product["product_id"],
                        "detail_product_group_name": no_product.get(
                            "detail_product_group_name"
                        ),
                        "indication": "None",
                        "medical_discussion_topic": "Other",
                        "topic": "Other",
                    }
                ]
            else:
                logger.warning("No valid products found")
                return []

        if persona == "msl":
            discussed_products = (
                PostCallExportService._merge_discussion_classifications(
                    discussed_products,
                    post_call_discussion_classifications,
                )
            )
            for discussed_product in discussed_products:
                if isinstance(discussed_product, dict):
                    discussed_product.pop("topic", None)

        return discussed_products

    @staticmethod
    def _extract_data_from_dict(data, value, fallback=None):
        """
        Safely extract data from detailed records.

        Args:
            data: Single detailed record item
            value: Field name to extract
            fallback: Default value if extraction fails

        Returns:
            Extracted value or fallback (also returns fallback if value is None or empty string)
        """
        try:
            if data and isinstance(data, dict) and data.get("detailed_data"):
                extracted = data["detailed_data"].get(value, fallback)
                # If extracted value is None or empty string, use fallback
                if extracted is None or extracted == "":
                    return fallback
                return extracted
            return fallback
        except Exception as e:
            logger.warning(f"Error extracting {value} from detailed data: {e}")
            return fallback

    @staticmethod
    def _get_detailed_record_by_index(detailed_records, index, fallback=None):
        """
        Safely get a detailed record by index.

        Args:
            detailed_records: List of detailed records
            index: Index to access
            fallback: Default value if index not available

        Returns:
            Record at index or fallback dict
        """
        try:
            if (
                detailed_records
                and isinstance(detailed_records, list)
                and len(detailed_records) > index
            ):
                record = detailed_records[index]
                if record and record.get("success", False):
                    return record
            return fallback or {"detailed_data": {}}
        except Exception as e:
            logger.warning(f"Error accessing detailed record at index {index}: {e}")
            return fallback or {"detailed_data": {}}

    @staticmethod
    def _record_external_id(record: Dict[str, Any]) -> Optional[str]:
        detailed_data = (
            record.get("detailed_data", {}) if isinstance(record, dict) else {}
        )
        return detailed_data.get("GT_External_ID__c")

    @staticmethod
    def _find_detailed_record_by_external_id(
        detailed_records: list[dict],
        external_id: str,
        fallback: Optional[dict] = None,
    ) -> dict:
        for record in detailed_records or []:
            if not isinstance(record, dict) or not record.get("success", False):
                continue
            if PostCallExportService._record_external_id(record) == external_id:
                return record
        return fallback or {"detailed_data": {}}

    @staticmethod
    def _find_detailed_record_by_attendee_type(
        detailed_records: list[dict],
        attendee_type: str,
        fallback: Optional[dict] = None,
    ) -> dict:
        for record in detailed_records or []:
            if not isinstance(record, dict) or not record.get("success", False):
                continue
            detailed_data = record.get("detailed_data", {})
            if detailed_data.get("Attendee_Type_vod__c") == attendee_type:
                return record
        return fallback or {"detailed_data": {}}

    @staticmethod
    def _find_detailed_record_with_field(
        detailed_records: list[dict],
        field_name: str,
        start_after_record: Optional[dict] = None,
        fallback: Optional[dict] = None,
    ) -> dict:
        should_scan = start_after_record is None
        for record in detailed_records or []:
            if record is start_after_record:
                should_scan = True
                continue
            if not should_scan:
                continue
            if not isinstance(record, dict) or not record.get("success", False):
                continue
            detailed_data = record.get("detailed_data", {})
            if detailed_data.get(field_name):
                return record
        return fallback or {"detailed_data": {}}

    @staticmethod
    async def get_post_call_export_details_from_crm(
        request: PostCallExportRequestModels,
        user: User,
        http_request: Optional[Request] = None,
    ):
        """
        Get post-call export details after validating session metadata.

        Args:
            request: PostCallExportRequestModels containing session_id, type, marketplace
            user_id: User ID for authentication

        Returns:
            Export details if validation passes

        Raises:
            HTTPException: If validation fails or export cannot proceed
            :param request:
            :param user:
        """
        try:
            # Get session metadata
            session_metadata = await validate_and_get_session(request.session_id, user)

            # Get Crm configuration for API calls
            crm_config = await PostCallExportService._get_crm_configuration()

            # Get detailed records from Crm CRM for this session
            try:
                detailed_records_result = await get_session_detailed_records(
                    session_id=request.session_id, crm_config=crm_config
                )

                logger.debug(
                    f"Retrieved detailed records for session {request.session_id}",
                    extra={
                        "session_id": request.session_id,
                        "total_records": detailed_records_result.get("summary", {}).get(
                            "total_records", 0
                        ),
                        "successful_fetches": detailed_records_result.get(
                            "summary", {}
                        ).get("successful_fetches", 0),
                    },
                )

                # Extract detailed records for potential use in response
                detailed_records = detailed_records_result.get("detailed_records", [])

            except Exception as e:
                logger.warning(
                    f"Failed to get detailed records for session {request.session_id}: {e}"
                )
                # Continue with the export process even if detailed records fetch fails
                detailed_records = []

            parent_call_record = PostCallExportService._find_detailed_record_by_external_id(
                detailed_records,
                f"Acme:parent_call:{request.session_id}",
                fallback=PostCallExportService._find_detailed_record_by_attendee_type(
                    detailed_records,
                    "Group_Account_vod",
                ),
            )
            has_hco = bool(parent_call_record.get("detailed_data"))
            child_call_record = PostCallExportService._find_detailed_record_by_external_id(
                detailed_records,
                (
                    f"Acme:child_call_1:{request.session_id}"
                    if has_hco
                    else f"Acme:hcp_call_1:{request.session_id}"
                ),
                fallback=PostCallExportService._find_detailed_record_by_attendee_type(
                    detailed_records,
                    "Person_Account_vod",
                ),
            )
            detail_record = PostCallExportService._find_detailed_record_by_external_id(
                detailed_records,
                (
                    f"Acme:product_detail_1_product_1:{request.session_id}"
                    if has_hco
                    else f"Acme:hcp_product_detail_1_product_1:{request.session_id}"
                ),
            )
            discussion_record = PostCallExportService._find_detailed_record_by_external_id(
                detailed_records,
                (
                    f"Acme:discussion_1_product_1:{request.session_id}"
                    if has_hco
                    else f"Acme:hcp_discussion_1_product_1:{request.session_id}"
                ),
            )
            if not discussion_record.get("detailed_data"):
                discussion_record = (
                    PostCallExportService._find_detailed_record_with_field(
                        detailed_records,
                        "GT_Discussion__c",
                        start_after_record=child_call_record,
                        fallback=PostCallExportService._find_detailed_record_with_field(
                            detailed_records,
                            "GT_Discussion__c",
                        ),
                    )
                )
            logger.debug(
                f"Detected structure: has_hco={has_hco}, total_records={len(detailed_records)}"
            )

            # CRM record ID and link - use parent if available, otherwise first HCP call
            primary_record = parent_call_record if has_hco else child_call_record
            crm_record_id = PostCallExportService._extract_data_from_dict(
                primary_record, "Id"
            )
            logger.debug(
                f"CRM record ID resolved: {crm_record_id}",
                extra={
                    "session_id": request.session_id,
                    "crm_record_id": crm_record_id,
                },
            )
            if crm_record_id:
                use_mobile_deeplink = http_request is not None and is_mobile_device(
                    http_request
                )
                if use_mobile_deeplink:
                    crm_link = "https://apps.apple.com/us/app/crm-crm/id1418683646?openExternal=true"
                else:
                    crm_link = f"{crm_config['apiBaseUrl']}/lightning/r/Call2_vod__c/{crm_record_id}/view?openExternal=true"
            else:
                crm_link = None

            # mode of interaction - extract from primary record (parent or first HCP call)
            mode_of_interaction = PostCallExportService._extract_data_from_dict(
                primary_record,
                "Call_Channel_vod__c",
                session_metadata.get("mode_of_interaction", "Other"),
            )

            meeting_timezone = session_metadata.get("meeting_timezone")

            formatted_datetime, formatted_date = (
                PostCallExportService._validate_and_format_datetime(
                    session_metadata.get("meeting_start_time_utc"), meeting_timezone
                )
            )

            formatted_end_datetime, _ = (
                PostCallExportService._validate_and_format_datetime(
                    session_metadata.get("meeting_end_time_utc"), meeting_timezone
                )
            )

            # Calculate post call duration in minutes
            post_call_duration = PostCallExportService._calculate_duration_minutes(
                formatted_datetime, formatted_end_datetime
            )

            # Check if Crm status indicates submission and update accordingly
            crm_status = PostCallExportService._extract_data_from_dict(
                primary_record, "Status_vod__c"
            )

            # Use Crm's datetime if available (converted from UTC to local tz),
            # otherwise fall back to session metadata's formatted_datetime
            crm_call_datetime_raw = PostCallExportService._extract_data_from_dict(
                primary_record, "Call_Datetime_vod__c"
            )
            if crm_call_datetime_raw:
                crm_call_datetime, _ = (
                    PostCallExportService._validate_and_format_datetime(
                        crm_call_datetime_raw, meeting_timezone
                    )
                )
            else:
                crm_call_datetime = formatted_datetime

            # Determine final status based on Crm data or session metadata
            if crm_status == "Submitted_vod":
                post_call_log_status = "submitted"

                # Update session status if it was drafted and now submitted in Crm
                if session_metadata.get("post_call_crm_logging_status") == "drafted":
                    await Conversations().update_integration_status(
                        session_id=request.session_id,
                        user_id=user.sub or user.id,
                        integration_type="post_call_crm_logging",
                        new_status="submitted",
                        user_email=user.email,
                    )
            else:
                post_call_log_status = session_metadata.get(
                    "post_call_crm_logging_status", "drafted"
                )

            # Convert to integer for validation and ensure minimum duration
            try:
                duration_int = int(post_call_duration) if post_call_duration else 30
                if duration_int <= 0:
                    duration_int = 30
                post_call_duration = str(duration_int)
            except (ValueError, TypeError):
                post_call_duration = "30"

            # Build HCP info list from session metadata HCPs
            hcps = session_metadata.get("hcps", [])
            hcp_info_list = []

            # Only use Crm data for the FIRST HCP (if available)
            # For all other HCPs, use session metadata fallback
            for idx, hcp in enumerate(hcps):
                # Only attempt to use Crm data for the first HCP
                if idx == 0 and child_call_record.get("detailed_data"):
                    # Use Crm data for first HCP
                    hcp_mdm_id = sanitize_id(hcp.get("hcp_mdm_id"))
                    hcp_info_list.append(
                        {
                            "is_primary": True,
                            "mode_of_interaction": mode_of_interaction,
                            "account_id": hcp_mdm_id or "N/A",
                            "name": PostCallExportService._extract_data_from_dict(
                                child_call_record, "Entity_Display_Name_vod__c", "N/A"
                            ),
                            "provider_account_id": PostCallExportService._extract_data_from_dict(
                                child_call_record, "Account_vod__c", "N/A"
                            ),
                            "site_id": PostCallExportService._extract_data_from_dict(
                                child_call_record, "Parent_Address_Id_vod__c", "N/A"
                            ),
                            "crm_address_id": PostCallExportService._extract_data_from_dict(
                                child_call_record, "Parent_Address_Id_vod__c", "N/A"
                            ),
                            "hco_account_id": PostCallExportService._extract_data_from_dict(
                                child_call_record, "Parent_Address_Id_vod__c", "N/A"
                            ),
                            "address": {
                                "line_1": PostCallExportService._extract_data_from_dict(
                                    child_call_record, "Address_Line_1_vod__c", ""
                                ),
                                "line_2": PostCallExportService._extract_data_from_dict(
                                    child_call_record, "Address_Line_2_vod__c", ""
                                ),
                                "line_3": PostCallExportService._extract_data_from_dict(
                                    child_call_record, "City_vod__c", ""
                                ),
                                "co-ordinates": {
                                    "latitude": PostCallExportService._extract_data_from_dict(
                                        child_call_record,
                                        "Signature_Location_Latitude_vod__c",
                                        None,
                                    ),
                                    "longitude": PostCallExportService._extract_data_from_dict(
                                        child_call_record,
                                        "Signature_Location_Longitude_vod__c",
                                        None,
                                    ),
                                },
                                "zip_code": PostCallExportService._extract_data_from_dict(
                                    child_call_record, "Zip_vod__c", ""
                                ),
                                "state": PostCallExportService._extract_data_from_dict(
                                    child_call_record, "State_vod__c", ""
                                ),
                                "country": PostCallExportService._extract_data_from_dict(
                                    child_call_record, "Territory_vod__c", ""
                                ),
                            },
                            "conversation": PostCallExportService._extract_data_from_dict(
                                discussion_record,
                                "GT_Discussion__c",
                                session_metadata.get("conversation_summary", ""),
                            ),
                        }
                    )
                else:
                    # Fall back to session metadata for this HCP
                    hcp_mdm_id = sanitize_id(hcp.get("hcp_mdm_id"))
                    hcp_name = await PostCallExportService._get_hcp_name_from_mdm_id(
                        hcp_mdm_id, session_metadata.get("tam_user_id")
                    )
                    provider_hcp_account_id = (
                        await PostCallExportService.get_data_from_mapping_table(
                            hcp_mdm_id, "HCP"
                        )
                    )
                    hcp_info_list.append(
                        {
                            "is_primary": idx == 0,
                            "mode_of_interaction": mode_of_interaction,
                            "account_id": hcp_mdm_id,
                            "name": hcp_name or "N/A",
                            "provider_account_id": provider_hcp_account_id or "N/A",
                            "site_id": sanitize_id(hcp.get("hcp_site_id")) or "N/A",
                            "crm_address_id": "N/A",
                            "hco_account_id": "N/A",
                            "address": {
                                "line_1": "",
                                "line_2": "",
                                "line_3": "",
                                "co-ordinates": {"latitude": None, "longitude": None},
                                "zip_code": "",
                                "state": "",
                                "country": "",
                            },
                            "conversation": session_metadata.get(
                                "conversation_summary", ""
                            ),
                        }
                    )

            # Build HCO entity - only include info if has_hco is True
            hco_info = []
            if has_hco and parent_call_record:
                hco_info = [
                    {
                        "is_primary": True,
                        "mode_of_interaction": mode_of_interaction,
                        "account_info": {
                            "account_id": PostCallExportService._extract_data_from_dict(
                                parent_call_record, "Account_vod__c", "N/A"
                            ),
                            "name": PostCallExportService._extract_data_from_dict(
                                parent_call_record,
                                "Entity_Display_Name_vod__c",
                                "N/A",
                            ),
                        },
                        "provider_account_info": {
                            "provider_account_id": PostCallExportService._extract_data_from_dict(
                                parent_call_record, "Account_vod__c", "N/A"
                            ),
                        },
                        "site_info": {
                            "site_id": PostCallExportService._extract_data_from_dict(
                                parent_call_record,
                                "Parent_Address_Id_vod__c",
                                "N/A",
                            ),
                            "provider_site_info": {
                                "crm_address_id": PostCallExportService._extract_data_from_dict(
                                    parent_call_record,
                                    "Parent_Address_Id_vod__c",
                                    "N/A",
                                ),
                                "hco_account_id": PostCallExportService._extract_data_from_dict(
                                    parent_call_record,
                                    "Parent_Address_Id_vod__c",
                                    "N/A",
                                ),
                                "address": {
                                    "line_1": PostCallExportService._extract_data_from_dict(
                                        parent_call_record,
                                        "Address_Line_1_vod__c",
                                        "",
                                    ),
                                    "line_2": PostCallExportService._extract_data_from_dict(
                                        parent_call_record,
                                        "Address_Line_2_vod__c",
                                        "",
                                    ),
                                    "line_3": PostCallExportService._extract_data_from_dict(
                                        parent_call_record, "City_vod__c", ""
                                    ),
                                    "co-ordinates": {
                                        "latitude": PostCallExportService._extract_data_from_dict(
                                            parent_call_record,
                                            "Signature_Location_Latitude_vod__c",
                                            None,
                                        ),
                                        "longitude": PostCallExportService._extract_data_from_dict(
                                            parent_call_record,
                                            "Signature_Location_Longitude_vod__c",
                                            None,
                                        ),
                                    },
                                    "zip_code": PostCallExportService._extract_data_from_dict(
                                        parent_call_record, "Zip_vod__c", ""
                                    ),
                                    "state": PostCallExportService._extract_data_from_dict(
                                        parent_call_record, "State_vod__c", ""
                                    ),
                                    "country": PostCallExportService._extract_data_from_dict(
                                        parent_call_record,
                                        "Territory_vod__c",
                                        "",
                                    ),
                                },
                            },
                        },
                    }
                ]

            owner_id = PostCallExportService._extract_data_from_dict(
                primary_record, "OwnerId", "N/A"
            )
            created_by_role = PostCallExportService._extract_data_from_dict(
                primary_record, "GT_Created_by_Role__c", None
            )
            field_user_identity = (
                await PostCallExportService._get_field_user_identity_from_owner_id(
                    owner_id, created_by_role=created_by_role
                )
            )
            discussed_products = PostCallExportService._get_discussed_products(
                session_metadata.get("brands") or [],
                persona=field_user_identity["persona"],
                post_call_discussion_classifications=(
                    session_metadata.get("post_call_discussion_classifications") or []
                ),
            )
            crm_discussed_products = (
                PostCallExportService._get_discussed_products_from_crm_records(
                    detailed_records,
                    field_user_identity["persona"],
                )
            )
            if crm_discussed_products:
                discussed_products = crm_discussed_products

            return {
                "status": post_call_log_status,
                "call_date_time": crm_call_datetime,
                # "crm_call_datetime": crm_call_datetime,
                "timezone": meeting_timezone,
                "provider": "crm_crm",
                "post_call_duration": post_call_duration,
                "external_url": crm_link,
                "entities": [
                    {
                        "type": "HCO",
                        "level": 1,
                        "info": hco_info,
                    },
                    {
                        "type": PostCallExportService._field_user_entity_type(
                            field_user_identity["persona"]
                        ),
                        "level": 2,
                        "field_user_type": field_user_identity["entity_type"],
                        "persona": field_user_identity["persona"],
                        "info": [
                            {
                                "is_primary": True,
                                "account_id": field_user_identity["account_id"],
                                "name": PostCallExportService._extract_data_from_dict(
                                    primary_record, "GT_Created_By_Name__c", "N/A"
                                ),
                                "provider_account_id": owner_id,
                            }
                        ],
                    },
                    {
                        "type": "HCP",
                        "level": 3,
                        "info": [
                            {
                                "is_primary": hcp_data.get("is_primary"),
                                "mode_of_interaction": hcp_data.get(
                                    "mode_of_interaction"
                                ),
                                "account_info": {
                                    "account_id": hcp_data.get("account_id"),
                                    "name": hcp_data.get("name"),
                                },
                                "provider_account_info": {
                                    "provider_account_id": hcp_data.get(
                                        "provider_account_id"
                                    ),
                                },
                                "site_info": {
                                    "site_id": hcp_data.get("site_id"),
                                    "provider_site_info": {
                                        "crm_address_id": hcp_data.get(
                                            "crm_address_id"
                                        ),
                                        "hco_account_id": hcp_data.get(
                                            "hco_account_id"
                                        ),
                                        "address": hcp_data.get("address"),
                                    },
                                },
                                "discussed_product": discussed_products,
                                "discussion": {
                                    "conversation": hcp_data.get("conversation", ""),
                                    "msl_insights": session_metadata.get(
                                        "msl_insights"
                                    ),
                                    "ae_flag": session_metadata.get("ae_flag", False),
                                    "pc_flag": session_metadata.get("pc_flag", False),
                                    "ae_reference_number": session_metadata.get(
                                        "ae_reference_number"
                                    ),
                                    "pc_reference_number": session_metadata.get(
                                        "pc_reference_number"
                                    ),
                                },
                            }
                            for hcp_data in hcp_info_list
                        ],
                    },
                ],
            }

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error in post call export service: {e}")

            # Capture exception in Sentry with context
            capture_exception(
                exception=e,
                tags={
                    "service": "post_call_export",
                    "operation": "get_export_details_from_crm",
                    "provider": request.provider,
                },
                contexts={
                    "request": {
                        "session_id": request.session_id,
                        "provider": request.provider,
                        "type": request.type,
                    },
                    "session_metadata": {
                        "tam_user_id": session_metadata.get("tam_user_id"),
                        "mode_of_interaction": session_metadata.get(
                            "mode_of_interaction"
                        ),
                    },
                },
                level="error",
            )

            raise HTTPException(
                status_code=500, detail=f"Error processing post call export: {str(e)}"
            )

    @staticmethod
    async def _get_hco_name_from_corp_id(hco_corp_id: str, user_id: str) -> str:
        """
        Get HCO name from corp_id using the mapping table.
        Fast SQL lookup using provider_name field.

        Args:
            hco_corp_id: HCO corp ID
            user_id: User ID (kept for compatibility, not used)

        Returns:
            HCO name or empty string if not found
        """
        try:
            # Return early if hco_corp_id is empty/None
            if not hco_corp_id or hco_corp_id.strip() == "":
                logger.debug("Empty hco_corp_id provided")
                return ""

            # Use repository convenience method
            hco_name = external_crm_mapping_repository.get_hco_name_from_corp_id(
                hco_corp_id
            )

            if hco_name:
                logger.debug(
                    f"Found HCO name from mapping table: {hco_corp_id} -> {hco_name}"
                )
            else:
                logger.debug(f"No HCO mapping found for corp_id: {hco_corp_id}")

            return hco_name

        except Exception as e:
            logger.error(f"Error getting HCO name from corp_id {hco_corp_id}: {e}")
            return ""

    @staticmethod
    async def _get_hcp_name_from_mdm_id(hcp_mdm_id: str, user_id: str) -> str:
        """
        Get HCP name from mdm_id using the PostgreSQL mapping table.
        Uses repository pattern for fast lookup using provider_name field.

        Args:
            hcp_mdm_id: HCP MDM ID
            user_id: User ID (kept for compatibility, not used)

        Returns:
            HCP name or empty string if not found
        """
        try:
            # Return early if hcp_mdm_id is empty/None
            if not hcp_mdm_id or hcp_mdm_id.strip() == "":
                logger.debug("Empty hcp_mdm_id provided")
                return ""

            # Use repository's convenience method to get HCP name from PostgreSQL
            hcp_name = external_crm_mapping_repository.get_hcp_name_from_mdm_id(
                hcp_mdm_id
            )

            if hcp_name:
                logger.debug(
                    f"Found HCP name from mapping table: {hcp_mdm_id} -> {hcp_name}"
                )
            else:
                logger.debug(f"No HCP mapping found for mdm_id: {hcp_mdm_id}")

            return hcp_name

        except Exception as e:
            logger.error(f"Error getting HCP name from mdm_id {hcp_mdm_id}: {e}")
            return ""

    @staticmethod
    async def _get_tam_name_from_unix_id(tam_user_id: str) -> str:
        """
        Get TAM name from unix_id using dim_tam.csv from S3

        Args:
            tam_user_id: TAM user ID (unix_id for lookup)

        Returns:
            TAM full name (first_name last_name) or empty string if not found
        """
        try:
            # Download dim_tam.csv from S3
            dim_tam = await download_csv_from_s3(
                "data/structured/processed/dim_tam.csv"
            )

            if dim_tam.empty:
                logger.warning("dim_tam.csv is empty or not found")
                return ""

            # Filter by unix_id
            tam_data = dim_tam[dim_tam["unix_id"] == tam_user_id]

            if not tam_data.empty:
                first_name = tam_data.iloc[0].get("first_name", "")
                last_name = tam_data.iloc[0].get("last_name", "")

                # Handle NaN values
                has_nan = False
                if pd.isna(first_name):
                    first_name = ""
                    has_nan = True
                if pd.isna(last_name):
                    last_name = ""
                    has_nan = True

                if has_nan:
                    logger.warning(
                        f"TAM with unix_id {tam_user_id} has NaN in first_name or last_name"
                    )
                    capture_message(
                        message="TAM name has NaN values",
                        level="warning",
                        tags={
                            "service": "post_call_export",
                            "operation": "get_tam_name",
                        },
                        contexts={
                            "tam_data": {
                                "tam_user_id": tam_user_id,
                                "first_name": str(first_name) if first_name else "NaN",
                                "last_name": str(last_name) if last_name else "NaN",
                            }
                        },
                    )

                full_name = f"{first_name} {last_name}".strip()
                return full_name

            logger.debug(f"No TAM found for unix_id: {tam_user_id}")
            return ""

        except Exception as e:
            logger.error(f"Error getting TAM name from unix_id {tam_user_id}: {e}")
            return ""

    @staticmethod
    def _get_mode_of_interaction(
        mode_of_interaction: str, persona: Optional[str] = None
    ) -> str:
        """
            FACE_TO_FACE = "Face_to_face_vod"
        VIDEO = "Video_vod"
        PHONE = "Phone_vod"
        EMAIL = "Email_vod"
        MESSAGE = "Message_vod"
        OTHER = "Other_vod"
        """
        mode_mapping = {
            "In-person": CallChannel.FACE_TO_FACE,
            "Video-Call": CallChannel.VIDEO,
            "Phone-Call": CallChannel.PHONE,
            "Email": CallChannel.EMAIL,
            "Message": CallChannel.MESSAGE,
            "Other": CallChannel.OTHER,
            CallChannel.FACE_TO_FACE: CallChannel.FACE_TO_FACE,
            CallChannel.VIDEO: CallChannel.VIDEO,
            CallChannel.PHONE: CallChannel.PHONE,
            CallChannel.EMAIL: CallChannel.EMAIL,
            CallChannel.MESSAGE: CallChannel.MESSAGE,
            CallChannel.OTHER: CallChannel.OTHER,
        }
        mapped_mode = mode_mapping.get(mode_of_interaction, CallChannel.OTHER)
        if PostCallExportService._normalize_persona(persona) == "msl":
            if mapped_mode == CallChannel.OTHER:
                raise HTTPException(
                    status_code=400,
                    detail="Other is not a valid Crm call channel for MSL post-call CRM logging.",
                )
        return mapped_mode

    @staticmethod
    async def get_hco_address_details(
        crm_site_account_id: str,
        fallback_crm_account_id: Optional[str] = None,
    ):
        """
        Get HCO address details from Crm CRM.

        Args:
            crm_site_account_id: CRM site account ID from get_data_from_mapping_table with entityType "HCO"
            fallback_crm_account_id: Optional HCO account ID to include in the address lookup

        Returns:
            Address details from Crm CRM API
        """
        try:
            # Validate input
            if not crm_site_account_id or crm_site_account_id == "None":
                raise HTTPException(
                    status_code=400,
                    detail="Invalid HCO account ID provided. Cannot retrieve address details.",
                )

            # Fetch Crm configuration from marketplace table
            crm_config = await PostCallExportService._get_crm_configuration()

            # Create Crm SDK with configuration
            crm_sdk = get_crm_sdk(
                api_base_url=crm_config["apiBaseUrl"],
                client_id=crm_config["clientID"],
                client_secret=crm_config["clientSecret"],
                username=crm_config["username"],
                password=crm_config["password"],
            )
            address_raw_response = await crm_sdk.get_address_details_by_account_id(
                crm_site_account_id,
                fallback_crm_account_id,
            )

            # Check if we got any records back from Crm API
            records = address_raw_response.get("records", [])
            if not records or len(records) == 0:
                logger.warning(
                    f"No address records found for account ID: {crm_site_account_id}"
                )
                raise HTTPException(
                    status_code=404,
                    detail=f"No address details found for account ID: {crm_site_account_id}",
                )

            single_address = records[0]
            address_response = {
                # "raw": single_address,
                "crm_address_id": single_address["Id"],
                "hco_account_id": single_address["Account_vod__c"],
                "address": {
                    "line_1": single_address["Name"],
                    "line_2": single_address["Address_line_2_vod__c"],
                    "line_3": single_address["City_vod__c"],
                    "co-ordinates": {
                        "latitude": single_address["Latitude_vod__c"],
                        "longitude": single_address["Longitude_vod__c"],
                    },
                    "zip_code": single_address["Zip_vod__c"],
                    "state": single_address["State_vod__c"],
                    "country": single_address["Country_vod__c"],
                },
                "location_type": single_address["GT_Account_Record_Type__c"],
            }

            logger.debug(
                f"Successfully retrieved address details for CRM site account {crm_site_account_id}"
            )
            return address_response

        except Exception as e:
            logger.error(
                f"Error getting HCO address details for account {crm_site_account_id}: {e}"
            )
            return None

    @staticmethod
    async def get_data_from_mapping_table(acme_id: str, entityType: str):
        """
        Get provider ID from PostgreSQL mapping table.

        Args:
            acme_id: acme ID (mdm_id, unix_id, corp_id, etc.)
            entityType: Entity type (HCP, TAM, HCO, SITE, etc.)

        Returns:
            Provider ID if found, None otherwise
        """
        try:
            if not acme_id:
                return None

            # Get mapping from PostgreSQL using repository
            mapping = (
                external_crm_mapping_repository.get_mapping_by_type_and_acme_id(
                    entity_type=entityType,
                    acme_id=acme_id,
                    provider="crm-salesforce",
                )
            )

            if mapping:
                provider_id = mapping.get("provider_id")
                logger.info(f"🔍 DEBUG: Found mapping for {entityType}: {mapping}")
                return provider_id
            else:
                logger.warning(
                    f"No mapping found for {entityType} with acme_id={acme_id}"
                )
                return None

        except Exception as e:
            logger.error(
                f"Error getting data from mapping table for {entityType} {acme_id}: {e}"
            )

            # Capture mapping table lookup error in Sentry
            capture_exception(
                exception=e,
                tags={
                    "service": "post_call_export",
                    "operation": "mapping_table_lookup",
                    "entity_type": entityType,
                    "acme_id": acme_id,
                },
                contexts={
                    "mapping_lookup": {
                        "entity_type": entityType,
                        "acme_id": acme_id,
                        "provider": "crm-salesforce",
                    }
                },
                level="error",
            )

            return None

    @staticmethod
    async def get_acme_id_from_provider_id(provider_id: str, entityType: str):
        """
        Reverse lookup: Get acme ID from provider ID using PostgreSQL.

        Args:
            provider_id: Provider ID (e.g., Crm OwnerId)
            entityType: Entity type (TAM, HCP, HCO, SITE)

        Returns:
            acme ID if found, None otherwise
        """
        try:
            if not provider_id:
                return None

            # Get mapping from PostgreSQL using repository's reverse lookup
            mapping = external_crm_mapping_repository.get_mapping_by_provider_id(
                provider_id=provider_id,
                entity_type=entityType,
                provider="crm-salesforce",
            )

            if mapping:
                acme_id = mapping.get("acme_id")
                logger.debug(
                    f"Found reverse {entityType} mapping: {provider_id} -> {acme_id}"
                )
                return acme_id

            logger.debug(
                f"No reverse mapping found for {entityType} provider_id: {provider_id}"
            )
            return None

        except Exception as e:
            logger.error(
                f"Error getting reverse mapping for {entityType} provider_id {provider_id}: {e}"
            )
            return None

    @staticmethod
    async def get_tam_call_record_type_id(tam_provider_id: str) -> Optional[str]:
        """
        Get TAM call record type ID from PostgreSQL mapping table.

        Args:
            tam_provider_id: TAM provider ID (Crm User ID)

        Returns:
            Call record type ID if found, None otherwise
        """
        try:
            if not tam_provider_id:
                return None

            return await PostCallExportService.get_call_record_type_id(
                tam_provider_id,
                mapping_type="TAM_CALL_RECORD_TYPE_PROFILE",
            )

        except Exception as e:
            logger.error(
                f"Error getting call record type ID for TAM {tam_provider_id}: {e}"
            )

            # Capture call record type lookup error in Sentry
            capture_exception(
                exception=e,
                tags={
                    "service": "post_call_export",
                    "operation": "get_tam_call_record_type",
                    "tam_provider_id": tam_provider_id,
                },
                contexts={
                    "record_type_lookup": {
                        "tam_provider_id": tam_provider_id,
                        "entity_type": "TAM_CALL_RECORD_TYPE_PROFILE",
                    }
                },
                level="error",
            )

            return None

    @staticmethod
    async def get_call_record_type_id(
        field_user_provider_id: str,
        mapping_type: str = "TAM_CALL_RECORD_TYPE_PROFILE",
    ) -> Optional[str]:
        """Get call record type ID from PostgreSQL mapping table."""
        try:
            if not field_user_provider_id:
                return None

            # The acme_id for this mapping type is the TAM User ID (provider_id from TAM mapping)
            mapping = (
                external_crm_mapping_repository.get_mapping_by_type_and_acme_id(
                    entity_type=mapping_type,
                    acme_id=field_user_provider_id,
                    provider="crm-salesforce",
                )
            )

            if mapping:
                provider_id = mapping.get("provider_id")
                logger.debug(
                    f"Found call record type mapping: {field_user_provider_id} -> {provider_id}"
                )
                return provider_id

            logger.debug(
                f"No call record type mapping found for provider_id: {field_user_provider_id}"
            )
            return None

        except Exception as e:
            logger.error(
                f"Error getting call record type ID for {field_user_provider_id}: {e}"
            )
            capture_exception(
                exception=e,
                tags={
                    "service": "post_call_export",
                    "operation": "get_call_record_type",
                    "field_user_provider_id": field_user_provider_id,
                },
                contexts={
                    "record_type_lookup": {
                        "field_user_provider_id": field_user_provider_id,
                        "entity_type": mapping_type,
                    }
                },
                level="error",
            )
            return None

    @staticmethod
    async def get_tam_territory_detail(
        tam_provider_id: str,
        territory_mapping_type: str = "TAM_TERRITORY",
    ) -> Optional[Dict[str, str]]:
        """
        Get TAM territory details from PostgreSQL mapping table.

        Args:
            tam_provider_id: TAM provider ID (Crm User ID)

        Returns:
            Dictionary with territory provider_id and provider_value if found, None otherwise
        """
        try:
            if not tam_provider_id:
                logger.warning("Missing tam_provider_id")
                return None

            # Query for TAM_TERRITORY mappings
            # The acme_id for this mapping type is the TAM User ID (provider_id from TAM mapping)
            # TAM can have multiple territories, get the first one

            territories = external_crm_mapping_repository.get_tam_territories(
                tam_provider_id,
                "get_tam_territory_detail 1386",
                territory_mapping_type=territory_mapping_type,
            )

            if territories and len(territories) > 0:
                first_territory = territories[0]
                provider_id = first_territory.get("provider_id")  # Territory2Id
                provider_value = first_territory.get("provider_value")  # Territory name
                return {
                    "provider_id": provider_id,
                    "provider_value": provider_value,
                }

            return None

        except Exception as e:
            logger.error(f"Error getting territory ID for TAM {tam_provider_id}: {e}")

            # Capture territory lookup error in Sentry
            capture_exception(
                exception=e,
                tags={
                    "service": "post_call_export",
                    "operation": "get_tam_territory",
                    "tam_provider_id": tam_provider_id,
                },
                contexts={
                    "territory_lookup": {
                        "tam_provider_id": tam_provider_id,
                        "entity_type": territory_mapping_type,
                    }
                },
                level="error",
            )

            return None

    @staticmethod
    async def get_tam_call_discussion_record_type_id(
        tam_provider_id: str,
    ) -> Optional[str]:
        """
        Get TAM call discussion record type ID from PostgreSQL mapping table.

        Args:
            tam_provider_id: TAM provider ID (Crm User ID)

        Returns:
            Call discussion record type ID if found, None otherwise
        """
        try:
            if not tam_provider_id:
                return None

            return await PostCallExportService.get_call_discussion_record_type_id(
                tam_provider_id,
                mapping_type="TAM_CALL_DISCUSSION_RECORD_TYPE_ID",
            )

        except Exception as e:
            logger.error(
                f"Error getting call discussion record type ID for TAM {tam_provider_id}: {e}"
            )

            # Capture call discussion record type lookup error in Sentry
            capture_exception(
                exception=e,
                tags={
                    "service": "post_call_export",
                    "operation": "get_tam_call_discussion_record_type",
                    "tam_provider_id": tam_provider_id,
                },
                contexts={
                    "record_type_lookup": {
                        "tam_provider_id": tam_provider_id,
                        "entity_type": "TAM_CALL_DISCUSSION_RECORD_TYPE_ID",
                    }
                },
                level="error",
            )

            return None

    @staticmethod
    async def get_call_discussion_record_type_id(
        field_user_provider_id: str,
        mapping_type: str = "TAM_CALL_DISCUSSION_RECORD_TYPE_ID",
    ) -> Optional[str]:
        """Get call discussion record type ID from PostgreSQL mapping table."""
        try:
            if not field_user_provider_id:
                return None

            # The acme_id for this mapping type is the TAM User ID (provider_id from TAM mapping)
            mapping = (
                external_crm_mapping_repository.get_mapping_by_type_and_acme_id(
                    entity_type=mapping_type,
                    acme_id=field_user_provider_id,
                    provider="crm-salesforce",
                )
            )

            if mapping:
                provider_id = mapping.get("provider_id")
                logger.debug(
                    f"Found call discussion record type mapping: {field_user_provider_id} -> {provider_id}"
                )
                return provider_id

            logger.debug(
                f"No call discussion record type mapping found for provider_id: {field_user_provider_id}"
            )
            return None

        except Exception as e:
            logger.error(
                f"Error getting call discussion record type ID for {field_user_provider_id}: {e}"
            )
            capture_exception(
                exception=e,
                tags={
                    "service": "post_call_export",
                    "operation": "get_call_discussion_record_type",
                    "field_user_provider_id": field_user_provider_id,
                },
                contexts={
                    "record_type_lookup": {
                        "field_user_provider_id": field_user_provider_id,
                        "entity_type": mapping_type,
                    }
                },
                level="error",
            )
            return None

    @staticmethod
    async def _get_tam_acme_id_from_owner_id(owner_id: str) -> str:
        """
        Get TAM acme ID (unix_id) from Crm OwnerId using reverse mapping.

        Args:
            owner_id: Crm OwnerId from the call record

        Returns:
            TAM unix_id if found, otherwise the original owner_id as fallback
        """
        try:
            if not owner_id or owner_id == "N/A":
                return owner_id

            acme_id = await PostCallExportService.get_acme_id_from_provider_id(
                owner_id, "TAM"
            )

            # Return the mapped acme ID if found, otherwise return the original owner_id
            return acme_id if acme_id else owner_id

        except Exception as e:
            logger.error(f"Error getting TAM acme ID from owner_id {owner_id}: {e}")
            return owner_id  # Fallback to original owner_id

    @staticmethod
    async def _get_field_user_identity_from_owner_id(
        owner_id: str, created_by_role: Optional[str] = None
    ) -> Dict[str, str]:
        entity_type = (created_by_role or "").strip().upper()
        if entity_type not in {"MSL", "TAM"}:
            entity_type = "TAM"

        lookup_order = [entity_type] + [
            fallback_type
            for fallback_type in ("MSL", "TAM")
            if fallback_type != entity_type
        ]

        for mapping_type in lookup_order:
            acme_id = await PostCallExportService.get_acme_id_from_provider_id(
                owner_id, mapping_type
            )
            if acme_id:
                return {
                    "account_id": acme_id,
                    "entity_type": mapping_type,
                    "persona": mapping_type.lower(),
                }

        return {
            "account_id": owner_id,
            "entity_type": entity_type,
            "persona": entity_type.lower(),
        }

    @staticmethod
    def _validate_and_format_datetime(
        datetime_str: Optional[str], timezone_str: Optional[str] = None
    ) -> tuple[str, str]:
        """
        Validate and format datetime string, converting from UTC to specified timezone.
        Falls back to current datetime if invalid.
        """
        dt_utc: datetime

        # 1. Attempt to parse the string into a UTC datetime object
        try:
            if not datetime_str:
                raise ValueError("Empty datetime string")

            clean_str = datetime_str

            # Handle "Z" for ISO compatibility
            if clean_str.endswith("Z"):
                clean_str = clean_str[:-1] + "+00:00"

            # Handle timezone offset without colon: +0000 → +00:00, -0530 → -05:30
            tz_pattern = r"([+-])(\d{2})(\d{2})$"
            match = re.search(tz_pattern, clean_str)
            if match:
                sign, hours, minutes = match.groups()
                clean_str = clean_str[: match.start()] + f"{sign}{hours}:{minutes}"

            dt_utc = datetime.fromisoformat(clean_str)

            # If naive (no timezone info), force UTC
            if dt_utc.tzinfo is None:
                dt_utc = dt_utc.replace(tzinfo=timezone.utc)

        except (ValueError, TypeError) as e:
            logger.warning(
                f"Invalid datetime format '{datetime_str}': {e}. Using current datetime."
            )
            dt_utc = datetime.now(timezone.utc)

        # 2. Convert to target timezone (Applied to both parsed and fallback dates)
        dt_local = dt_utc
        if timezone_str:
            try:
                # Use ZoneInfo (standard) or pytz.timezone(timezone_str) if using legacy pytz
                target_tz = zoneinfo.ZoneInfo(timezone_str)
                dt_local = dt_utc.astimezone(target_tz)
            except Exception as tz_error:
                logger.warning(
                    f"Invalid timezone '{timezone_str}': {tz_error}. Keeping UTC."
                )
                # dt_local remains dt_utc

        # 3. Format output
        # Crm expects ISO 8601 format WITHOUT timezone offset
        # Format: 2026-01-12T12:13:27 (no timezone suffix)
        formatted_datetime = dt_local.strftime("%Y-%m-%dT%H:%M:%S")
        formatted_date = dt_local.strftime("%Y-%m-%d")

        return formatted_datetime, formatted_date

    @staticmethod
    def validate_and_format_datetime_for_crm(
        datetime_str: Optional[str],
        timezone_str: Optional[str] = None,
        force_reinterpret: bool = False,
    ) -> Tuple[str, str]:
        """
        Parse an ISO datetime string and format for Crm:
          - Output datetime: YYYY-MM-DDTHH:MM:SS in UTC (NO timezone suffix)
          - Output date:     YYYY-MM-DD

        Rules:
          1) If input is timezone-aware (Z or +/-HH:MM), treat it as an absolute instant.
             Convert to timezone_str (if provided), then to UTC.
          2) If input is naive AND timezone_str is provided, treat input as local time in timezone_str.
          3) If input is naive AND timezone_str is missing, default to America/Los_Angeles (UTC-8).
          4) If force_reinterpret=True, strip timezone from input and reinterpret as timezone_str.
          5) Final output is always converted to UTC.

        Default timezone: America/Los_Angeles (PST/PDT, UTC-8/-7)
        """
        try:
            if not datetime_str:
                raise ValueError("Empty datetime string")

            # Normalize datetime string to ISO format
            clean_str = datetime_str

            # Replace 'Z' suffix with '+00:00'
            if clean_str.endswith("Z"):
                clean_str = clean_str[:-1] + "+00:00"

            # Handle timezone offset without colon: +0000 → +00:00, -0530 → -05:30
            # Match pattern: ends with +/-HHMM (4 digits) but NOT +/-HH:MM (with colon)
            tz_pattern = r"([+-])(\d{2})(\d{2})$"
            match = re.search(tz_pattern, clean_str)
            if match:
                sign, hours, minutes = match.groups()
                # Replace +HHMM with +HH:MM
                clean_str = clean_str[: match.start()] + f"{sign}{hours}:{minutes}"

            dt = datetime.fromisoformat(clean_str)

            # Default to America/Los_Angeles if no timezone provided
            if timezone_str:
                try:
                    target_tz = zoneinfo.ZoneInfo(timezone_str)
                except Exception as e:
                    logger.warning(
                        f"Invalid timezone '{timezone_str}': {e}. Defaulting to America/Los_Angeles."
                    )
                    target_tz = zoneinfo.ZoneInfo("America/Los_Angeles")
            else:
                # No timezone provided: default to America/Los_Angeles (UTC-8)
                target_tz = zoneinfo.ZoneInfo("America/Los_Angeles")
                logger.info("No timezone provided, defaulting to America/Los_Angeles")

            # If force_reinterpret is True, strip timezone and reinterpret
            if force_reinterpret and target_tz is not None and dt.tzinfo is not None:
                # Strip the timezone from the aware datetime
                dt = dt.replace(tzinfo=None)
                logger.info(
                    f"Force reinterpreting datetime as {timezone_str} (stripped original timezone)"
                )

            # Case A: naive input
            if dt.tzinfo is None:
                # Interpret as local time in the target timezone (defaults to America/Los_Angeles)
                dt_local = dt.replace(tzinfo=target_tz)

            # Case B: aware input
            else:
                # Convert to requested timezone (or keep as-is if not provided)
                if target_tz is not None:
                    dt_local = dt.astimezone(target_tz)
                else:
                    dt_local = dt

            # Convert to UTC (apply timezone offset)
            # For America/Los_Angeles (UTC-8): subtract 8 hours
            dt_utc = dt_local.astimezone(timezone.utc)
            formatted_datetime = dt_utc.strftime("%Y-%m-%dT%H:%M:%S")
            formatted_date = dt_utc.strftime("%Y-%m-%d")
            return formatted_datetime, formatted_date

        except Exception as e:
            logger.warning(
                f"Invalid datetime '{datetime_str}': {e}. Using current time in timezone: {timezone_str or 'America/Los_Angeles'}"
            )
            # Fallback to current time in the specified timezone (default: America/Los_Angeles)
            if timezone_str:
                try:
                    tz = zoneinfo.ZoneInfo(timezone_str)
                except Exception:
                    tz = zoneinfo.ZoneInfo("America/Los_Angeles")
            else:
                tz = zoneinfo.ZoneInfo("America/Los_Angeles")

            dt_now = datetime.now(tz)
            formatted_datetime = dt_now.strftime("%Y-%m-%dT%H:%M:%S")
            formatted_date = dt_now.strftime("%Y-%m-%d")
            return formatted_datetime, formatted_date

    @staticmethod
    def _calculate_duration_minutes(
        start_datetime_str: str, end_datetime_str: str
    ) -> str:
        """
        Calculate duration between two datetime strings in minutes.

        Args:
            start_datetime_str: Start datetime in ISO format
            end_datetime_str: End datetime in ISO format

        Returns:
            Duration in minutes as string, defaults to "30" if calculation fails
        """
        try:
            # Parse datetime strings
            if start_datetime_str.endswith("Z"):
                start_dt = datetime.fromisoformat(
                    start_datetime_str.replace("Z", "+00:00")
                )
            else:
                start_dt = datetime.fromisoformat(start_datetime_str)

            if end_datetime_str.endswith("Z"):
                end_dt = datetime.fromisoformat(end_datetime_str.replace("Z", "+00:00"))
            else:
                end_dt = datetime.fromisoformat(end_datetime_str)

            # Calculate duration in minutes
            duration_seconds = (end_dt - start_dt).total_seconds()
            duration_minutes = max(1, int(duration_seconds / 60))  # At least 1 minute

            logger.debug(
                f"Calculated duration: {duration_minutes} minutes ({start_datetime_str} to {end_datetime_str})"
            )
            return str(duration_minutes)

        except Exception as e:
            logger.warning(
                f"Failed to calculate duration from {start_datetime_str} to {end_datetime_str}: {e}. Using default 30 minutes."
            )
            return "30"  # Default fallback

    @staticmethod
    async def _get_crm_configuration(
        tenant_name: str = "gene",
    ) -> dict:
        """
        Fetch Crm CRM configuration from SQL tenant_settings table.

        Defaults to the existing TAM Crm integration setting for the v1 client.

        Returns:
            Crm configuration dictionary

        Raises:
            HTTPException: If configuration is not found or invalid
        """
        try:
            # Get database session
            db = SyncSessionLocal()

            try:
                # Fetch Crm credentials from SQL
                configuration = MarketplaceRepository.get_crm_credentials(
                    db,
                    tenant_name=tenant_name,
                )

                if not configuration:
                    raise HTTPException(
                        status_code=404,
                        detail=(
                            "No active Crm CRM integration found for tenant: "
                            f"{tenant_name}"
                        ),
                    )

                # Validate required fields
                required_fields = [
                    "apiBaseUrl",
                    "clientID",
                    "clientSecret",
                    "username",
                    "password",
                ]

                for field in required_fields:
                    if not configuration.get(field):
                        raise HTTPException(
                            status_code=400,
                            detail=f"Missing required Crm configuration field: {field}",
                        )

                logger.debug(
                    f"Successfully retrieved Crm configuration for tenant: {tenant_name}"
                )
                return configuration
            finally:
                db.close()

        except HTTPException:
            raise
        except Exception as e:
            logger.error(
                f"Error fetching Crm configuration for tenant {tenant_name}: {e}"
            )

            # Capture Crm configuration fetch error in Sentry
            capture_exception(
                exception=e,
                tags={
                    "service": "post_call_export",
                    "operation": "get_crm_configuration",
                    "tenant": tenant_name,
                },
                contexts={
                    "crm_config": {
                        "source": "sql_tenant_settings",
                        "tenant": tenant_name,
                        "setting_key": MarketplaceRepository.SETTING_KEY,
                    }
                },
                level="error",
            )

            raise HTTPException(
                status_code=500, detail=f"Failed to fetch Crm configuration: {str(e)}"
            )

    @staticmethod
    async def post_call_log_note(
        session_id: str,
        user: User,
        export_response: PostCallExportResponse,
        is_test: bool = False,
        test_session_metadata: Optional[Dict[str, Any]] = None,
    ) -> dict:
        """
        Log post-call note to Crm CRM using the export response data.

        Args:
            session_id: Session ID
            user: User for authentication
            export_response: PostCallExportResponse containing all the data needed for logging
            is_test: If True, skip session status check and use test_session_metadata
            test_session_metadata: Pre-generated session metadata for testing

        Returns:
            Result of the post-call submission to Crm CRM

        Raises:
            ValueError: If required data is missing from export response
            HTTPException: If HCPs are not in user's territory or session validation fails
            Exception: If post-call logging fails
        """
        try:
            # Get session data
            if is_test and test_session_metadata:
                logger.info(f"Using test session metadata for session {session_id}")
                session_data = test_session_metadata
            elif not is_test:
                session_data = await validate_and_get_session(session_id, user)

                if session_data.get("post_call_crm_logging_status") in [
                    "drafted",
                    "submitted",
                ]:
                    raise HTTPException(
                        409,
                        f"Post call already {session_data.get('post_call_crm_logging_status')}",
                    )
            else:
                logger.warning(
                    "Test mode enabled but no test_session_metadata provided"
                )
                session_data = {}

            # Validate HCPs are in user's territory (if we have session data)
            if session_data and session_data.get("hcps"):
                add_breadcrumb(
                    message="Validating HCPs in user territory",
                    category="post_call_log_note",
                    level="info",
                )
                # Convert session_data to HcpTerritoryValidationRequest
                hcp_list = [
                    HcpData(hcp_mdm_id=hcp.get("hcp_mdm_id"))
                    for hcp in session_data.get("hcps", [])
                    if hcp.get("hcp_mdm_id")
                ]
                validation_request = HcpTerritoryValidationRequest(
                    provider_user_id=session_data.get("tam_user_id"),
                    hcps=hcp_list,
                )
                # validation_result = (
                #     await HcpTerritoryValidationService.validate_hcps_in_user_territory(
                #         validation_request
                #     )
                # )
                #
                # # Handle validation errors
                # if validation_result.error:
                #     raise HTTPException(status_code=400, detail=validation_result.error)
                #
                # # Filter session_data HCPs to only include valid ones
                # if validation_result.invalid_hcp_ids:
                #     valid_hcp_ids_set = set(validation_result.valid_hcp_ids)
                #     session_data["hcps"] = [
                #         hcp
                #         for hcp in session_data["hcps"]
                #         if hcp.get("hcp_mdm_id") in valid_hcp_ids_set
                #     ]
                #
                #     # Log the filtering action
                #     logger.info(
                #         f"Filtered HCP list: kept {len(validation_result.valid_hcp_ids)} valid HCPs, "
                #         f"removed {len(validation_result.invalid_hcp_ids)} invalid HCPs from session data"
                #     )

            # Fetch Crm configuration from marketplace table
            crm_config = await PostCallExportService._get_crm_configuration()

            # Extract entities from export response
            entities = {entity.type: entity for entity in export_response.entities}

            # Determine if this has HCO data
            hco_entity = entities.get("HCO")
            has_hco = bool(hco_entity and hco_entity.info and len(hco_entity.info) > 0)
            hco_info = hco_entity.info[0] if has_hco else None

            logger.debug(f"Logging post-call with has_hco={has_hco}")

            # Extract HCP info
            hcp_entity = entities.get("HCP")
            if not hcp_entity or not hcp_entity.info:
                if not Conversations().crm_v1_requires_hcp_site_corp():
                    raise HTTPException(
                        status_code=400,
                        detail="Harness can't create the call if HCPs are missing",
                    )
                raise ValueError("Missing HCP entity data")

            # Build list of HCPs with their account IDs
            hcps_list = []
            for hcp_info in hcp_entity.info:
                hcp_account_id = hcp_info.get("provider_account_info", {}).get(
                    "provider_account_id"
                )
                if hcp_account_id:
                    hcps_list.append({"hcp_account_id": hcp_account_id})

            if not hcps_list:
                # Tenants with the relaxed v1 gate let idless/unmatched HCPs
                # through the entry gate, so they can reach here with a non-empty
                # info list but no resolvable account IDs. Surface the same
                # friendly message as the missing-HCP case rather than a raw
                # ValueError.
                if not Conversations().crm_v1_requires_hcp_site_corp():
                    raise HTTPException(
                        status_code=400,
                        detail="Harness can't create the call if HCPs are missing",
                    )
                raise ValueError("No valid HCP account IDs found in entity data")

            # Extract field user info. Existing TAM drafts still send a TAM entity;
            # MSL drafts send MSL, and FIELD_USER is reserved for future callers.
            field_user_entity = PostCallExportService._get_field_user_entity(entities)
            if not field_user_entity or not field_user_entity.info:
                raise ValueError("Missing field user entity data")
            field_user_info = field_user_entity.info[0]
            field_user_id = session_data.get("tam_user_id") or field_user_info.get(
                "account_id"
            )
            field_user_persona = PostCallExportService._get_user_persona(field_user_id)
            persona_config = PostCallExportService._get_persona_crm_config(
                field_user_persona
            )

            # Extract product / conversation / address from the primary HCP. Prefer
            # the first HCP with a resolved provider account (e.g. a manually-added
            # valid HCP): a captured-but-unmatched HCP can sit at info[0] with an
            # empty account and no address, which would otherwise leave the call
            # address blank and fail the required-fields check. Falls back to
            # info[0] when none resolve.
            primary_hcp_info = next(
                (
                    i
                    for i in hcp_entity.info
                    if i.get("provider_account_info", {}).get("provider_account_id")
                ),
                hcp_entity.info[0],
            )
            hcp_provider_site_info = PostCallExportService._get_provider_site_info(
                primary_hcp_info
            )
            hcp_address_fallback_available = (
                not has_hco
                and PostCallExportService._is_hcp_address_fallback(
                    hcp_provider_site_info
                )
            )

            # HCO is optional for MSL too (parity with TAM). Previously MSL logging
            # required an HCO (or an HCP-address fallback); that gate was removed so
            # a rep can log a call without one — the address falls back to the HCP's
            # own in the ``else`` branch below.

            # Products are a shared call-level selection. The FE stores them per-HCP
            # inconsistently — a manually-added HCP (used above for the address) may
            # carry none while the captured HCP does — so take them from whichever
            # HCP info has them. Checks both discussed_products (plural) and
            # discussed_product (singular) for backwards compatibility.
            discussed_products = (
                primary_hcp_info.get("discussed_products")
                or primary_hcp_info.get("discussed_product")
                or next(
                    (
                        i.get("discussed_products") or i.get("discussed_product")
                        for i in hcp_entity.info
                        if i.get("discussed_products") or i.get("discussed_product")
                    ),
                    [],
                )
            )
            # Discussion (conversation, AE/PC flags, reference numbers) is shared
            # call-level data. Like products, it can sit on the captured HCP while
            # the manually-added primary carries an empty conversation, so fall back
            # to whichever HCP info actually holds a conversation.
            discussion = primary_hcp_info.get("discussion") or {}
            if not discussion.get("conversation"):
                for _info in hcp_entity.info:
                    _candidate = _info.get("discussion") or {}
                    if _candidate.get("conversation"):
                        discussion = _candidate
                        break
            conversation_summary = discussion.get("conversation", "")

            # Validate discussed_products is a list
            if not isinstance(discussed_products, list):
                logger.warning("discussed_products is not a list, converting to list")
                discussed_products = [discussed_products] if discussed_products else []

            if not discussed_products:
                raise ValueError("No products found in discussed_products array")

            if field_user_persona == "msl":
                discussed_products = (
                    PostCallExportService._merge_discussion_classifications(
                        discussed_products,
                        session_data.get("post_call_discussion_classifications") or [],
                        overwrite_existing=False,
                    )
                )

            # Validate that at least one product has a topic selected
            products_with_topics = [
                p
                for p in discussed_products
                if p.get("topic")
                or (
                    field_user_persona == "msl"
                    and (
                        PostCallExportService._has_discussion_classification_value(
                            p.get("medical_discussion_topic")
                        )
                        or PostCallExportService._has_discussion_classification_value(
                            p.get("gt_medical_discussion_topic__c")
                        )
                        or PostCallExportService._has_discussion_classification_value(
                            p.get("GT_Medical_Discussion_Topic__c")
                        )
                    )
                )
            ]
            if not products_with_topics:
                raise HTTPException(
                    status_code=400,
                    detail="At least one product with a topic selection is required. Please select a topic for your product(s).",
                )

            # Use only products that have topics selected
            discussed_products = products_with_topics

            # Extract AE and PC flags and reference numbers from discussion object
            ae_flag = discussion.get("ae_flag")
            pc_flag = discussion.get("pc_flag")
            ae_reference_number = discussion.get("ae_reference_number")
            pc_reference_number = discussion.get("pc_reference_number")

            # Extract address info - from HCO if available, otherwise from first HCP
            if has_hco:
                # Use HCO address info
                provider_site_info = PostCallExportService._get_provider_site_info(
                    hco_info
                )
                address_info = provider_site_info.get("address") or {}
                mode_of_interaction = (
                    primary_hcp_info.get("mode_of_interaction")
                    or hco_info.get("mode_of_interaction")
                    or "Other"
                )
                hco_account_id = hco_info.get("provider_account_info", {}).get(
                    "provider_account_id"
                )
                hco_address_id = provider_site_info.get("crm_address_id")
            else:
                # Use first HCP's address info
                provider_site_info = hcp_provider_site_info
                address_info = provider_site_info.get("address") or {}
                mode_of_interaction = primary_hcp_info.get(
                    "mode_of_interaction", "Other"
                )
                hco_account_id = None  # No HCO account for standalone HCP calls
                hco_address_id = provider_site_info.get("crm_address_id")

            # Validate and format datetime using the field user's actual meeting timezone
            meeting_timezone = session_data.get(
                "meeting_timezone", "America/Los_Angeles"
            )
            formatted_datetime, formatted_date = (
                PostCallExportService.validate_and_format_datetime_for_crm(
                    export_response.call_date_time, meeting_timezone
                )
            )

            # Get field-user provider ID to fetch record type IDs
            field_user_provider_id = field_user_info.get("provider_account_id")
            if not field_user_provider_id:
                error_msg = f"{persona_config['entity_label']} provider_account_id not found in mapping table for user_id: {field_user_info.get('account_id')}. User must be mapped to Crm CRM."
                logger.error(error_msg)

                # Capture missing field-user mapping in Sentry
                capture_message(
                    message=f"Missing {persona_config['entity_label']} mapping: {field_user_info.get('account_id')}",
                    level="error",
                    tags={
                        "service": "post_call_export",
                        "error_type": "missing_field_user_mapping",
                        "field_user_id": field_user_info.get("account_id"),
                        "session_id": session_id,
                    },
                    contexts={
                        "field_user_info": field_user_info,
                        "session": {"session_id": session_id},
                    },
                )

                raise HTTPException(status_code=400, detail=error_msg)

            # Fetch call record type ID, discussion record type ID, and territory ID from mapping table
            call_record_type_id = None
            call_discussion_record_type_id = None
            territory_id = None
            if field_user_provider_id:
                if field_user_persona == "tam":
                    call_record_type_id = (
                        await PostCallExportService.get_tam_call_record_type_id(
                            field_user_provider_id
                        )
                    )
                    call_discussion_record_type_id = await PostCallExportService.get_tam_call_discussion_record_type_id(
                        field_user_provider_id
                    )
                else:
                    call_record_type_id = (
                        await PostCallExportService.get_call_record_type_id(
                            field_user_provider_id,
                            mapping_type=persona_config[
                                "call_record_type_mapping_type"
                            ],
                        )
                    )
                    call_discussion_record_type_id = (
                        await PostCallExportService.get_call_discussion_record_type_id(
                            field_user_provider_id,
                            mapping_type=persona_config[
                                "call_discussion_record_type_mapping_type"
                            ],
                        )
                    )

                territory_detail = await PostCallExportService.get_tam_territory_detail(
                    field_user_provider_id,
                    territory_mapping_type=persona_config["territory_mapping_type"],
                )

                territory_id = (
                    territory_detail.get("provider_value") if territory_detail else None
                )

                if field_user_persona == "msl" and hcp_address_fallback_available:
                    # HCP-only MSL fallback should use the MSL Meeting Brief record types.
                    call_record_type_id = (
                        PostCallExportService.MSL_HCP_LEVEL_CALL_RECORD_TYPE_ID
                    )
                    call_discussion_record_type_id = (
                        PostCallExportService.MSL_HCP_LEVEL_DISCUSSION_RECORD_TYPE_ID
                    )

                # Validate that required mappings are found
                missing_mappings = []
                if not call_record_type_id:
                    missing_mappings.append(
                        f"Call Record Type ({persona_config['call_record_type_mapping_type']})"
                    )
                if not call_discussion_record_type_id:
                    missing_mappings.append(
                        f"Call Discussion Record Type ({persona_config['call_discussion_record_type_mapping_type']})"
                    )
                if not territory_id:
                    missing_mappings.append(
                        f"Territory ({persona_config['territory_mapping_type']})"
                    )

                if missing_mappings:
                    error_msg = f"Required mapping(s) not found for {persona_config['entity_label']} provider_id {field_user_provider_id}: {', '.join(missing_mappings)}. These mappings are required for post-call logging."
                    logger.error(error_msg)

                    # Capture missing mappings in Sentry
                    capture_message(
                        message=f"Missing required {persona_config['entity_label']} mappings: {', '.join(missing_mappings)}",
                        level="error",
                        tags={
                            "service": "post_call_export",
                            "error_type": "missing_required_mappings",
                            "field_user_provider_id": field_user_provider_id,
                            "session_id": session_id,
                            "missing_count": str(len(missing_mappings)),
                        },
                        contexts={
                            "field_user_info": {
                                "field_user_provider_id": field_user_provider_id,
                                "field_user_id": field_user_info.get("account_id"),
                                "field_user_name": field_user_info.get("name"),
                            },
                            "missing_mappings": {
                                "types": missing_mappings,
                                "call_record_type_id": call_record_type_id,
                                "call_discussion_record_type_id": call_discussion_record_type_id,
                                "territory_id": territory_id,
                            },
                            "session": {"session_id": session_id},
                        },
                    )

                    raise HTTPException(status_code=400, detail=error_msg)

            # Create PostCallRequest with multiple HCPs and products
            post_call_request = PostCallRequest(
                hco_account_id=hco_account_id,
                hcps=hcps_list,
                post_call_log_datetime=formatted_datetime,
                post_call_log_date=formatted_date,
                post_call_log_medium=PostCallExportService._get_mode_of_interaction(
                    mode_of_interaction,
                    persona=field_user_persona,
                ),
                call_status=CallStatus.SAVED,
                call_type=CallType.DETAIL_ONLY,
                attendee_type=AttendeeType.PERSON_ACCOUNT,
                hco_address_id=hco_address_id,
                tam_so_id=field_user_provider_id,
                discussed_products=discussed_products,
                conversation_summary=conversation_summary,
                address_line_1=address_info.get("line_1", ""),
                address_line_2=address_info.get("line_2", ""),
                address_city=address_info.get("line_3", ""),
                address_state=address_info.get("state", ""),
                address_zip_code=address_info.get("zip_code", ""),
                hco_address=f"{address_info.get('line_1', '')} {address_info.get('line_2', '')} {address_info.get('line_3', '')}".strip(),
                presentation="",
                post_call_duration=export_response.post_call_duration,
                has_hco=has_hco,
                ae_flag=ae_flag,
                pc_flag=pc_flag,
                ae_reference_number=ae_reference_number,
                pc_reference_number=pc_reference_number,
                call_record_type_id=call_record_type_id,
                call_discussion_record_type_id=call_discussion_record_type_id,
                territory_id=territory_id,
                persona=field_user_persona,
                hco_name=(
                    hco_info.get("account_info", {}).get("name") if hco_info else None
                ),
            )

            # Log the post-call note with session ID for S3 logging
            result = await log_post_call(post_call_request, crm_config, session_id)
            # TODO: Iterate to each of the object and where to store the response

            # Update integration status to "drafted" on successful logging (skip for tests)
            if result.get("success") and not is_test:
                try:
                    await Conversations().update_integration_status(
                        session_id=session_id,
                        user_id=user.sub or user.id,
                        integration_type="post_call_crm_logging",
                        new_status="drafted",
                        user_email=user.email,
                    )
                    logger.debug(
                        f"Updated integration status to 'drafted' for session {session_id}"
                    )
                except Exception as status_update_error:
                    logger.warning(
                        f"Failed to update integration status for session {session_id}: {status_update_error}"
                    )
                    # Don't fail the entire operation if status update fails

                # Update ae_flag, pc_flag, and reference numbers in session if they were provided (skip for tests)
                if not is_test:
                    try:
                        fields_to_update = {}
                        if ae_flag is not None:
                            fields_to_update["aeFlag"] = ae_flag
                        if pc_flag is not None:
                            fields_to_update["pcFlag"] = pc_flag
                        if ae_reference_number is not None:
                            fields_to_update["aeReferenceNumber"] = ae_reference_number
                        if pc_reference_number is not None:
                            fields_to_update["pcReferenceNumber"] = pc_reference_number

                        if fields_to_update:
                            await Conversations().update_session_fields(
                                session_id=session_id,
                                user_id=user.sub or user.id,
                                fields=fields_to_update,
                                user_email=user.email,
                            )
                            logger.debug(
                                f"Updated session fields for {session_id}: {fields_to_update}"
                            )
                    except Exception as flag_update_error:
                        logger.warning(
                            f"Failed to update flags for session {session_id}: {flag_update_error}"
                        )
                        # Don't fail the entire operation if flag update fails

            logger.debug(
                "Post-call note logged successfully",
                extra={
                    "hco_account_id": post_call_request.hco_account_id,
                    "hcp_count": len(post_call_request.hcps),
                    "success": result.get("success"),
                },
            )

            # Parse composite response to extract created record IDs and build enhanced response
            composite_response = result.get("result", {}).get("compositeResponse", [])
            created_records = []
            call_ids = []
            discussion_ids = []

            for response in composite_response:
                if response.get("httpStatusCode") in [200, 201]:
                    record_id = response.get("body", {}).get("id")
                    reference_id = response.get("referenceId", "")

                    if record_id:
                        record_info = {"id": record_id, "reference": reference_id}

                        # Categorize by type
                        if "call" in reference_id.lower():
                            call_ids.append(record_id)
                            record_info["type"] = "Call"
                        elif "discussion" in reference_id.lower():
                            discussion_ids.append(record_id)
                            record_info["type"] = "Discussion"
                        elif "detail" in reference_id.lower():
                            record_info["type"] = "Detail"
                        else:
                            record_info["type"] = "Other"

                        created_records.append(record_info)

            # Send Slack notification for successful CRM save
            if result.get("success") and not is_test:
                try:
                    PostCallSlackNotifier().send_crm_save_success(
                        session_id=session_id,
                        tam_name=field_user_info.get("name", "Unknown"),
                        hcp_count=len(hcps_list),
                        call_count=len(call_ids),
                        discussion_count=len(discussion_ids),
                        user_email=user.email,
                        parent_call_id=call_ids[0] if call_ids else "",
                    )
                except Exception:
                    pass  # Never block main flow for notification failure

            # Build enhanced response
            return {
                "success": result.get("success"),
                "message": (
                    f"Draft successfully created in Crm CRM. "
                    f"Created {len(call_ids)} call(s) and {len(discussion_ids)} discussion(s)."
                    if result.get("success")
                    else "Failed to create draft in Crm CRM"
                ),
                "session_id": session_id,
                "status": "drafted" if result.get("success") and not is_test else None,
                "created_records": {
                    "total": len(created_records),
                    "calls": call_ids,
                    "discussions": discussion_ids,
                    "all_records": created_records,
                },
                "crm_response": result,  # Keep original response for debugging
            }

        except Exception as e:
            logger.error(f"Error logging post-call note: {e}")

            # Capture exception in Sentry with detailed context
            capture_exception(
                exception=e,
                tags={
                    "service": "post_call_export",
                    "operation": "post_call_log_note",
                    "session_id": session_id,
                    "is_test": str(is_test),
                },
                contexts={
                    "session": {
                        "session_id": session_id,
                        "is_test": is_test,
                    },
                    "user": {
                        "user_id": user.sub,
                        "email": user.email,
                    },
                    "export_response": {
                        "call_datetime": (
                            export_response.call_date_time if export_response else None
                        ),
                        "provider": (
                            export_response.provider if export_response else None
                        ),
                        "status": export_response.status if export_response else None,
                    },
                },
                level="error",
            )

            # Send Slack notification for CRM save failure
            if not is_test:
                try:
                    PostCallSlackNotifier().send_crm_save_failure(
                        session_id=session_id,
                        user_email=user.email,
                        error_message=str(e),
                    )
                except Exception:
                    pass  # Never block main flow for notification failure

            raise
