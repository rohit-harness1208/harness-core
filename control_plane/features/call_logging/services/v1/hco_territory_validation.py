"""Copied from ``integrations/services/hco_territory_validation/hco_territory_vali
dation_service.py``. Changes: imports point at this feature's v1 copies and
``connectors.crm.crm.v1``; nothing else changed.
"""

import time
from typing import Optional

from fastapi import Request
from libs.commons.user_agent import is_mobile_device
from libs.data_models.integrations.hco_territory_validation_models import (
    HcoTerritoryValidationRequest,
    HcoTerritoryValidationResponse,
)
from libs.database import user_repository
from libs.logging.logging import get_logger
from libs.sentry import capture_exception

from control_plane.connectors.crm.crm.v1.crm_config import get_crm_configuration
from control_plane.connectors.crm.crm.v1.crm_sdk import get_crm_sdk
from control_plane.features.call_logging.services.stores import (
    external_crm_mappings as external_crm_mapping_repository,
)

CRM_CRM_APP_STORE_URL = (
    "https://apps.apple.com/us/app/crm-crm/id1418683646?openExternal=true"
)

logger = get_logger(__name__)


class HcoTerritoryValidationService:
    """Service for validating HCOs are aligned to a field user's territory"""

    @staticmethod
    def _normalize_persona(persona: Optional[str]) -> str:
        normalized = (persona or "tam").strip().lower()
        return "msl" if normalized == "msl" else "tam"

    @staticmethod
    def _field_user_mapping_type(persona: Optional[str]) -> str:
        if HcoTerritoryValidationService._normalize_persona(persona) == "msl":
            return "MSL"
        return "TAM"

    @staticmethod
    def _territory_mapping_type(persona: Optional[str]) -> str:
        return (
            "MSL_TERRITORY"
            if HcoTerritoryValidationService._normalize_persona(persona) == "msl"
            else "TAM_TERRITORY"
        )

    @staticmethod
    async def _get_user_persona(provider_user_id: str) -> str:
        try:
            return HcoTerritoryValidationService._normalize_persona(
                user_repository.get_persona_by_provider_user_id(provider_user_id)
            )
        except Exception as e:
            logger.error(f"Error resolving persona for {provider_user_id}: {e}")
            return "tam"

    @staticmethod
    async def validate_hcos_in_user_territory(
        request: HcoTerritoryValidationRequest,
        http_request: Optional[Request] = None,
    ) -> HcoTerritoryValidationResponse:
        """
        Validate which HCOs are aligned to the authenticated field user's territory.

        Steps:
          1. Resolve field-user unix_id -> Salesforce provider_id
          2. Resolve field-user provider_id -> Territory2Id
          3. Query Crm: Account filtered by HCO IDs + territory
          4. Return aligned HCO IDs and names
        """
        provider_user_id = request.provider_user_id
        hco_provider_ids = request.hco_provider_ids

        overall_start = time.time()
        logger.info(
            f"🕐 Starting HCO territory validation for user {provider_user_id} "
            f"with {len(hco_provider_ids)} HCO provider IDs"
        )

        try:
            # Step 1: Get field user's Salesforce provider ID
            step_start = time.time()
            field_user_persona = await HcoTerritoryValidationService._get_user_persona(
                provider_user_id
            )
            field_user_mapping_type = (
                HcoTerritoryValidationService._field_user_mapping_type(
                    field_user_persona
                )
            )
            territory_mapping_type = (
                HcoTerritoryValidationService._territory_mapping_type(
                    field_user_persona
                )
            )
            field_user_provider_id = (
                await HcoTerritoryValidationService._get_data_from_mapping_table(
                    provider_user_id, field_user_mapping_type
                )
            )
            logger.info(
                f"✅ Step 1 completed in {time.time() - step_start:.3f}s - "
                f"Field user provider ID: {field_user_provider_id}"
            )
            if not field_user_provider_id:
                return HcoTerritoryValidationResponse(
                    aligned=False,
                    aligned_hco_ids=[],
                    aligned_hco_names=[],
                    error="User account not properly configured. Please contact support.",
                )

            # Step 2: Get field user's Territory2Id
            step_start = time.time()
            territory_id = (
                await HcoTerritoryValidationService._get_field_user_territory_id(
                    field_user_provider_id,
                    territory_mapping_type=territory_mapping_type,
                )
            )
            logger.info(
                f"✅ Step 2 completed in {time.time() - step_start:.3f}s - Territory ID: {territory_id}"
            )
            if not territory_id:
                return HcoTerritoryValidationResponse(
                    aligned=False,
                    aligned_hco_ids=[],
                    aligned_hco_names=[],
                    error="User territory not configured. Please contact support.",
                )

            if not hco_provider_ids:
                return HcoTerritoryValidationResponse(
                    aligned=False,
                    aligned_hco_ids=[],
                    aligned_hco_names=[],
                    error=None,
                )

            # Step 3: Initialize Crm SDK
            step_start = time.time()
            crm_config = get_crm_configuration()
            crm_sdk = get_crm_sdk(
                api_base_url=crm_config["apiBaseUrl"],
                client_id=crm_config["clientID"],
                client_secret=crm_config["clientSecret"],
                username=crm_config["username"],
                password=crm_config["password"],
            )
            logger.info(
                f"✅ Step 3 completed in {time.time() - step_start:.3f}s - Crm SDK initialized"
            )

            # Step 4: Query Crm for HCOs in the field user's territory.
            step_start = time.time()
            logger.info(
                f"🔍 DEBUG: Using field_user_provider_id={field_user_provider_id}, "
                f"territory_id={territory_id}, hco_provider_ids={hco_provider_ids}"
            )
            hco_ids_str = "', '".join(hco_provider_ids)
            soql_query = f"""
                SELECT Id, Name
                FROM Account
                WHERE Id IN ('{hco_ids_str}')
                AND Id IN (
                    SELECT objectId FROM objectTerritory2Association
                    WHERE Territory2Id = '{territory_id}'
                )
            """

            response = await crm_sdk._make_soql_request(soql_query)
            records = response.get("records", [])
            logger.info(
                f"✅ Step 4 completed in {time.time() - step_start:.3f}s - "
                f"Crm returned {len(records)} aligned HCO records"
            )

            # Step 5: Build response
            aligned_hco_ids = [record.get("Id") for record in records]
            aligned_hco_names = [record.get("Name", "") for record in records]

            # Add navigation URL if any HCOs are not aligned
            navigation_url = None
            if len(aligned_hco_ids) < len(hco_provider_ids):
                use_mobile_deeplink = http_request is not None and is_mobile_device(
                    http_request
                )
                if use_mobile_deeplink:
                    navigation_url = CRM_CRM_APP_STORE_URL
                else:
                    navigation_url = crm_config.get("apiBaseUrl")

            logger.info(
                f"🎉 HCO territory validation completed in {time.time() - overall_start:.3f}s - "
                f"Aligned HCOs: {len(aligned_hco_ids)}"
            )

            return HcoTerritoryValidationResponse(
                aligned=len(aligned_hco_ids) > 0,
                aligned_hco_ids=aligned_hco_ids,
                aligned_hco_names=aligned_hco_names,
                error=None,
                navigation=navigation_url,
            )

        except Exception as e:
            logger.error(
                f"❌ Error validating HCOs in territory after {time.time() - overall_start:.3f}s: {e}",
                exc_info=True,
            )
            capture_exception(
                exception=e,
                tags={
                    "service": "hco_territory_validation",
                    "operation": "validate_hco_territory",
                },
                contexts={
                    "validation_data": {
                        "user_id": provider_user_id,
                        "hco_count": len(hco_provider_ids),
                    }
                },
                level="error",
            )
            return HcoTerritoryValidationResponse(
                aligned=False,
                aligned_hco_ids=[],
                aligned_hco_names=[],
                error=f"Error validating HCOs: {str(e)}",
            )

    @staticmethod
    async def _get_data_from_mapping_table(
        acme_id: str, entity_type: str
    ) -> Optional[str]:
        """Get provider ID from PostgreSQL mapping table."""
        try:
            if not acme_id:
                return None
            mapping = (
                external_crm_mapping_repository.get_mapping_by_type_and_acme_id(
                    entity_type=entity_type,
                    acme_id=acme_id,
                    provider="crm-salesforce",
                )
            )
            return mapping.get("provider_id") if mapping else None
        except Exception as e:
            logger.error(f"Error getting mapping for {entity_type} {acme_id}: {e}")
            return None

    @staticmethod
    async def _get_field_user_territory_id(
        field_user_provider_id: str,
        territory_mapping_type: str = "TAM_TERRITORY",
    ) -> Optional[str]:
        """Get field user's Territory2Id from PostgreSQL mapping table."""
        try:
            if not field_user_provider_id:
                return None
            territories = external_crm_mapping_repository.get_tam_territories(
                field_user_provider_id,
                "_get_field_user_territory_id",
                territory_mapping_type=territory_mapping_type,
            )
            if territories:
                return territories[0].get("provider_id")
            return None
        except Exception as e:
            logger.error(
                f"Error getting {territory_mapping_type} for field user "
                f"{field_user_provider_id}: {e}"
            )
            return None
