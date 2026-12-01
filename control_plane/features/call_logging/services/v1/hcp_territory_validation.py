"""Copied from ``integrations/services/hcp_territory_validation/hcp_territory_vali
dation_service.py``. Changes: imports point at this feature's v1 copies and
``connectors.crm.crm.v1``; nothing else changed.
"""

import time
from typing import Optional

from fastapi import Request
from libs.commons.user_agent import is_mobile_device
from libs.data_models.integrations.hcp_territory_validation_models import (
    HcpTerritoryValidationRequest,
    HcpTerritoryValidationResponse,
    InvalidHcpDetail,
)
from libs.database import user_repository
from libs.logging.logging import get_logger
from libs.sentry import capture_exception

from control_plane.connectors.crm.crm.v1.crm_config import get_crm_configuration
from control_plane.connectors.crm.crm.v1.crm_sdk import get_crm_sdk
from control_plane.events.sentry import capture_message
from control_plane.features.call_logging.services.stores import (
    external_crm_mappings as external_crm_mapping_repository,
)

logger = get_logger(__name__)

CRM_CRM_APP_STORE_URL = (
    "https://apps.apple.com/us/app/crm-crm/id1418683646?openExternal=true"
)


class HcpTerritoryValidationService:
    """Service for validating HCPs in user territories"""

    @staticmethod
    def _normalize_persona(persona: Optional[str]) -> str:
        normalized = (persona or "tam").strip().lower()
        return "msl" if normalized == "msl" else "tam"

    @staticmethod
    def _field_user_mapping_type(persona: Optional[str]) -> str:
        if HcpTerritoryValidationService._normalize_persona(persona) == "msl":
            return "MSL"
        return "TAM"

    @staticmethod
    def _territory_mapping_type(persona: Optional[str]) -> str:
        return (
            "MSL_TERRITORY"
            if HcpTerritoryValidationService._normalize_persona(persona) == "msl"
            else "TAM_TERRITORY"
        )

    @staticmethod
    async def _get_user_persona(provider_user_id: str) -> str:
        try:
            return HcpTerritoryValidationService._normalize_persona(
                user_repository.get_persona_by_provider_user_id(provider_user_id)
            )
        except Exception as e:
            logger.error(f"Error resolving persona for {provider_user_id}: {e}")
            return "tam"

    @staticmethod
    async def validate_hcps_in_user_territory(
        request: HcpTerritoryValidationRequest,
        http_request: Optional[Request] = None,
    ) -> HcpTerritoryValidationResponse:
        """
        Validate which HCPs belong to the authenticated user's territory.

        Args:
            request: HcpTerritoryValidationRequest containing provider_user_id and list of HCPs
            http_request: FastAPI Request object for device-aware navigation URL

        Returns:
            HcpTerritoryValidationResponse with valid/invalid HCP IDs and details
        """
        provider_user_id = request.provider_user_id
        hcps = request.hcps

        # Start timing
        overall_start_time = time.time()
        logger.info(
            f"🕐 Starting HCP territory validation for user {provider_user_id} with {len(hcps)} HCPs"
        )

        try:
            # Step 1: Get authenticated field user's provider ID
            step_start = time.time()
            field_user_persona = await HcpTerritoryValidationService._get_user_persona(
                provider_user_id
            )
            field_user_mapping_type = (
                HcpTerritoryValidationService._field_user_mapping_type(
                    field_user_persona
                )
            )
            territory_mapping_type = (
                HcpTerritoryValidationService._territory_mapping_type(
                    field_user_persona
                )
            )
            logger.info(
                f"🕐 Step 1: Getting {field_user_mapping_type} provider ID from mapping table"
            )
            field_user_provider_id = (
                await HcpTerritoryValidationService._get_data_from_mapping_table(
                    provider_user_id, field_user_mapping_type
                )
            )
            step_elapsed = time.time() - step_start
            logger.info(
                f"✅ Step 1 completed in {step_elapsed:.3f}s - "
                f"Field user provider ID: {field_user_provider_id}"
            )
            if not field_user_provider_id:
                logger.warning(
                    f"User {provider_user_id} has no {field_user_mapping_type} provider ID mapping"
                )
                return HcpTerritoryValidationResponse(
                    valid_hcp_ids=[],
                    invalid_hcp_ids=[],
                    invalid_hcp_details=[],
                    error="User account not properly configured. Please contact support.",
                )

            # Step 2: Get authenticated user's territory ID
            step_start = time.time()
            logger.info("🕐 Step 2: Getting user territory ID from mapping table")
            user_territory_id = (
                await HcpTerritoryValidationService._get_field_user_territory_id(
                    field_user_provider_id,
                    territory_mapping_type=territory_mapping_type,
                )
            )
            step_elapsed = time.time() - step_start
            logger.info(
                f"✅ Step 2 completed in {step_elapsed:.3f}s - Territory ID: {user_territory_id}"
            )
            if not user_territory_id:
                logger.warning(
                    f"User {provider_user_id} (provider_id: {field_user_provider_id}) has no {territory_mapping_type} mapping"
                )
                return HcpTerritoryValidationResponse(
                    valid_hcp_ids=[],
                    invalid_hcp_ids=[],
                    invalid_hcp_details=[],
                    error="User territory not configured. Please contact support.",
                )

            # Step 3: Extract all HCP MDM IDs
            step_start = time.time()
            logger.info("🕐 Step 3: Extracting HCP MDM IDs")
            if not hcps:
                return HcpTerritoryValidationResponse(
                    valid_hcp_ids=[],
                    invalid_hcp_ids=[],
                    invalid_hcp_details=[],
                    error=None,
                )

            hcp_mdm_ids = []
            for hcp in hcps:
                hcp_mdm_id = hcp.hcp_mdm_id
                if hcp_mdm_id:
                    hcp_mdm_ids.append(hcp_mdm_id)

            if not hcp_mdm_ids:
                return HcpTerritoryValidationResponse(
                    valid_hcp_ids=[],
                    invalid_hcp_ids=[],
                    invalid_hcp_details=[],
                    error=None,
                )

            step_elapsed = time.time() - step_start
            logger.info(
                f"✅ Step 3 completed in {step_elapsed:.3f}s - Extracted {len(hcp_mdm_ids)} HCP IDs"
            )

            # Step 4: Get Crm configuration and initialize SDK
            step_start = time.time()
            logger.info("🕐 Step 4: Getting Crm configuration and initializing SDK")
            crm_config = get_crm_configuration()

            # Initialize Crm SDK
            crm_sdk = get_crm_sdk(
                api_base_url=crm_config["apiBaseUrl"],
                client_id=crm_config["clientID"],
                client_secret=crm_config["clientSecret"],
                username=crm_config["username"],
                password=crm_config["password"],
            )
            step_elapsed = time.time() - step_start
            logger.info(
                f"✅ Step 4 completed in {step_elapsed:.3f}s - Crm SDK initialized"
            )

            # Step 5: Query Crm to check which HCPs are in user's territory
            step_start = time.time()
            logger.info("🕐 Step 5: Querying Crm CRM to validate HCPs in territory")
            external_ids_str = "', '".join(hcp_mdm_ids)
            soql_query = f"""
                SELECT Id, External_ID_vod__c
                FROM Account
                WHERE IsPersonAccount = true
                AND External_ID_vod__c IN ('{external_ids_str}')
                AND Id IN (
                    SELECT ObjectId
                    FROM ObjectTerritory2Association
                    WHERE Territory2Id = '{user_territory_id}'
                )
            """

            response = await crm_sdk._make_soql_request(soql_query)
            records = response.get("records", [])
            step_elapsed = time.time() - step_start
            logger.info(
                f"✅ Step 5 completed in {step_elapsed:.3f}s - Crm returned {len(records)} HCPs in territory"
            )

            # Step 6: Compare results - find HCPs that are in territory vs not in territory
            step_start = time.time()
            logger.info(
                "🕐 Step 6: Comparing results and identifying valid/invalid HCPs"
            )
            found_hcp_ids = {
                record.get("External_ID_vod__c")
                for record in records
                if record.get("External_ID_vod__c")
            }
            invalid_hcp_ids = set(hcp_mdm_ids) - found_hcp_ids
            valid_hcp_ids = list(found_hcp_ids)
            step_elapsed = time.time() - step_start
            logger.info(
                f"✅ Step 6 completed in {step_elapsed:.3f}s - Valid: {len(valid_hcp_ids)}, Invalid: {len(invalid_hcp_ids)}"
            )

            # Step 7: Build invalid HCP details
            step_start = time.time()
            logger.info("🕐 Step 7: Building invalid HCP details for response")
            invalid_hcp_details = []
            if invalid_hcp_ids:
                # Lookup names on-demand from mapping table for invalid HCPs only
                for hcp_id in invalid_hcp_ids:
                    hcp_name = await HcpTerritoryValidationService._get_hcp_name_from_mapping_table(
                        hcp_id
                    )
                    invalid_hcp_details.append(
                        InvalidHcpDetail(
                            mdm_id=hcp_id,
                            name=hcp_name or "Unknown",
                        )
                    )

                logger.warning(
                    f"Found {len(invalid_hcp_ids)} HCPs not in user territory (will be filtered out)"
                )
                capture_message(
                    message=f"HCP territory validation: {len(invalid_hcp_ids)} misaligned HCPs filtered",
                    level="info",
                    tags={
                        "service": "hcp_territory_validation",
                        "operation": "validate_hcp_territory",
                        "misaligned_count": str(len(invalid_hcp_ids)),
                    },
                    contexts={
                        "validation_data": {
                            "user_id": provider_user_id,
                            "user_territory_id": user_territory_id,
                            "total_hcps": len(hcp_mdm_ids),
                            "valid_hcps": len(valid_hcp_ids),
                            "invalid_hcps": len(invalid_hcp_ids),
                            "invalid_hcp_ids": list(invalid_hcp_ids),
                        }
                    },
                )

            step_elapsed = time.time() - step_start
            logger.info(
                f"✅ Step 7 completed in {step_elapsed:.3f}s - Built details for {len(invalid_hcp_details)} invalid HCPs"
            )

            # Log overall completion time
            overall_elapsed = time.time() - overall_start_time
            logger.info(
                f"🎉 HCP territory validation completed in {overall_elapsed:.3f}s - "
                f"Valid: {len(valid_hcp_ids)}, Invalid: {len(invalid_hcp_ids)}"
            )

            # Add navigation URL if there are invalid HCPs
            navigation_url = None
            if invalid_hcp_ids:
                use_mobile_deeplink = http_request is not None and is_mobile_device(
                    http_request
                )
                if use_mobile_deeplink:
                    navigation_url = CRM_CRM_APP_STORE_URL
                else:
                    navigation_url = crm_config.get("apiBaseUrl")
                logger.info(f"Added navigation URL for invalid HCPs: {navigation_url}")

            return HcpTerritoryValidationResponse(
                valid_hcp_ids=valid_hcp_ids,
                invalid_hcp_ids=list(invalid_hcp_ids),
                invalid_hcp_details=invalid_hcp_details,
                navigation=navigation_url,
                error=None,
            )

        except Exception as e:
            overall_elapsed = time.time() - overall_start_time
            logger.error(
                f"❌ Error validating HCPs in user territory after {overall_elapsed:.3f}s: {e}",
                exc_info=True,
            )
            capture_exception(
                exception=e,
                tags={
                    "service": "hcp_territory_validation",
                    "operation": "validate_hcp_territory",
                },
                contexts={
                    "validation_data": {
                        "user_id": provider_user_id,
                        "hcp_count": len(hcps) if hcps else 0,
                        "elapsed_time_seconds": overall_elapsed,
                    }
                },
                level="error",
            )
            # Return error result instead of raising
            return HcpTerritoryValidationResponse(
                valid_hcp_ids=[],
                invalid_hcp_ids=[],
                invalid_hcp_details=[],
                error=f"Error validating HCPs: {str(e)}",
            )

    @staticmethod
    async def _get_data_from_mapping_table(acme_id: str, entityType: str):
        """Get provider ID from PostgreSQL mapping table"""
        try:
            if not acme_id:
                return None

            logger.info(f"Looking up {entityType} with acme_id={acme_id}")

            # Get mapping from PostgreSQL
            mapping = (
                external_crm_mapping_repository.get_mapping_by_type_and_acme_id(
                    entity_type=entityType,
                    acme_id=acme_id,
                    provider="crm-salesforce",
                )
            )

            if mapping:
                provider_id = mapping.get("provider_id")
                logger.debug(
                    f"Found {entityType} account mapping: {acme_id} -> {provider_id}"
                )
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
            return None

    @staticmethod
    async def _get_field_user_territory_id(
        field_user_provider_id: str,
        territory_mapping_type: str = "TAM_TERRITORY",
    ):
        """Get field user's territory ID from PostgreSQL mapping table"""
        try:
            if not field_user_provider_id:
                logger.warning("Missing field_user_provider_id")
                return None

            # Field users can have multiple territories; use the first mapping.
            territories = external_crm_mapping_repository.get_tam_territories(
                field_user_provider_id,
                "_get_field_user_territory_id",
                territory_mapping_type=territory_mapping_type,
            )

            if territories and len(territories) > 0:
                # Return the first territory's provider_id (Territory2Id)
                provider_id = territories[0].get("provider_id")
                return provider_id

            return None

        except Exception as e:
            logger.error(
                f"Error getting {territory_mapping_type} for field user "
                f"{field_user_provider_id}: {e}"
            )
            return None

    @staticmethod
    async def _get_hcp_name_from_mapping_table(hcp_mdm_id: str) -> str:
        """
        Get HCP name from PostgreSQL mapping table using provider_name field.

        Args:
            hcp_mdm_id: HCP MDM ID

        Returns:
            HCP name or empty string if not found
        """
        try:
            if not hcp_mdm_id:
                return ""

            # Use repository's convenience method
            hcp_name = external_crm_mapping_repository.get_hcp_name_from_mdm_id(
                hcp_mdm_id
            )
            return hcp_name

        except Exception as e:
            logger.error(
                f"Error getting HCP name from mapping table for {hcp_mdm_id}: {e}"
            )
            return ""
