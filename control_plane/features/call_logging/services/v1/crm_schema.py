"""Copied from ``integrations/services/crm_schema/crm_schema_service.py``.
Changes: imports point at this feature's v1 copies and
``connectors.crm.crm.v1``; nothing else changed.
"""

from copy import deepcopy
from typing import Optional

from fastapi import HTTPException
from libs.data_models.integrations.post_call_crm_logging.post_call_crm_logging_request_models import (
    PostCallCrmUserLoggingConfigRequest,
)
from libs.database import user_repository
from libs.logging.logging import get_logger

from control_plane.connectors.crm.crm.v1.picklist_values import (
    get_msl_activity_options_from_crm,
    normalize_picklist_options,
)
from control_plane.features.call_logging.services.stores import (
    external_crm_mappings as external_crm_mapping_repository,
)
from control_plane.features.call_logging.services.v1.hco_lookup import HcoLookupService
from control_plane.features.call_logging.services.v1.post_call_export import (
    PostCallExportService,
)
from control_plane.features.call_logging.services.v1.post_call_logging_constants import (
    get_post_call_schema_config,
)

logger = get_logger(__name__)
hco_lookup_service = HcoLookupService()


class CrmSchemaService:
    MSL_ACTIVITY_OBJECT_API_NAME = "Call2_Discussion_vod__c"
    MSL_ACTIVITY_FIELD_API_NAME = "Activity__c"
    MSL_ACTIVITY_PICKLIST_API_VERSION = "v52.0"

    @staticmethod
    def _normalize_persona(persona: Optional[str]) -> str:
        normalized = (persona or "tam").strip().lower()
        return normalized or "tam"

    @staticmethod
    def _field_user_mapping_type(persona: Optional[str]) -> str:
        return "MSL" if CrmSchemaService._normalize_persona(persona) == "msl" else "TAM"

    @staticmethod
    def _territory_mapping_type(persona: Optional[str]) -> str:
        return (
            "MSL_TERRITORY"
            if CrmSchemaService._normalize_persona(persona) == "msl"
            else "TAM_TERRITORY"
        )

    @staticmethod
    def _normalize_picklist_options(picklist_response: dict) -> list[dict]:
        return normalize_picklist_options(picklist_response)

    @staticmethod
    def _set_msl_activity_options(
        schema_config: dict, activity_options: list[dict]
    ) -> None:
        schema_config["activity_options"] = activity_options
        schema_config.setdefault("product_discussion", {})["activity_options"] = (
            activity_options
        )

    @staticmethod
    async def _get_msl_activity_options_from_crm() -> list[dict]:
        return await get_msl_activity_options_from_crm()

    @staticmethod
    async def _refresh_msl_activity_options(schema_config: dict, persona: str) -> None:
        if CrmSchemaService._normalize_persona(persona) != "msl":
            return

        # Best-effort: fetch the live Crm Activity__c picklist and inject it as
        # the form's activity options. There is no built-in default list, so if
        # Crm is unreachable or auth fails we leave the schema untouched (the
        # Activity dropdown simply has no options) rather than 500 the entire
        # draft form over a cosmetic enrichment (this call runs before the main
        # try/except).
        try:
            activity_options = (
                await CrmSchemaService._get_msl_activity_options_from_crm()
            )
        except Exception as e:
            logger.error(
                f"MSL activity picklist refresh from Crm failed; "
                f"keeping default activity options: {e}"
            )
            return
        if activity_options:
            CrmSchemaService._set_msl_activity_options(schema_config, activity_options)

    @staticmethod
    async def get_user_persona(provider_user_id: str) -> str:
        """Resolve persona from persona_mapping using provider_user_id."""
        try:
            return CrmSchemaService._normalize_persona(
                user_repository.get_persona_by_provider_user_id(provider_user_id)
            )
        except Exception as e:
            logger.error(f"Error resolving persona for {provider_user_id}: {e}")
            return "tam"

    @staticmethod
    async def _get_user_provider_id_for_persona(
        provider_user_id: str,
        persona: str,
    ) -> Optional[str]:
        """Get a field user's Crm provider ID from PostgreSQL mappings."""
        try:
            if not provider_user_id:
                return None

            mapping = (
                external_crm_mapping_repository.get_mapping_by_type_and_acme_id(
                    entity_type=CrmSchemaService._field_user_mapping_type(persona),
                    acme_id=provider_user_id,
                    provider="crm-salesforce",
                )
            )

            if mapping:
                return mapping.get("provider_id")

            return None

        except Exception as e:
            logger.error(f"Error getting provider ID for {provider_user_id}: {e}")
            return None

    @staticmethod
    async def get_user_provider_id(provider_user_id: str) -> Optional[str]:
        """Get a field user's Crm provider ID after resolving their persona."""
        persona = await CrmSchemaService.get_user_persona(provider_user_id)
        return await CrmSchemaService._get_user_provider_id_for_persona(
            provider_user_id,
            persona=persona,
        )

    @staticmethod
    async def get_tam_provider_id(tam_unix_id: str) -> Optional[str]:
        """Get TAM Crm provider ID from PostgreSQL mapping table."""
        return await CrmSchemaService._get_user_provider_id_for_persona(
            tam_unix_id,
            persona="tam",
        )

    @staticmethod
    async def get_user_post_call_crm_logging_schema(
        request: PostCallCrmUserLoggingConfigRequest,
    ):
        """
        Get user export configuration including all available modes of interaction,
        HCP list, and HCO list for the user.
        """
        persona = await CrmSchemaService.get_user_persona(request.provider_user_id)
        schema_config = deepcopy(get_post_call_schema_config(persona))
        field_user_provider_id = (
            await CrmSchemaService._get_user_provider_id_for_persona(
                request.provider_user_id,
                persona=persona,
            )
        )
        territory_detail = await PostCallExportService.get_tam_territory_detail(
            field_user_provider_id,
            territory_mapping_type=CrmSchemaService._territory_mapping_type(persona),
        )
        if not territory_detail:
            raise HTTPException(
                status_code=400,
                detail="Could not retrieve territory details for your account. Please contact your administrator for assistance.",
            )
        await CrmSchemaService._refresh_msl_activity_options(schema_config, persona)
        try:
            # Get HCP list
            hcp_list = await CrmSchemaService._get_user_hcp_list(
                request.provider_user_id,
                persona=persona,
            )

            # Get HCO list using HcoLookupService. Best-effort: a Crm outage /
            # auth failure degrades to an empty HCO list rather than wiping the
            # HCP list (the outer except returns empty lists) or 500ing the form.
            hco_list = []
            if request.current_hcp_mdm_ids:
                try:
                    # Get HCP provider IDs from mapping table for all HCP MDM IDs
                    hcp_provider_ids = []
                    for hcp_mdm_id in request.current_hcp_mdm_ids:
                        hcp_provider_id = await CrmSchemaService._get_hcp_provider_id(
                            hcp_mdm_id
                        )
                        if hcp_provider_id:
                            hcp_provider_ids.append(hcp_provider_id)

                    if hcp_provider_ids:
                        # Get HCOs from HcoLookupService for all HCP provider IDs
                        hcos = await hco_lookup_service.get_hcos_for_hcps(
                            hcp_provider_ids,
                            persona=persona,
                        )

                        # Filter to only include HCOs that are registered as SITE
                        # in the external CRM mappings table
                        hco_ids = [
                            hco.get("hco_id") for hco in hcos if hco.get("hco_id")
                        ]
                        site_provider_ids = (
                            external_crm_mapping_repository.get_provider_ids_by_type(
                                provider_ids=hco_ids,
                                entity_type="SITE",
                            )
                        )
                        hcos = [
                            hco
                            for hco in hcos
                            if hco.get("hco_id") in site_provider_ids
                        ]

                        # Transform to expected format (label/value)
                        hco_list = [
                            {
                                "label": hco.get("hco_name", ""),
                                "value": hco.get("hco_id", ""),
                            }
                            for hco in hcos
                        ]
                except Exception as e:
                    logger.error(
                        f"HCO lookup from Crm failed; returning empty hco_list: {e}"
                    )
                    hco_list = []

            response = {
                "mode_of_interactions": schema_config["mode_of_interactions"],
                "hcp_list": hcp_list,
                "hco_list": hco_list,
                "product_discussion": schema_config["product_discussion"],
                "tam_profile": {},
                **{
                    key: value
                    for key, value in schema_config.items()
                    if key
                    not in {
                        "mode_of_interactions",
                        "topics",
                        "product_discussion",
                    }
                },
            }
            if "topics" in schema_config:
                response["topics"] = schema_config["topics"]
            return response
        except Exception as e:
            logger.error(f"Error getting user export schema: {e}")
            # Return basic config with empty lists on error
            response = {
                "mode_of_interactions": schema_config["mode_of_interactions"],
                "hcp_list": [],
                "hco_list": [],
                "product_discussion": schema_config["product_discussion"],
                **{
                    key: value
                    for key, value in schema_config.items()
                    if key
                    not in {
                        "mode_of_interactions",
                        "topics",
                        "product_discussion",
                    }
                },
            }
            if "topics" in schema_config:
                response["topics"] = schema_config["topics"]
            return response

    @staticmethod
    async def _get_hcp_provider_id(hcp_mdm_id: str) -> str:
        """
        Get HCP provider ID from the PostgreSQL mapping table using HCP MDM ID.

        Args:
            hcp_mdm_id: HCP MDM ID (acme ID)

        Returns:
            HCP provider ID (Crm Account ID) or empty string if not found
        """
        try:
            if not hcp_mdm_id:
                return ""

            # Get mapping from PostgreSQL
            mapping = (
                external_crm_mapping_repository.get_mapping_by_type_and_acme_id(
                    entity_type="HCP",
                    acme_id=hcp_mdm_id,
                    provider="crm-salesforce",
                )
            )

            if mapping:
                return mapping.get("provider_id", "")
            else:
                return ""

        except Exception as e:
            logger.error(f"Error getting HCP provider ID for MDM ID {hcp_mdm_id}: {e}")
            return ""

    @staticmethod
    async def _get_user_hcp_list(user_id: str, persona: Optional[str] = None):
        """
        Get the aligned HCP list for a user from structured-data Postgres tables.

        Args:
            user_id: User ID to fetch HCP list for

        Returns:
            List of HCP dictionaries with label and value
        """
        normalized_persona = CrmSchemaService._normalize_persona(persona)
        if normalized_persona == "msl":
            from libs.structured_data.queries import list_hcps_for_tam

            rows, _ = list_hcps_for_tam(
                user_id,
                limit=None,
                persona="msl",
                raise_on_error=True,
            )
        else:
            from libs.structured_data.queries import list_aligned_hcps_for_tam

            rows = list_aligned_hcps_for_tam(
                user_id,
                raise_on_error=True,
            )

        hcp_list = []
        for row in rows:
            hcp_mdm_id = row.get("hcp_mdm_id")
            hcp_name = row.get("hcp_name")
            if hcp_mdm_id is None or hcp_name is None:
                continue
            try:
                value = str(int(hcp_mdm_id))
            except (TypeError, ValueError):
                value = str(hcp_mdm_id)
            hcp_list.append({"label": hcp_name, "value": value})
        return hcp_list
