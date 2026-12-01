"""
HCO Lookup Service

Service for fetching HCO (Healthcare Organization) information from Crm CRM
based on HCP (Healthcare Professional) associations.

Copied from ``integrations/services/hco_lookup/hco_lookup_service.py``.
Changes: imports point at this feature's v1 copies and
``connectors.crm.crm.v1``; nothing else changed.
"""

from typing import Any, Dict, List

from libs.database.marketplace_repository import MarketplaceRepository
from libs.database.sync_session import SyncSessionLocal
from libs.logging.logging import get_logger
from libs.sentry import capture_exception

from control_plane.connectors.crm.crm.v1.crm_sdk import get_crm_sdk

logger = get_logger(__name__)


class HcoLookupService:
    """Service for looking up HCO information from Crm CRM."""

    @staticmethod
    async def get_hcos_for_hcps(
        hcp_provider_ids: List[str],
        persona: str = "tam",
    ) -> List[Dict[str, Any]]:
        """
        Get HCO information for a list of HCP provider IDs.

        Args:
            hcp_provider_ids: List of HCP Crm Account IDs
            persona: Field-user persona used to select the matching Crm territory role

        Returns:
            List of unique HCOs with their details

        Raises:
            Exception: If Crm query fails
        """
        try:
            if not hcp_provider_ids:
                return []

            # Step 1: Initialize Crm SDK
            crm_sdk = await HcoLookupService._initialize_crm_sdk()

            # Step 2: Query Child_Account_vod__c to get parent HCO accounts
            parent_hcos = await HcoLookupService._get_parent_hcos(
                crm_sdk, hcp_provider_ids, persona=persona
            )

            if not parent_hcos:
                return []

            # Step 3: Get unique parent HCO IDs
            parent_hco_ids = list({hco["parent_hco_id"] for hco in parent_hcos})

            # Step 4: Query Call2_vod__c to get address details for parent HCOs
            hcos_with_addresses = await HcoLookupService._get_hco_addresses(
                crm_sdk, parent_hco_ids
            )

            # Step 5: Merge parent HCO names with address data
            # Create a map of HCO IDs to address data
            address_map = {hco.get("account_id"): hco for hco in hcos_with_addresses}

            result = []

            # Iterate through all parent HCOs, not just those with addresses
            for parent_hco in parent_hcos:
                hco_id = parent_hco.get("parent_hco_id")
                hco_address = address_map.get(hco_id, {})

                result.append(
                    {
                        "hcp_id": parent_hco.get("hcp_id"),
                        "hco_id": hco_id,
                        "hco_name": parent_hco.get("parent_hco_name"),
                        "address": {
                            "line_1": hco_address.get("address_line_1"),
                            "line_2": hco_address.get("address_line_2"),
                            "city": hco_address.get("city"),
                            "state": hco_address.get("state"),
                            "zip_code": hco_address.get("zip_code"),
                            "full_address": hco_address.get("address"),
                        },
                        "crm_address_id": hco_address.get("crm_address_id"),
                        "call_date": hco_address.get("call_date"),
                    }
                )

            # Filter out HCOs without crm_address_id (required field)
            filtered_result = [
                hco
                for hco in result
                if hco.get("crm_address_id")  # Filter out None or empty string
            ]

            # Remove duplicates by hco_id (keep first occurrence)
            unique_hcos_by_id = {}
            unique_hcos = []
            for hco in filtered_result:
                hco_id = hco["hco_id"]
                if hco_id not in unique_hcos_by_id:
                    unique_hco = {
                        key: value for key, value in hco.items() if key != "hcp_id"
                    }
                    unique_hco["hcp_ids"] = []
                    unique_hcos_by_id[hco_id] = unique_hco
                    unique_hcos.append(unique_hco)

                hcp_id = hco.get("hcp_id")
                if hcp_id and hcp_id not in unique_hcos_by_id[hco_id]["hcp_ids"]:
                    unique_hcos_by_id[hco_id]["hcp_ids"].append(hcp_id)

            logger.info(
                f"Filtered HCOs: {len(result)} total -> {len(filtered_result)} with crm_address_id -> {len(unique_hcos)} unique"
            )

            return unique_hcos

        except Exception as e:
            logger.error(f"Error fetching HCOs for HCPs: {e}", exc_info=True)
            capture_exception(
                exception=e,
                tags={"service": "hco_lookup", "operation": "get_hcos_for_hcps"},
                contexts={
                    "request_data": {
                        "hcp_count": len(hcp_provider_ids),
                        "hcp_provider_ids": hcp_provider_ids[
                            :10
                        ],  # First 10 for debugging
                    }
                },
                level="error",
            )
            raise

    @staticmethod
    async def _initialize_crm_sdk():
        """Initialize Crm SDK with credentials from SQL tenant_settings table."""
        try:
            # Get database session
            db = SyncSessionLocal()

            try:
                # Fetch Crm credentials from SQL
                config = MarketplaceRepository.get_crm_credentials(
                    db, tenant_name="gene"
                )

                if not config:
                    raise Exception(
                        "No active Crm CRM integration found for tenant 'gene'"
                    )
            finally:
                db.close()

            # Initialize Crm SDK
            crm_sdk = get_crm_sdk(
                api_base_url=config["apiBaseUrl"],
                client_id=config["clientID"],
                client_secret=config["clientSecret"],
                username=config["username"],
                password=config["password"],
            )

            return crm_sdk

        except Exception as e:
            logger.error(f"Failed to initialize Crm SDK: {e}")
            capture_exception(
                exception=e,
                tags={"service": "hco_lookup", "operation": "initialize_crm_sdk"},
                level="error",
            )
            raise

    @staticmethod
    async def _get_parent_hcos(
        crm_sdk,
        hcp_provider_ids: List[str],
        persona: str = "tam",
    ) -> List[Dict[str, Any]]:
        """
        Query Child_Account_vod__c to get parent HCO accounts for HCPs.

        Args:
            crm_sdk: Initialized Crm SDK
            hcp_provider_ids: List of HCP Crm Account IDs

        Returns:
            List of parent HCO associations with names
        """
        try:
            # Build SOQL query with IN clause
            hcp_ids_str = "', '".join(hcp_provider_ids)
            territory_role = (
                "MSL" if (persona or "").strip().lower() == "msl" else "TAM"
            )
            soql_query = f"""
                SELECT Id, Child_Account_vod__c, Parent_Account_vod__c, Parent_Account_vod__r.Name
                FROM Child_Account_vod__c
                WHERE Child_Account_vod__c IN ('{hcp_ids_str}')
                AND Parent_Account_vod__c IN (
                    SELECT objectId FROM objectTerritory2Association
                    WHERE Territory2.Primary_Role__c LIKE '%{territory_role}'
                )
                AND Parent_Account_vod__r.IsPersonAccount = false
            """

            response = await crm_sdk._make_soql_request(soql_query)
            records = response.get("records", [])

            # Parse results
            parent_hcos = []
            for record in records:
                parent_account = record.get("Parent_Account_vod__r", {})
                parent_hcos.append(
                    {
                        "hcp_id": record.get("Child_Account_vod__c"),
                        "parent_hco_id": record.get("Parent_Account_vod__c"),
                        "parent_hco_name": parent_account.get("Name", ""),
                    }
                )

            return parent_hcos

        except Exception as e:
            logger.error(f"Error querying parent HCOs: {e}", exc_info=True)
            raise

    @staticmethod
    async def _get_hco_addresses(
        crm_sdk, parent_hco_ids: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Query Call2_vod__c to get address details for parent HCO accounts.

        Args:
            crm_sdk: Initialized Crm SDK
            parent_hco_ids: List of parent HCO Account IDs

        Returns:
            List of HCOs with address details
        """
        try:
            # Build SOQL query with IN clause
            hco_ids_str = "', '".join(parent_hco_ids)
            soql_query = f"""
                SELECT
                    Id,
                    Account_vod__c,
                    Address_Line_1_vod__c,
                    Address_Line_2_vod__c,
                    City_vod__c,
                    State_vod__c,
                    Zip_vod__c,
                    Address_vod__c,
                    Parent_Address_Id_vod__c,
                    Call_Date_vod__c
                FROM Call2_vod__c
                WHERE Account_vod__c IN ('{hco_ids_str}')
                ORDER BY Call_Date_vod__c DESC
            """

            response = await crm_sdk._make_soql_request(soql_query)
            records = response.get("records", [])

            # Parse results - group by account and take most recent call
            hco_address_map = {}
            for record in records:
                account_id = record.get("Account_vod__c")
                # Only keep first (most recent) record per account due to ORDER BY Call_Date_vod__c DESC
                if account_id not in hco_address_map:
                    hco_address_map[account_id] = {
                        "account_id": account_id,
                        "address_line_1": record.get("Address_Line_1_vod__c"),
                        "address_line_2": record.get("Address_Line_2_vod__c"),
                        "city": record.get("City_vod__c"),
                        "state": record.get("State_vod__c"),
                        "zip_code": record.get("Zip_vod__c"),
                        "address": record.get("Address_vod__c"),
                        "crm_address_id": record.get("Parent_Address_Id_vod__c"),
                        "call_date": record.get("Call_Date_vod__c"),
                    }

            hcos_with_addresses = list(hco_address_map.values())
            return hcos_with_addresses

        except Exception as e:
            logger.error(f"Error querying HCO addresses: {e}", exc_info=True)
            raise
