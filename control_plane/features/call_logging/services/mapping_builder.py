"""
Crm-acme Mapping Builder

Builds the master mapping table between Crm CRM and acme (TAM, HCP, HCO,
SITE, territories, call record types). Run by hand:
``python scripts/build_crm_mappings.py``.

Copied from ``processors/crm_mapping_builder.py``. Changes: the three database
parts (field users, HCP account ids, the mapping upsert) are
``repositories/mapping_builder.MappingBuilderRepository``, each run in one
``transaction()`` (per batch, and per row on a failed batch: the same commit
points as before); ``AWS_S3_DATA_INGESTION_BUCKET`` comes from Settings (same
default); the v1 Crm SDK is ``connectors.crm.crm.v1``; logging is set up by
the runner, not at import; ``main()`` is the runner's
(``scripts/build_crm_mappings.py``). The persona settings below are one
client's: they move to that client's pack in phase 10.
"""

import csv
import io
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List
from urllib.parse import quote

import boto3
from botocore.exceptions import ClientError
from libs.database.marketplace_repository import MarketplaceRepository
from libs.database.sync_session import SyncSessionLocal
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.connectors.crm.crm.v1.crm_sdk import get_crm_sdk
from control_plane.database.engine import transaction
from control_plane.features.call_logging.repositories.mapping_builder import (
    MappingBuilderRepository,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class PersonaMappingConfig:
    """Defines how a field persona maps acme users to Crm CRM records."""

    persona: str
    user_mapping_type: str
    territory_mapping_type: str
    call_record_type_mapping_type: str
    call_discussion_record_type_mapping_type: str
    record_type_mapping: Dict[str, Dict[str, str]]
    user_lookup_field: str = "GT_Unix_ID__c"


# Client-specific persona settings, copied as-is: they move to the Gene pack in
# phase 10 (architecture client-name allow-list).
TAM_MAPPING_CONFIG = PersonaMappingConfig(
    persona="tam",
    user_mapping_type="TAM",
    territory_mapping_type="TAM_TERRITORY",
    call_record_type_mapping_type="TAM_CALL_RECORD_TYPE_PROFILE",
    call_discussion_record_type_mapping_type="TAM_CALL_DISCUSSION_RECORD_TYPE_ID",
    record_type_mapping={
        "Genentech Commercial Profile": {
            "call_record_type_id": "0125f000000iFIGAA2",
            "call_discussion_record_type_id": "0125f000000iFI6AAM",
        },
        "Genentech Commercial Profile Sample": {
            "call_record_type_id": "0125f000000HSEdAAO",
            "call_discussion_record_type_id": "0125f000000HSESAA4",
        },
    },
)

MSL_MAPPING_CONFIG = PersonaMappingConfig(
    persona="msl",
    user_mapping_type="MSL",
    territory_mapping_type="MSL_TERRITORY",
    call_record_type_mapping_type="MSL_CALL_RECORD_TYPE_PROFILE",
    call_discussion_record_type_mapping_type="MSL_CALL_DISCUSSION_RECORD_TYPE_ID",
    # Primary MSL post-call creation is currently expected to be HCO-level.
    record_type_mapping={
        "Genentech Field Medical Profile": {
            "call_record_type_id": "0125f000000iFIDAA2",
            "call_discussion_record_type_id": "0125f000000iFI1AAM",
        },
    },
)


class CrmMappingBuilder:
    """Builds master mapping table between Crm CRM and acme."""

    PERSONA_MAPPING_CONFIGS = (TAM_MAPPING_CONFIG, MSL_MAPPING_CONFIG)

    def __init__(self):
        """Initialize the mapping builder."""
        self.s3_client = boto3.client("s3")
        # Default only when unset (os.getenv's default); blank is used as-is.
        self.bucket_name = get_settings().storage.data_bucket
        if self.bucket_name is None:
            self.bucket_name = "aws-s3-dev-gene-harness-data-ingestion-bucket"
        self.mappings = []

        logger.info("CrmMappingBuilder initialized")
        logger.info(f"Using S3 bucket: {self.bucket_name}")
        logger.info(
            "Using SQL database for external CRM mappings and marketplace integrations"
        )

    async def _get_crm_configuration(
        self,
        tenant_id: str = "gene",
    ) -> dict:
        """
        Fetch Crm CRM configuration from SQL tenant_settings table.

        Args:
            tenant_id: Tenant ID to fetch configuration for (default: the v1 client)

        Returns:
            Crm configuration dictionary

        Raises:
            Exception: If configuration is not found or invalid
        """
        try:
            logger.info(f"Fetching Crm configuration for tenant: {tenant_id}")

            # Get database session
            db = SyncSessionLocal()

            try:
                # Fetch Crm credentials from SQL
                configuration = MarketplaceRepository.get_crm_credentials(
                    db,
                    tenant_name=tenant_id,
                )

                if not configuration:
                    raise Exception(
                        f"No active Crm CRM integration found for tenant: {tenant_id}"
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
                        raise Exception(
                            f"Missing required Crm configuration field: {field}"
                        )

                logger.info(
                    f"Successfully retrieved Crm configuration for tenant: {tenant_id}"
                )
                return configuration
            finally:
                db.close()

        except Exception as e:
            logger.error(
                f"Error fetching Crm configuration for tenant {tenant_id}: {e}"
            )
            raise

    async def build_mappings(self, tenant_id: str = "gene") -> List[Dict[str, Any]]:
        """
        Build complete mapping table.

        Returns:
            List of mapping records
        """
        logger.info("Starting Crm-acme mapping table creation")

        try:
            crm_sdk = await self._get_crm_sdk(tenant_id=tenant_id)

            for config in self.PERSONA_MAPPING_CONFIGS:
                persona_mappings = await self._build_persona_user_mappings(
                    crm_sdk,
                    config,
                    tenant_id=tenant_id,
                )
                self.mappings.extend(persona_mappings)
                logger.info(
                    f"Built {len(persona_mappings)} "
                    f"{config.user_mapping_type} user/record-type mappings"
                )

                territory_mappings = await self._build_persona_territory_mappings(
                    crm_sdk,
                    persona_mappings,
                    config,
                    tenant_id=tenant_id,
                )
                self.mappings.extend(territory_mappings)
                logger.info(
                    f"Built {len(territory_mappings)} "
                    f"{config.territory_mapping_type} mappings"
                )

            # Account mappings are CRM-account level and share the same Crm IDs
            # for overlapping TAM/MSL HCPs, so build them once and dedupe globally.
            account_mappings = await self._build_account_mappings(
                crm_sdk, tenant_id=tenant_id
            )
            self.mappings.extend(account_mappings)
            logger.info(f"Built {len(account_mappings)} account mappings")

            self.mappings = self._deduplicate_mappings(self.mappings)

            logger.info(f"Total mappings created: {len(self.mappings)}")
            return self.mappings

        except Exception as e:
            logger.error(f"Failed to build mappings: {e}")
            raise

    async def _get_crm_sdk(self, tenant_id: str = "gene"):
        """Create a Crm SDK from the tenant's default CRM integration."""
        crm_config = await self._get_crm_configuration(tenant_id=tenant_id)

        return get_crm_sdk(
            api_base_url=crm_config["apiBaseUrl"],
            client_id=crm_config["clientID"],
            client_secret=crm_config["clientSecret"],
            username=crm_config["username"],
            password=crm_config["password"],
        )

    async def _build_tam_mappings(self, crm_sdk) -> List[Dict[str, Any]]:
        """
        Build TAM mappings from public.users/persona_mapping.

        Args:
            crm_sdk: Crm SDK instance

        Returns:
            List of TAM mapping records
        """
        return await self._build_persona_user_mappings(
            crm_sdk,
            TAM_MAPPING_CONFIG,
        )

    async def _build_persona_user_mappings(
        self,
        crm_sdk,
        config: PersonaMappingConfig,
        tenant_id: str = "gene",
    ) -> List[Dict[str, Any]]:
        """Build field-user mappings for a configured CRM persona."""
        logger.info(f"Building {config.persona.upper()} mappings")

        user_unix_ids = self._get_field_user_ids_from_database(
            tenant_id=tenant_id,
            persona=config.persona,
        )

        if not user_unix_ids:
            logger.warning(
                f"No {config.persona.upper()} provider_user_id values found "
                f"in public.users for tenant {tenant_id}"
            )
            return []

        return await self._query_crm_users(
            crm_sdk,
            user_unix_ids,
            config=config,
            tenant_id=tenant_id,
        )

    def _get_field_user_ids_from_database(
        self,
        tenant_id: str,
        persona: str,
    ) -> List[str]:
        """Load all field users for a tenant/persona from public.users."""
        with transaction() as db:
            result = MappingBuilderRepository(db).field_user_rows(tenant_id, persona)

            user_ids = []
            seen = set()
            for row in result:
                provider_user_id = self._get_row_value(row, "provider_user_id")
                if provider_user_id and provider_user_id not in seen:
                    seen.add(provider_user_id)
                    user_ids.append(provider_user_id)

            logger.info(
                f"Found {len(user_ids)} {persona.upper()} provider_user_id "
                f"values for tenant {tenant_id}"
            )
            return user_ids

    @staticmethod
    def _get_row_value(row: Any, key: str) -> Any:
        """Read a named SQLAlchemy row value while keeping tests easy to mock."""
        if hasattr(row, "_mapping"):
            return row._mapping.get(key)
        return getattr(row, key, None)

    async def _build_account_mappings(
        self, crm_sdk, tenant_id: str = "gene"
    ) -> List[Dict[str, Any]]:
        """
        Build account mappings (HCP, HCO, SITE) from structured HCP tables.

        Args:
            crm_sdk: Crm SDK instance

        Returns:
            List of account mapping records
        """
        logger.info("Building account mappings")

        hcp_data = self._get_hcp_account_data_from_database(tenant_id=tenant_id)

        if not hcp_data:
            logger.warning("No HCP data found in structured tables")
            return []

        # Extract unique External IDs
        external_ids = set()
        mdm_mappings = {}  # Track which IDs map to which acme types

        for row in hcp_data:
            # HCP mapping
            hcp_mdm_id = self._safe_strip(row.get("hcp_mdm_id"))
            if hcp_mdm_id:
                external_ids.add(hcp_mdm_id)
                mdm_mappings[hcp_mdm_id] = ("HCP", hcp_mdm_id)

            # Site mapping (both site_mdm_id and corp_mdm_id can be sites)
            site_mdm_id = self._safe_strip(row.get("site_mdm_id"))
            if site_mdm_id:
                external_ids.add(site_mdm_id)
                mdm_mappings[site_mdm_id] = ("SITE", site_mdm_id)

            # HCO mapping (corp_mdm_id represents healthcare organizations)
            corp_mdm_id = self._safe_strip(row.get("corp_mdm_id"))
            if corp_mdm_id:
                external_ids.add(corp_mdm_id)
                mdm_mappings[corp_mdm_id] = ("HCO", corp_mdm_id)

        logger.info(f"Found {len(external_ids)} unique External IDs")

        if not external_ids:
            logger.warning("No External IDs found in CSV data")
            return []

        # Query Crm CRM for Account records with External_ID_vod__c
        account_mappings = await self._query_crm_accounts(
            crm_sdk, list(external_ids), mdm_mappings
        )

        return account_mappings

    @staticmethod
    def _safe_strip(value: Any) -> str:
        """Normalize nullable structured-data IDs before mapping extraction."""
        if value is None:
            return ""
        return str(value).strip()

    def _get_hcp_account_data_from_database(
        self,
        tenant_id: str = "gene",
    ) -> List[Dict[str, Any]]:
        """
        Load the dim_hcp account identifier columns from structured tables.

        Returns rows shaped like the legacy dim_hcp.csv columns used by the
        mapping builder: hcp_mdm_id, site_mdm_id, and corp_mdm_id.
        """
        with transaction() as db:
            result = MappingBuilderRepository(db).hcp_account_rows(tenant_id)

            rows = []
            for row in result:
                rows.append(
                    {
                        "hcp_mdm_id": self._get_row_value(row, "hcp_mdm_id"),
                        "site_mdm_id": self._get_row_value(row, "site_mdm_id"),
                        "corp_mdm_id": self._get_row_value(row, "corp_mdm_id"),
                    }
                )

            logger.info(
                f"Loaded {len(rows)} HCP account rows from structured tables "
                f"for tenant {tenant_id}"
            )
            return rows

    async def _build_tam_territory_mappings(
        self,
        crm_sdk,
        tam_mappings: List[Dict[str, Any]],
        territory_mapping_type: str = "TAM_TERRITORY",
        tenant_id: str = "gene",
    ) -> List[Dict[str, Any]]:
        """
        Build TAM territory mappings from UserTerritory2Association.

        Args:
            crm_sdk: Crm SDK instance
            tam_mappings: List of TAM mappings from step 1

        Returns:
            List of TAM territory mapping records
        """
        logger.info("Building TAM territory mappings")

        if not tam_mappings:
            logger.warning("No TAM mappings provided for territory mapping")
            return []

        # Extract unique User IDs from TAM mappings
        user_ids = list(
            set([tam["provider_id"] for tam in tam_mappings if tam.get("provider_id")])
        )
        logger.info(f"Found {len(user_ids)} unique User IDs for territory queries")

        if not user_ids:
            logger.warning("No User IDs found in TAM mappings")
            return []

        # Query Crm CRM for UserTerritory2Association records
        territory_mappings = await self._query_crm_user_territories(
            crm_sdk,
            user_ids,
            territory_mapping_type=territory_mapping_type,
            tenant_id=tenant_id,
        )

        return territory_mappings

    async def _build_persona_territory_mappings(
        self,
        crm_sdk,
        persona_mappings: List[Dict[str, Any]],
        config: PersonaMappingConfig,
        tenant_id: str = "gene",
    ) -> List[Dict[str, Any]]:
        """Build territory mappings for the Crm users matched for one persona."""
        user_mappings = [
            mapping
            for mapping in persona_mappings
            if mapping.get("type") == config.user_mapping_type
        ]
        return await self._build_tam_territory_mappings(
            crm_sdk,
            user_mappings,
            territory_mapping_type=config.territory_mapping_type,
            tenant_id=tenant_id,
        )

    async def _query_crm_user_territories(
        self,
        crm_sdk,
        user_ids: List[str],
        territory_mapping_type: str = "TAM_TERRITORY",
        tenant_id: str = "gene",
    ) -> List[Dict[str, Any]]:
        """
        Query Crm CRM for UserTerritory2Association records.

        Args:
            crm_sdk: Crm SDK instance
            user_ids: List of User IDs to query

        Returns:
            List of TAM territory mapping records
        """
        logger.info(f"Querying Crm for territories of {len(user_ids)} users")

        # Batch User IDs for IN query
        batch_size = 200  # Smaller batch for territory queries
        mappings = []

        for i in range(0, len(user_ids), batch_size):
            batch = user_ids[i : i + batch_size]

            # Build IN clause with quoted values
            in_clause = "'" + "','".join(batch) + "'"

            # SOQL query for UserTerritory2Association
            soql = f"SELECT Territory2Id, Territory2.Name, UserId FROM UserTerritory2Association WHERE UserId IN ({in_clause})"
            encoded_soql = quote(soql)

            logger.info(f"Executing SOQL query for batch {i // batch_size + 1}: {soql}")

            try:
                # Ensure authentication before each request
                await crm_sdk.authenticate()

                # Query using Crm SDK with pagination support
                records = []
                next_url = None
                page_count = 0

                while True:
                    page_count += 1

                    if next_url:
                        logger.info(
                            f"Fetching page {page_count} from nextRecordsUrl..."
                        )
                        response = await crm_sdk.get(next_url)
                    else:
                        response = await crm_sdk.get(
                            f"services/data/v60.0/query?q={encoded_soql}"
                        )

                    if not isinstance(response, dict):
                        logger.error(f"Unexpected response type: {type(response)}")
                        break

                    page_records = response.get("records", [])
                    records.extend(page_records)
                    logger.info(
                        f"Page {page_count}: Found {len(page_records)} UserTerritory2Association records"
                    )

                    # Check for more pages
                    next_url = response.get("nextRecordsUrl")
                    if not next_url:
                        break

                logger.info(
                    f"Total {len(records)} UserTerritory2Association records fetched across {page_count} page(s)"
                )

                # Convert to mapping format
                for record in records:
                    territory_name = record.get("Territory2", {}).get("Name", "")
                    user_id = record.get("UserId")

                    if not territory_name:
                        logger.warning(
                            f"Skipping record with no Territory2.Name: {record}"
                        )
                        continue

                    if not user_id:
                        logger.warning(f"Skipping record with no UserId: {record}")
                        continue

                    # Use UserId as acme_id so we can query TAM_TERRITORY by TAM provider_id
                    mapping = {
                        "type": territory_mapping_type,
                        "provider_id": record.get("Territory2Id"),
                        "provider_value": territory_name,
                        "provider_name": territory_name,  # Territory name
                        "provider": "crm-salesforce",
                        "acme_id": user_id,  # TAM's Crm User ID
                        "tenant": tenant_id,
                    }
                    mappings.append(mapping)

            except Exception as e:
                logger.error(
                    f"Failed to query UserTerritory2Association batch {i // batch_size + 1}: {e}"
                )
                continue

        return mappings

    async def _download_csv_from_s3(self, s3_key: str) -> List[Dict[str, Any]]:
        """
        Download and parse CSV file from S3.

        Args:
            s3_key: S3 object key

        Returns:
            List of CSV row dictionaries
        """
        try:
            logger.info(f"Downloading CSV from S3: s3://{self.bucket_name}/{s3_key}")

            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=s3_key)
            csv_content = response["Body"].read().decode("utf-8")

            # Parse CSV
            csv_reader = csv.DictReader(io.StringIO(csv_content))
            data = list(csv_reader)

            logger.info(f"Successfully parsed CSV: {len(data)} rows")
            return data

        except ClientError as e:
            error_code = e.response["Error"]["Code"]
            if error_code == "NoSuchKey":
                logger.warning(f"CSV file not found in S3: {s3_key}")
                return []
            else:
                logger.error(f"Failed to download CSV from S3: {e}")
                raise
        except Exception as e:
            logger.error(f"Failed to parse CSV file: {e}")
            raise

    async def _query_crm_users(
        self,
        crm_sdk,
        tam_unix_ids: List[str],
        config: PersonaMappingConfig = TAM_MAPPING_CONFIG,
        tenant_id: str = "gene",
    ) -> List[Dict[str, Any]]:
        """
        Query Crm CRM for User records with acme field-user IDs.

        Args:
            crm_sdk: Crm SDK instance
            tam_unix_ids: List of field-user Unix IDs to query

        Returns:
            List of TAM mapping records (includes TAM, TAM_CALL_RECORD_TYPE_PROFILE, TAM_CALL_DISCUSSION_RECORD_TYPE_ID)
        """
        logger.info(
            f"Querying Crm for {len(tam_unix_ids)} "
            f"{config.user_mapping_type} Unix IDs"
        )

        # Batch Unix IDs for IN query (Salesforce has query length limits)
        batch_size = 1000  # Larger batch size for efficiency
        mappings = []

        for i in range(0, len(tam_unix_ids), batch_size):
            batch = tam_unix_ids[i : i + batch_size]

            # Build IN clause with quoted values
            in_clause = "'" + "','".join(batch) + "'"

            # SOQL query - now includes Profile_Name_vod__c
            soql = (
                f"SELECT Id, {config.user_lookup_field}, Profile_Name_vod__c "
                f"FROM User WHERE {config.user_lookup_field} IN ({in_clause})"
            )
            encoded_soql = quote(soql)

            logger.info(f"Executing SOQL query for batch {i // batch_size + 1}: {soql}")

            try:
                # Ensure authentication before each request
                await crm_sdk.authenticate()

                # Query using Crm SDK with pagination support
                records = []
                next_url = None
                page_count = 0

                while True:
                    page_count += 1

                    if next_url:
                        logger.info(
                            f"Fetching page {page_count} from nextRecordsUrl..."
                        )
                        response = await crm_sdk.get(next_url)
                    else:
                        response = await crm_sdk.get(
                            f"services/data/v60.0/query?q={encoded_soql}"
                        )

                    if not isinstance(response, dict):
                        logger.error(f"Unexpected response type: {type(response)}")
                        break

                    page_records = response.get("records", [])
                    records.extend(page_records)
                    logger.info(
                        f"Page {page_count}: Found {len(page_records)} User records"
                    )

                    # Check for more pages
                    next_url = response.get("nextRecordsUrl")
                    if not next_url:
                        break

                logger.info(
                    f"Total {len(records)} User records fetched across {page_count} page(s)"
                )

                # Convert to mapping format
                for record in records:
                    user_id = record.get("Id")
                    unix_id = record.get(config.user_lookup_field)
                    profile_name = record.get("Profile_Name_vod__c")

                    # 1. Base field-user mapping
                    mapping = {
                        "type": config.user_mapping_type,
                        "provider_id": user_id,
                        "provider_value": unix_id,
                        "provider_name": "",  # Field-user names not stored in mapping
                        "provider": "crm-salesforce",
                        "acme_id": unix_id,
                        "tenant": tenant_id,
                    }
                    mappings.append(mapping)

                    # 2 & 3. Call record type mappings based on Profile_Name_vod__c
                    if profile_name in config.record_type_mapping:
                        record_types = config.record_type_mapping[profile_name]

                        # Persona call record type mapping
                        call_record_mapping = {
                            "type": config.call_record_type_mapping_type,
                            "provider_id": record_types["call_record_type_id"],
                            "provider_value": record_types["call_record_type_id"],
                            "provider_name": "",  # Record type IDs don't have names
                            "provider": "crm-salesforce",
                            "acme_id": user_id,
                            "tenant": tenant_id,
                        }
                        mappings.append(call_record_mapping)

                        # Persona call discussion record type mapping
                        call_discussion_mapping = {
                            "type": config.call_discussion_record_type_mapping_type,
                            "provider_id": record_types[
                                "call_discussion_record_type_id"
                            ],
                            "provider_value": record_types[
                                "call_discussion_record_type_id"
                            ],
                            "provider_name": "",  # Record type IDs don't have names
                            "provider": "crm-salesforce",
                            "acme_id": user_id,
                            "tenant": tenant_id,
                        }
                        mappings.append(call_discussion_mapping)
                    else:
                        if profile_name:
                            logger.warning(
                                f"Unknown profile type '{profile_name}' for "
                                f"{config.user_mapping_type} User {user_id}, "
                                "skipping call record type mappings"
                            )
                        else:
                            logger.warning(
                                f"No Profile_Name_vod__c found for "
                                f"{config.user_mapping_type} User {user_id}, "
                                "skipping call record type mappings"
                            )

            except Exception as e:
                logger.error(f"Failed to query Users batch {i // batch_size + 1}: {e}")
                continue

        return mappings

    async def _query_crm_accounts(
        self, crm_sdk, external_ids: List[str], mdm_mappings: Dict[str, tuple]
    ) -> List[Dict[str, Any]]:
        """
        Query Crm CRM for Account records with External IDs.

        Args:
            crm_sdk: Crm SDK instance
            external_ids: List of External IDs to query
            mdm_mappings: Mapping from External ID to (type, acme_id)

        Returns:
            List of account mapping records
        """
        logger.info(f"Querying Crm for {len(external_ids)} External IDs")

        # Batch External IDs for IN query
        batch_size = 1000
        mappings = []

        for i in range(0, len(external_ids), batch_size):
            batch = external_ids[i : i + batch_size]

            # Build IN clause with quoted values
            in_clause = "'" + "','".join(batch) + "'"

            # SOQL query
            soql = f"SELECT Id, Name, External_ID_vod__c FROM Account WHERE External_ID_vod__c IN ({in_clause})"
            encoded_soql = quote(soql)

            logger.info(f"Executing SOQL query for batch {i // batch_size + 1}: {soql}")

            try:
                # Ensure authentication before each request
                await crm_sdk.authenticate()

                # Query using Crm SDK with pagination support
                records = []
                next_url = None
                page_count = 0

                while True:
                    page_count += 1

                    if next_url:
                        logger.info(
                            f"Fetching page {page_count} from nextRecordsUrl..."
                        )
                        response = await crm_sdk.get(next_url)
                    else:
                        response = await crm_sdk.get(
                            f"services/data/v60.0/query?q={encoded_soql}"
                        )

                    if not isinstance(response, dict):
                        logger.error(f"Unexpected response type: {type(response)}")
                        break

                    page_records = response.get("records", [])
                    records.extend(page_records)
                    logger.info(
                        f"Page {page_count}: Found {len(page_records)} Account records"
                    )

                    # Check for more pages
                    next_url = response.get("nextRecordsUrl")
                    if not next_url:
                        break

                logger.info(
                    f"Total {len(records)} Account records fetched across {page_count} page(s)"
                )

                # Convert to mapping format
                for record in records:
                    external_id = record.get("External_ID_vod__c")

                    if external_id in mdm_mappings:
                        record_type, acme_id = mdm_mappings[external_id]

                        mapping = {
                            "type": record_type,
                            "provider_id": record.get("Id"),
                            "provider_value": external_id,
                            "provider_name": record.get("Name", ""),
                            "provider": "crm-salesforce",
                            "acme_id": acme_id,
                            "tenant": "gene",
                        }
                        mappings.append(mapping)

            except Exception as e:
                logger.error(
                    f"Failed to query Accounts batch {i // batch_size + 1}: {e}"
                )
                continue

        return mappings

    async def save_mappings_to_s3(
        self, output_file: str = "crm_acme_mappings.csv"
    ):
        """
        Save mappings to S3 bucket in both current and audit locations.

        Args:
            output_file: Output file name
        """
        try:
            if not self.mappings:
                logger.warning("No mappings to save")
                return

            self.mappings = self._deduplicate_mappings(self.mappings)

            # CSV headers based on table schema
            headers = [
                "type",
                "provider_id",
                "provider_value",
                "provider_name",
                "provider",
                "acme_id",
                "tenant",
            ]

            # Create CSV content in memory
            csv_buffer = io.StringIO()
            writer = csv.DictWriter(csv_buffer, fieldnames=headers)
            writer.writeheader()

            for mapping in self.mappings:
                writer.writerow(mapping)

            csv_content = csv_buffer.getvalue()
            csv_buffer.close()

            # Current timestamp for audit folder
            current_timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

            # Define S3 paths
            current_path = f"data/crm-mapping/{output_file}"
            audit_path = f"audit/crm-mapping/{current_timestamp}/{output_file}"

            # Upload to current location
            logger.info(
                f"Uploading mappings to S3: s3://{self.bucket_name}/{current_path}"
            )
            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=current_path,
                Body=csv_content.encode("utf-8"),
                ContentType="text/csv",
            )

            # Upload to audit location
            logger.info(
                f"Uploading mappings to S3: s3://{self.bucket_name}/{audit_path}"
            )
            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=audit_path,
                Body=csv_content.encode("utf-8"),
                ContentType="text/csv",
            )

            logger.info("Mappings successfully saved to S3")
            logger.info(f"Total records: {len(self.mappings)}")
            logger.info(f"Current location: s3://{self.bucket_name}/{current_path}")
            logger.info(f"Audit location: s3://{self.bucket_name}/{audit_path}")

            # Print summary
            type_counts = {}
            for mapping in self.mappings:
                record_type = mapping["type"]
                type_counts[record_type] = type_counts.get(record_type, 0) + 1

            logger.info("Mapping summary:")
            for record_type, count in type_counts.items():
                logger.info(f"  {record_type}: {count} records")

        except Exception as e:
            logger.error(f"Failed to save mappings to S3: {e}")
            raise

    async def save_mappings_to_database(self):
        """
        Save mappings to PostgreSQL database using SQLAlchemy with upsert functionality.
        Uses PostgreSQL INSERT ... ON CONFLICT to handle duplicates.
        """
        try:
            if not self.mappings:
                logger.warning("No mappings to save to database")
                return

            logger.info(f"Saving {len(self.mappings)} mappings to PostgreSQL database")

            # Deduplicate self.mappings BEFORE batching (global deduplication)
            logger.info("Deduplicating mappings globally before database insert...")
            self.mappings = self._deduplicate_mappings(self.mappings)

            # One transaction per batch (and per row on a failed batch): the
            # commit points of the old session's commit() / rollback().
            batch_size = 1000  # Process in batches for better performance
            successful_writes = 0
            failed_writes = 0

            for i in range(0, len(self.mappings), batch_size):
                batch = self.mappings[i : i + batch_size]

                # Opened outside the try, as the old session was: a failure to
                # open it ends the save instead of counting as a failed batch.
                batch_transaction = transaction()
                try:
                    # PostgreSQL INSERT ... ON CONFLICT (type, acme_id, provider)
                    with batch_transaction as db:
                        MappingBuilderRepository(db).upsert_mappings(batch)

                    successful_writes += len(batch)
                    logger.info(
                        f"Successfully processed batch {i // batch_size + 1}/{(len(self.mappings) + batch_size - 1) // batch_size}"
                    )

                except Exception as e:
                    failed_writes += len(batch)
                    logger.error(
                        f"Failed to write batch {i // batch_size + 1}: {str(e)}"
                    )
                    logger.error(f"Error type: {type(e).__name__}")

                    # Try to process records individually to identify problematic ones
                    if len(batch) > 1:
                        logger.info(
                            "Attempting to process batch records individually..."
                        )
                        for idx, mapping in enumerate(batch):
                            try:
                                with transaction() as db:
                                    MappingBuilderRepository(db).upsert_mappings(
                                        [mapping]
                                    )
                                successful_writes += 1
                                failed_writes -= 1  # Correct the count since we initially marked all as failed

                            except Exception as individual_error:
                                logger.error(
                                    f"Failed individual record {idx + 1}: {mapping['type']}#{mapping['acme_id']} - {str(individual_error)}"
                                )

            logger.info(
                f"Database save completed: {successful_writes} successful, {failed_writes} failed"
            )

            if failed_writes > 0:
                logger.warning(
                    "Some writes failed. You may want to retry or check database configuration."
                )

        except Exception as e:
            logger.error(f"Failed to save mappings to database: {e}")
            raise

    def _deduplicate_mappings(
        self,
        mappings: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Keep one mapping per table uniqueness key before S3/database writes."""
        seen_keys = set()
        unique_mappings = []
        duplicates_found = 0

        for mapping in mappings:
            key = (mapping["type"], mapping["acme_id"], mapping["provider"])
            if key not in seen_keys:
                seen_keys.add(key)
                unique_mappings.append(mapping)
            else:
                duplicates_found += 1

        if duplicates_found > 0:
            logger.warning(
                f"Found {duplicates_found} duplicate records across all mappings, "
                "keeping first occurrence"
            )
            logger.info(
                f"Deduplicated: {len(mappings)} -> {len(unique_mappings)} "
                "unique mappings"
            )

        return unique_mappings

    def print_sample_mappings(self, limit: int = 5):
        """Print sample mappings for verification."""
        if not self.mappings:
            logger.info("No mappings to display")
            return

        logger.info(f"Sample mappings (showing first {limit}):")
        for i, mapping in enumerate(self.mappings[:limit]):
            logger.info(f"  {i + 1}. {mapping}")
