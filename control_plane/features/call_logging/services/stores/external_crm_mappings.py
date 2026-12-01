"""``libs.database.external_crm_mapping_repository``'s functions, one transaction each."""

from control_plane.features.call_logging.repositories.external_crm_mappings import (
    ExternalCrmMappingRepository,
)
from control_plane.features.call_logging.services.stores import one_transaction

get_mapping_by_type_and_acme_id = one_transaction(
    ExternalCrmMappingRepository, "get_mapping_by_type_and_acme_id"
)
upsert_mapping = one_transaction(ExternalCrmMappingRepository, "upsert_mapping")
get_mapping_by_provider_id = one_transaction(
    ExternalCrmMappingRepository, "get_mapping_by_provider_id"
)
get_acme_ids_by_provider_id = one_transaction(
    ExternalCrmMappingRepository, "get_acme_ids_by_provider_id"
)
get_provider_ids_by_type = one_transaction(
    ExternalCrmMappingRepository, "get_provider_ids_by_type"
)
search_reps = one_transaction(ExternalCrmMappingRepository, "search_reps")
search_hcps = one_transaction(ExternalCrmMappingRepository, "search_hcps")
search_hcos = one_transaction(ExternalCrmMappingRepository, "search_hcos")
search_accounts_by_type_fuzzy = one_transaction(
    ExternalCrmMappingRepository, "search_accounts_by_type_fuzzy"
)
get_products = one_transaction(ExternalCrmMappingRepository, "get_products")
get_hcp_name_from_mdm_id = one_transaction(
    ExternalCrmMappingRepository, "get_hcp_name_from_mdm_id"
)
get_hco_name_from_corp_id = one_transaction(
    ExternalCrmMappingRepository, "get_hco_name_from_corp_id"
)
get_tam_territories = one_transaction(
    ExternalCrmMappingRepository, "get_tam_territories"
)
