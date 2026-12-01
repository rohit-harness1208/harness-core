"""``libs.database.crm_call_records_repository``'s functions, one transaction each."""

from control_plane.features.call_logging.repositories.crm_call_records import (
    CrmCallRecordRepository,
)
from control_plane.features.call_logging.services.stores import one_transaction

find_existing_call = one_transaction(CrmCallRecordRepository, "find_existing_call")
find_external_call_ids_for_sessions = one_transaction(
    CrmCallRecordRepository, "find_external_call_ids_for_sessions"
)
find_outbound_records_for_sessions = one_transaction(
    CrmCallRecordRepository, "find_outbound_records_for_sessions"
)
find_best_status_by_external_call_id = one_transaction(
    CrmCallRecordRepository, "find_best_status_by_external_call_id"
)
find_logging_session_for_external_call_id = one_transaction(
    CrmCallRecordRepository, "find_logging_session_for_external_call_id"
)
find_logging_sessions_for_external_call_ids = one_transaction(
    CrmCallRecordRepository, "find_logging_sessions_for_external_call_ids"
)
upsert_outbound = one_transaction(CrmCallRecordRepository, "upsert_outbound")
upsert_inbound = one_transaction(CrmCallRecordRepository, "upsert_inbound")
