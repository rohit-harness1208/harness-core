"""
Crm Post-Call Module

Handles post-call submission to Crm CRM using composite API requests.
Constructs and validates post-call data for logging to Crm CRM.

Copied from ``libs/integrations/crm/crm_post_call.py``. Changes: the S3
bucket is Settings ``crm.integrations_bucket``, read when used
(``_s3_bucket()``) instead of at import; the v1 SDK is
``connectors.crm.crm.v1``.
"""

import asyncio
import json
import time
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

import boto3
from botocore.exceptions import ClientError
from libs.logging.logging import get_logger
from libs.sentry import capture_exception

from control_plane.config import get_settings
from control_plane.connectors.crm.crm.v1.crm_sdk import get_crm_sdk

logger = get_logger(__name__)

# S3 configuration for logging


def _s3_bucket() -> str | None:
    """``AWS_S3_INTEGRATIONS_BUCKET`` (was the import-time module constant ``S3_BUCKET``)."""
    return get_settings().crm.integrations_bucket


S3_PREFIX = "post-call-crm-logging/crm_crm"


class CallChannel(str, Enum):
    """Crm CRM call channel values."""

    FACE_TO_FACE = "Face_to_face_vod"
    VIDEO = "Video_vod"
    PHONE = "Phone_vod"
    EMAIL = "Email_vod"
    MESSAGE = "Message_vod"
    OTHER = "Other_vod"


class CallStatus(str, Enum):
    """Crm CRM call status values."""

    SUBMITTED = "Submitted_vod"
    PLANNED = "Planned_vod"
    SAVED = "Saved_vod"


class CallType(str, Enum):
    """Crm CRM call type values."""

    DETAIL_ONLY = "Detail Only"
    GROUP_DETAIL = "Group Detail"
    INTERACTION_ONLY = "Call Only"
    EVENT_ONLY = "Event Only"
    EVENT_DETAIL = "Event Detail"
    DETAIL_WITH_SAMPLE = "Detail with Sample"
    GROUP_DETAIL_WITH_SAMPLE = "Group Detail with Sample"
    SAMPLE_ONLY = "Sample Only"


class AttendeeType(str, Enum):
    """Crm CRM attendee type values."""

    GROUP_ACCOUNT = "Group_Account_vod"
    CONTACT = "Contact_vod"
    PERSON_ACCOUNT = "Person_Account_vod"
    USER = "User_vod"
    EVENT = "Event_vod"


@dataclass(frozen=True)
class PostCallCompositeConfig:
    created_by_role: str
    detail_type: str
    default_detailed_products: str
    primary_interaction_purpose: Optional[str] = None
    use_msl_call_fields: bool = False
    use_medical_discussion_fields: bool = False
    include_hco_parent_detail_discussion: bool = False
    unique_group_activities: bool = True
    default_indication: str = "None"
    default_discussion_topic: str = "Other"


POST_CALL_COMPOSITE_CONFIG_BY_PERSONA = {
    "tam": PostCallCompositeConfig(
        created_by_role="TAM",
        detail_type="Paper_Detail_vod",
        default_detailed_products="",
    ),
    "msl": PostCallCompositeConfig(
        created_by_role="MSL",
        detail_type="Paper_Detail_vod",
        default_detailed_products="No Product Discussed(General)",
        primary_interaction_purpose="Proactive",
        use_msl_call_fields=True,
        use_medical_discussion_fields=True,
        include_hco_parent_detail_discussion=True,
        unique_group_activities=False,
    ),
}


class PostCallRequest:
    """Data model for post-call submission request."""

    def __init__(
        self,
        hco_account_id: str,
        hcps: List[Dict[str, Any]],
        post_call_log_datetime: str,
        post_call_log_date: str,
        post_call_log_medium: str,
        call_status: str,
        call_type: str,
        attendee_type: str,
        hco_address_id: str,
        tam_so_id: str,
        discussed_products: List[Dict[str, Any]],
        presentation: str,
        conversation_summary: str,
        address_line_1: str,
        address_line_2: str,
        address_city: str,
        address_state: str,
        address_zip_code: str,
        hco_address: str,
        post_call_duration: str,
        has_hco: bool = True,
        ae_flag: Optional[bool] = None,
        pc_flag: Optional[bool] = None,
        ae_reference_number: Optional[str] = None,
        pc_reference_number: Optional[str] = None,
        call_record_type_id: Optional[str] = None,
        call_discussion_record_type_id: Optional[str] = None,
        territory_id: Optional[str] = None,
        persona: str = "tam",
        hco_name: Optional[str] = None,
        detailed_products_display: Optional[str] = None,
        primary_interaction_purpose: str = "Proactive",
        # Deprecated fields (kept for backwards compatibility)
        product_id: Optional[str] = None,
        parent_product_id: Optional[str] = None,
        discussion_topics: Optional[str] = None,
        topic_discussed: str = "Other",
    ):
        """
        Initialize post-call request.

        Args:
            hco_account_id: Healthcare organization account ID
            hcps: List of HCP dictionaries, each containing:
                - hcp_account_id: Healthcare professional account ID
                - Any other HCP-specific data
            post_call_log_datetime: UTC datetime string for call
            post_call_log_date: Date string for call
            post_call_log_medium: Communication channel (see CallChannel enum)
            call_status: Call status (see CallStatus enum)
            call_type: Type of call (see CallType enum)
            attendee_type: Type of attendee (see AttendeeType enum)
            hco_address_id: Healthcare organization address ID
            tam_so_id: Territory Account Manager Salesforce user ID
            discussed_products: List of product dictionaries, each containing:
                - product_id: Product ID
                - parent_product_id: Parent product group ID (Detail_Group_vod__c)
                - product_description: Product description
                - topic: Discussion topic (e.g., "Education", "Other", "Access/Coverage")
            presentation: Presentation used
            conversation_summary: AI-generated conversation summary
            address_line_1: First line of address
            address_line_2: Second line of address
            address_city: City
            address_state: State
            address_zip_code: ZIP code
            hco_address: Full HCO address string
            has_hco: Whether to include parent HCO call (default: True)
            ae_flag: Adverse Event flag (True/False/None)
            pc_flag: Product Complaint flag (True/False/None)
            ae_reference_number: Adverse Event reference number (optional)
            pc_reference_number: Product Complaint reference number (optional)
            call_record_type_id: Call record type ID from TAM profile mapping (optional)
            call_discussion_record_type_id: Call discussion record type ID from TAM profile mapping (optional)
            territory_id: TAM territory ID from TAM_TERRITORY mapping (optional)
            product_id: DEPRECATED - use discussed_products instead
            parent_product_id: DEPRECATED - use discussed_products instead
            discussion_topics: DEPRECATED - use discussed_products instead
            topic_discussed: DEPRECATED - use discussed_products instead
        """
        self.hco_account_id = hco_account_id
        self.hcps = hcps
        self.post_call_log_datetime = post_call_log_datetime
        self.post_call_log_date = post_call_log_date
        self.post_call_log_medium = post_call_log_medium
        self.call_status = call_status
        self.call_type = call_type
        self.attendee_type = attendee_type
        self.hco_address_id = hco_address_id
        self.tam_so_id = tam_so_id
        self.discussed_products = discussed_products
        self.presentation = presentation
        self.conversation_summary = conversation_summary
        self.address_line_1 = address_line_1
        self.address_line_2 = address_line_2
        self.address_city = address_city
        self.post_call_duration = post_call_duration
        self.address_state = address_state
        self.address_zip_code = address_zip_code
        self.hco_address = hco_address
        self.has_hco = has_hco
        self.ae_flag = ae_flag
        self.pc_flag = pc_flag
        self.ae_reference_number = ae_reference_number
        self.pc_reference_number = pc_reference_number
        self.call_record_type_id = call_record_type_id
        self.call_discussion_record_type_id = call_discussion_record_type_id
        self.territory_id = territory_id
        self.persona = (persona or "tam").strip().lower() or "tam"
        self.hco_name = hco_name
        self.detailed_products_display = detailed_products_display
        self.primary_interaction_purpose = primary_interaction_purpose

        # Deprecated fields (backwards compatibility)
        self.product_id = product_id
        self.parent_product_id = parent_product_id
        self.discussion_topics = discussion_topics
        self.topic_discussed = topic_discussed


class PostCallS3Logger:
    """Handles S3 logging for post-call requests and responses."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.s3_client = boto3.client("s3")
        self.base_path = f"{S3_PREFIX}/{session_id}"

    async def log_request(self, request_data: Dict[str, Any]) -> str:
        """
        Log request data to S3.

        Args:
            request_data: Request payload to log

        Returns:
            S3 key where request was stored
        """
        timestamp_ms = int(time.time() * 1000)
        request_key = f"{self.base_path}/request/request_{timestamp_ms}.json"

        try:
            self.s3_client.put_object(
                Bucket=_s3_bucket(),
                Key=request_key,
                Body=json.dumps(request_data, indent=2, default=str),
                ContentType="application/json",
            )
            logger.debug(f"Request logged to S3: s3://{_s3_bucket()}/{request_key}")
            return request_key
        except ClientError as e:
            logger.error(f"Failed to log request to S3: {e}")
            raise

    async def log_response(self, response_data: Dict[str, Any]) -> str:
        """
        Log response data to S3.

        Args:
            response_data: Response payload to log

        Returns:
            S3 key where response was stored
        """
        timestamp_ms = int(time.time() * 1000)
        response_key = f"{self.base_path}/response/response_{timestamp_ms}.json"

        try:
            self.s3_client.put_object(
                Bucket=_s3_bucket(),
                Key=response_key,
                Body=json.dumps(response_data, indent=2, default=str),
                ContentType="application/json",
            )
            logger.debug(f"Response logged to S3: s3://{_s3_bucket()}/{response_key}")
            return response_key
        except ClientError as e:
            logger.error(f"Failed to log response to S3: {e}")
            raise

    async def get_metadata(self) -> Optional[Dict[str, Any]]:
        """
        Get existing metadata for the session.

        Returns:
            Metadata dict if exists, None otherwise
        """
        metadata_key = f"{self.base_path}/metadata.json"

        try:
            response = self.s3_client.get_object(Bucket=_s3_bucket(), Key=metadata_key)
            return json.loads(response["Body"].read())
        except ClientError as e:
            if e.response["Error"]["Code"] == "NoSuchKey":
                return None
            logger.error(f"Failed to get metadata from S3: {e}")
            raise

    async def update_metadata(
        self,
        attempt_number: int,
        request_key: str,
        response_key: str,
        status: str,
        error_message: Optional[str] = None,
    ):
        """
        Update metadata with new attempt information.

        Args:
            attempt_number: Current attempt number
            request_key: S3 key of the request
            response_key: S3 key of the response
            status: Status of the attempt ('success' or 'failed')
            error_message: Error message if failed
        """
        current_time = datetime.utcnow().isoformat() + "Z"

        # Get existing metadata or create new
        metadata = await self.get_metadata() or {
            "session_id": self.session_id,
            "total_attempts": 0,
            "final_status": "pending",
            "created_at": current_time,
            "attempts": [],
        }

        # Add new attempt
        attempt = {
            "attempt_number": attempt_number,
            "timestamp": current_time,
            "request_key": request_key,
            "response_key": response_key,
            "status": status,
        }

        if error_message:
            attempt["error_message"] = error_message

        metadata["attempts"].append(attempt)
        metadata["total_attempts"] = attempt_number
        metadata["final_status"] = status
        metadata["last_attempt_at"] = current_time

        # Save updated metadata
        metadata_key = f"{self.base_path}/metadata.json"

        try:
            self.s3_client.put_object(
                Bucket=_s3_bucket(),
                Key=metadata_key,
                Body=json.dumps(metadata, indent=2, default=str),
                ContentType="application/json",
            )
            logger.debug(f"Metadata updated: s3://{_s3_bucket()}/{metadata_key}")
        except ClientError as e:
            logger.error(f"Failed to update metadata in S3: {e}")
            raise

    async def reset_for_new_request(self):
        """
        Reset retry metadata for a new request invocation.
        Archives old attempts and starts fresh with attempt counter at 0.
        """
        metadata = await self.get_metadata()

        if not metadata:
            return  # Nothing to reset

        # Archive old metadata before resetting
        try:
            archive_key = (
                f"{self.base_path}/archives/metadata_{int(time.time() * 1000)}.json"
            )
            self.s3_client.put_object(
                Bucket=_s3_bucket(),
                Key=archive_key,
                Body=json.dumps(metadata, indent=2, default=str),
                ContentType="application/json",
            )
            logger.debug(f"Archived old metadata to: s3://{_s3_bucket()}/{archive_key}")
        except Exception as e:
            logger.warning(f"Failed to archive old metadata: {e}")

        # Delete current metadata to start fresh
        metadata_key = f"{self.base_path}/metadata.json"
        try:
            self.s3_client.delete_object(Bucket=_s3_bucket(), Key=metadata_key)
            logger.debug("Reset metadata for new request invocation")
        except Exception as e:
            logger.warning(f"Failed to delete old metadata: {e}")

    async def get_retry_info(self, is_fresh_request: bool = False) -> Dict[str, Any]:
        """
        Get retry information for the session.

        Args:
            is_fresh_request: If True, this is a new request invocation (not a retry within the same batch)

        Returns:
            Dict with retry info: {should_retry: bool, attempt_number: int, last_error: str}
        """
        metadata = await self.get_metadata()

        # If this is a fresh request and we have old metadata, reset it
        if is_fresh_request and metadata:
            await self.reset_for_new_request()
            metadata = None

        if not metadata:
            return {"should_retry": True, "attempt_number": 1, "last_error": None}

        total_attempts = metadata.get("total_attempts", 0)
        final_status = metadata.get("final_status")
        last_attempt = (
            metadata.get("attempts", [])[-1] if metadata.get("attempts") else {}
        )

        # Don't retry if already successful or too many attempts in current batch
        should_retry = final_status != "success" and total_attempts < 3

        return {
            "should_retry": should_retry,
            "attempt_number": total_attempts + 1,
            "last_error": last_attempt.get("error_message"),
        }

    async def get_session_response_data(self) -> Optional[Dict[str, Any]]:
        """
        Get the latest response data for the session from S3.

        Returns:
            Response data dict if exists, None otherwise
        """
        metadata = await self.get_metadata()
        if not metadata or not metadata.get("attempts"):
            return None

        # Get the latest attempt
        latest_attempt = metadata["attempts"][-1]
        response_key = latest_attempt.get("response_key")

        if not response_key:
            return None

        try:
            response = self.s3_client.get_object(Bucket=_s3_bucket(), Key=response_key)
            return json.loads(response["Body"].read())
        except ClientError as e:
            if e.response["Error"]["Code"] == "NoSuchKey":
                return None
            logger.error(f"Failed to get response data from S3: {e}")
            raise

    async def log_detailed_records(self, detailed_records: List[Dict[str, Any]]) -> str:
        """
        Log detailed record responses to S3.

        Args:
            detailed_records: List of detailed record responses from individual API calls

        Returns:
            S3 key where detailed records were stored
        """
        timestamp_ms = int(time.time() * 1000)
        detailed_key = f"{self.base_path}/detailed_records/detailed_{timestamp_ms}.json"

        try:
            self.s3_client.put_object(
                Bucket=_s3_bucket(),
                Key=detailed_key,
                Body=json.dumps(
                    {
                        "session_id": self.session_id,
                        "timestamp": datetime.utcnow().isoformat() + "Z",
                        "detailed_records": detailed_records,
                    },
                    indent=2,
                    default=str,
                ),
                ContentType="application/json",
            )
            logger.debug(
                f"Detailed records logged to S3: s3://{_s3_bucket()}/{detailed_key}"
            )
            return detailed_key
        except ClientError as e:
            logger.error(f"Failed to log detailed records to S3: {e}")
            raise


async def fetch_record_details_parallel(
    crm_sdk, composite_response: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Fetch detailed records in parallel from the composite response location URLs.

    Args:
        crm_sdk: Authenticated Crm SDK instance
        composite_response: List of composite response items with Location headers

    Returns:
        List of detailed record responses
    """

    async def fetch_single_record(response_item: Dict[str, Any]) -> Dict[str, Any]:
        """Fetch a single record's details."""
        try:
            reference_id = response_item.get("referenceId", "unknown")
            body = response_item.get("body", {})

            if not body.get("success", False):
                logger.warning(f"Skipping failed record: {reference_id}")
                return {
                    "reference_id": reference_id,
                    "success": False,
                    "error": "Original composite request failed",
                }

            # Extract location URL
            location = response_item.get("httpHeaders", {}).get("Location")
            if not location:
                logger.warning(f"No location header for {reference_id}")
                return {
                    "reference_id": reference_id,
                    "success": False,
                    "error": "No location header in response",
                }

            # Remove the base URL part to get just the path
            if location.startswith("/services/data/"):
                api_path = location
            else:
                # Extract path from full URL if needed
                api_path = (
                    location.split("/services/data/")[-1]
                    if "/services/data/" in location
                    else location
                )
                if not api_path.startswith("/"):
                    api_path = "/" + api_path

            logger.debug(f"Fetching detailed record for {reference_id} from {api_path}")

            # Make API call to get full record
            detailed_record = await crm_sdk.get(api_path.lstrip("/"))

            return {
                "reference_id": reference_id,
                "record_id": body.get("id"),
                "success": True,
                "api_path": api_path,
                "detailed_data": detailed_record,
            }

        except Exception as e:
            logger.error(
                f"Failed to fetch detailed record for {response_item.get('referenceId', 'unknown')}: {e}"
            )
            return {
                "reference_id": response_item.get("referenceId", "unknown"),
                "success": False,
                "error": str(e),
            }

    # Filter successful responses that have location headers
    fetchable_responses = [
        item
        for item in composite_response
        if (
            item.get("body", {}).get("success", False)
            and item.get("httpHeaders", {}).get("Location")
        )
    ]

    logger.debug(
        f"Fetching details for {len(fetchable_responses)} successful records in parallel"
    )

    # Execute all fetches in parallel
    detailed_records = await asyncio.gather(
        *[fetch_single_record(item) for item in fetchable_responses],
        return_exceptions=True,
    )

    # Handle any exceptions that were returned
    processed_records = []
    for i, result in enumerate(detailed_records):
        if isinstance(result, Exception):
            logger.error(f"Exception fetching record {i}: {result}")
            processed_records.append(
                {"reference_id": f"record_{i}", "success": False, "error": str(result)}
            )
        else:
            processed_records.append(result)

    successful_fetches = sum(1 for r in processed_records if r.get("success", False))
    logger.debug(
        f"Successfully fetched {successful_fetches}/{len(processed_records)} detailed records"
    )

    return processed_records


async def get_session_detailed_records(
    session_id: str, crm_config: Dict[str, str]
) -> Dict[str, Any]:
    """
    Get detailed records for a session by fetching metadata and response data,
    then making parallel API calls to get full record details.

    Args:
        session_id: Session ID to get detailed records for
        crm_config: Crm configuration dictionary

    Returns:
        Dict containing session info and detailed records

    Raises:
        Exception: If session data cannot be retrieved or API calls fail
    """
    logger.debug(f"Getting detailed records for session: {session_id}")

    try:
        # Initialize S3 logger to get session data
        s3_logger = PostCallS3Logger(session_id)

        # Get metadata
        metadata = await s3_logger.get_metadata()
        if not metadata:
            raise ValueError(f"No metadata found for session: {session_id}")

        # Get latest response data
        response_data = await s3_logger.get_session_response_data()
        if not response_data:
            raise ValueError(f"No response data found for session: {session_id}")

        # Extract composite response
        response_payload = response_data.get("response_payload", {})
        composite_response = response_payload.get("compositeResponse", [])

        if not composite_response:
            raise ValueError(
                f"No composite response found in session data: {session_id}"
            )

        logger.debug(
            f"Found {len(composite_response)} composite responses for session {session_id}"
        )

        # Get Crm SDK for API calls
        crm_sdk = get_crm_sdk(
            api_base_url=crm_config["apiBaseUrl"],
            client_id=crm_config["clientID"],
            client_secret=crm_config["clientSecret"],
            username=crm_config["username"],
            password=crm_config["password"],
        )

        # Fetch detailed records in parallel
        detailed_records = await fetch_record_details_parallel(
            crm_sdk, composite_response
        )

        # Log the detailed records to S3
        detailed_records_key = await s3_logger.log_detailed_records(detailed_records)

        logger.debug(
            f"Successfully fetched {len(detailed_records)} detailed records for session {session_id}",
            extra={
                "session_id": session_id,
                "detailed_records_key": detailed_records_key,
                "successful_fetches": sum(
                    1 for r in detailed_records if r.get("success", False)
                ),
            },
        )

        return {
            "session_id": session_id,
            "metadata": metadata,
            "response_data": response_data,
            "detailed_records": detailed_records,
            "detailed_records_key": detailed_records_key,
            "summary": {
                "total_records": len(detailed_records),
                "successful_fetches": sum(
                    1 for r in detailed_records if r.get("success", False)
                ),
                "failed_fetches": sum(
                    1 for r in detailed_records if not r.get("success", False)
                ),
            },
        }

    except Exception as e:
        logger.error(f"Failed to get detailed records for session {session_id}: {e}")

        # Capture exception in Sentry
        capture_exception(
            exception=e,
            tags={
                "service": "crm_post_call",
                "operation": "get_detailed_records",
                "session_id": session_id,
            },
            contexts={
                "detailed_records_fetch": {
                    "session_id": session_id,
                    "s3_bucket": _s3_bucket(),
                }
            },
            level="error",
        )

        raise


async def log_post_call(
    request: PostCallRequest,
    crm_config: Dict[str, str],
    session_id: Optional[str] = None,
    is_fresh_request: bool = True,
) -> Dict[str, Any]:
    """
    Log post-call activity to Crm CRM with S3 logging support.

    Args:
        request: Post-call request data
        crm_config: Crm configuration dictionary containing:
            - apiBaseUrl: Crm CRM API base URL
            - clientID: OAuth client ID
            - clientSecret: OAuth client secret
            - username: Crm account username
            - password: Crm account password
        session_id: Session ID for S3 logging (optional)
        is_fresh_request: If True, reset retry counter for a new request invocation (default: True)

    Returns:
        Result of the post-call submission

    Raises:
        Exception: If validation fails or submission fails
    """
    s3_logger = None
    request_key = None
    response_key = None
    attempt_number = 1

    try:
        logger.debug(
            "Processing post-call submission",
            extra={
                "hco_account_id": request.hco_account_id,
                "hcp_count": len(request.hcps),
                "call_type": request.call_type,
                "medium": request.post_call_log_medium,
                "session_id": session_id,
                "is_fresh_request": is_fresh_request,
            },
        )

        # Initialize S3 logger if session_id is provided
        if session_id:
            s3_logger = PostCallS3Logger(session_id)

            # Reset metadata if this is a fresh request
            if is_fresh_request:
                retry_info = await s3_logger.get_retry_info(is_fresh_request=True)
                logger.debug(
                    f"Fresh request - starting with attempt {retry_info['attempt_number']}"
                )

        # Validate payload
        _validate_request(request)

        # Check for existing records before submitting (duplicate prevention)
        if session_id:
            # Generate list of external IDs that will be created
            external_ids_to_check = []
            if request.has_hco:
                # WITH HCO: parent_call + N child calls + product details/discussions
                external_ids_to_check.append(f"Acme:parent_call:{session_id}")
                if _get_composite_config(request).include_hco_parent_detail_discussion:
                    for product_idx, product in enumerate(
                        request.discussed_products, start=1
                    ):
                        external_ids_to_check.append(
                            f"Acme:parent_product_detail_product_{product_idx}:{session_id}"
                        )
                        external_ids_to_check.append(
                            f"Acme:parent_discussion_product_{product_idx}:{session_id}"
                        )
                for hcp_idx in range(1, len(request.hcps) + 1):
                    external_ids_to_check.append(
                        f"Acme:child_call_{hcp_idx}:{session_id}"
                    )
                    for product_idx, product in enumerate(
                        request.discussed_products, start=1
                    ):
                        external_ids_to_check.append(
                            f"Acme:product_detail_{hcp_idx}_product_{product_idx}:{session_id}"
                        )
                        external_ids_to_check.append(
                            f"Acme:discussion_{hcp_idx}_product_{product_idx}:{session_id}"
                        )
            else:
                # WITHOUT HCO: N hcp calls + product details/discussions
                for hcp_idx in range(1, len(request.hcps) + 1):
                    external_ids_to_check.append(
                        f"Acme:hcp_call_{hcp_idx}:{session_id}"
                    )
                    for product_idx, product in enumerate(
                        request.discussed_products, start=1
                    ):
                        external_ids_to_check.append(
                            f"Acme:hcp_product_detail_{hcp_idx}_product_{product_idx}:{session_id}"
                        )
                        external_ids_to_check.append(
                            f"Acme:hcp_discussion_{hcp_idx}_product_{product_idx}:{session_id}"
                        )

            logger.debug(
                f"Checking for existing records with {len(external_ids_to_check)} external IDs",
                extra={"session_id": session_id, "external_ids": external_ids_to_check},
            )

            # Get Crm SDK for duplicate check
            crm_sdk = get_crm_sdk(
                api_base_url=crm_config["apiBaseUrl"],
                client_id=crm_config["clientID"],
                client_secret=crm_config["clientSecret"],
                username=crm_config["username"],
                password=crm_config["password"],
            )

            try:
                duplicate_check = await crm_sdk.check_existing_external_ids(
                    external_ids_to_check
                )

                if duplicate_check.get("exists"):
                    logger.warning(
                        f"Duplicate records found for session {session_id}. Skipping post-call creation.",
                        extra={
                            "session_id": session_id,
                            "found_ids": duplicate_check.get("found_ids"),
                            "total_found": len(duplicate_check.get("found_ids", [])),
                        },
                    )

                    # Return early with duplicate info
                    return {
                        "success": False,
                        "duplicate": True,
                        "result": duplicate_check,
                        "message": "Post-call records already exist for this session",
                        "session_id": session_id,
                        "found_records": duplicate_check.get("records", []),
                    }
                else:
                    logger.info(
                        f"No duplicate records found for session {session_id}. Proceeding with creation."
                    )
            except Exception as dup_check_error:
                logger.warning(
                    f"Failed to check for duplicates: {dup_check_error}. Proceeding with creation anyway.",
                    extra={"session_id": session_id},
                )
                # Continue with creation even if duplicate check fails

        # Retry loop: Try up to 3 times within this function call
        max_attempts = 3
        last_error = None

        for attempt in range(1, max_attempts + 1):
            try:
                logger.debug(
                    f"Attempt {attempt}/{max_attempts} for session {session_id}"
                )
                attempt_number = attempt
            except Exception:
                pass

        # Construct composite request with session_id for external IDs
        composite_payload = construct_composite_request(request, session_id)

        # Log request to S3
        if s3_logger:
            request_data = {
                "session_id": session_id,
                "attempt_number": attempt_number,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "request_payload": composite_payload,
                "request_metadata": {
                    "hco_account_id": request.hco_account_id,
                    "hcp_count": len(request.hcps),
                    "call_type": request.call_type,
                    "medium": request.post_call_log_medium,
                },
            }
            request_key = await s3_logger.log_request(request_data)

        # Get Crm SDK and submit
        crm_sdk = get_crm_sdk(
            api_base_url=crm_config["apiBaseUrl"],
            client_id=crm_config["clientID"],
            client_secret=crm_config["clientSecret"],
            username=crm_config["username"],
            password=crm_config["password"],
        )
        result = await crm_sdk.log_post_call_note(composite_payload)

        # Log response to S3
        if s3_logger:
            response_data = {
                "session_id": session_id,
                "attempt_number": attempt_number,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "response_payload": result,
                "response_metadata": {
                    "status_code": 200,  # Assuming success if no exception
                },
            }
            response_key = await s3_logger.log_response(response_data)

        # Validate result
        success = _validate_submission_result(result)
        error_message = None
        detailed_records_key = None

        if success:
            logger.debug(
                "Post-call submission successful",
                extra={
                    "hco_account_id": request.hco_account_id,
                    "hcp_count": len(request.hcps),
                    "composite_responses": len(result.get("compositeResponse", [])),
                    "session_id": session_id,
                    "attempt": attempt_number,
                },
            )

            # Fetch detailed records if we have successful composite responses
            try:
                composite_response = result.get("compositeResponse", [])
                if composite_response and s3_logger:
                    logger.debug(
                        "Fetching detailed records for successful composite responses"
                    )

                    # Fetch detailed records in parallel
                    detailed_records = await fetch_record_details_parallel(
                        crm_sdk, composite_response
                    )

                    # Log detailed records to S3
                    detailed_records_key = await s3_logger.log_detailed_records(
                        detailed_records
                    )

                    logger.debug(
                        f"Fetched and logged {len(detailed_records)} detailed records",
                        extra={
                            "session_id": session_id,
                            "detailed_records_key": detailed_records_key,
                            "successful_fetches": sum(
                                1 for r in detailed_records if r.get("success", False)
                            ),
                        },
                    )

            except Exception as e:
                logger.error(f"Failed to fetch detailed records: {e}")
                # Don't fail the main request for this

        else:
            error_message = f"Crm API validation failed: {result}"
            logger.error(
                "Post-call submission failed",
                extra={
                    "hco_account_id": request.hco_account_id,
                    "hcp_count": len(request.hcps),
                    "result": result,
                    "session_id": session_id,
                    "attempt": attempt_number,
                },
            )

        # Update metadata in S3
        if s3_logger and request_key and response_key:
            await s3_logger.update_metadata(
                attempt_number=attempt_number,
                request_key=request_key,
                response_key=response_key,
                status="success" if success else "failed",
                error_message=error_message,
            )

        return {
            "success": success,
            "result": result,
            "hco_account_id": request.hco_account_id,
            "hcp_count": len(request.hcps),
            "session_id": session_id,
            "attempt_number": attempt_number,
            "s3_logs": (
                {
                    "request_key": request_key,
                    "response_key": response_key,
                    "detailed_records_key": detailed_records_key,
                }
                if s3_logger
                else None
            ),
        }

    except Exception as e:
        error_message = str(e)

        # Log error response to S3 if we have the logger
        if s3_logger:
            try:
                if not response_key:  # Only log if we haven't logged a response yet
                    error_response_data = {
                        "session_id": session_id,
                        "attempt_number": attempt_number,
                        "timestamp": datetime.utcnow().isoformat() + "Z",
                        "error": error_message,
                        "response_metadata": {
                            "status_code": 500,
                            "error_type": type(e).__name__,
                        },
                    }
                    response_key = await s3_logger.log_response(error_response_data)

                # Update metadata with error
                if request_key:
                    await s3_logger.update_metadata(
                        attempt_number=attempt_number,
                        request_key=request_key,
                        response_key=response_key or "error_no_response",
                        status="failed",
                        error_message=error_message,
                    )
            except Exception as s3_error:
                logger.error(f"Failed to log error to S3: {s3_error}")

        logger.error(
            f"Failed to process post-call submission: {e}",
            extra={
                "hco_account_id": request.hco_account_id if request else "unknown",
                "hcp_count": len(request.hcps) if request and request.hcps else 0,
                "error": error_message,
                "session_id": session_id,
                "attempt": attempt_number,
            },
        )

        # Capture exception in Sentry with detailed context
        capture_exception(
            exception=e,
            tags={
                "service": "crm_post_call",
                "operation": "log_post_call",
                "session_id": session_id,
                "attempt_number": str(attempt_number),
            },
            contexts={
                "post_call_request": {
                    "session_id": session_id,
                    "hco_account_id": request.hco_account_id if request else "unknown",
                    "hcp_count": len(request.hcps) if request and request.hcps else 0,
                    "log_medium": (
                        str(request.post_call_log_medium) if request else "unknown"
                    ),
                    "call_datetime": (
                        request.post_call_log_datetime if request else "unknown"
                    ),
                    "attempt_number": attempt_number,
                },
                "s3_logging": {
                    "request_key": request_key,
                    "response_key": response_key,
                    "s3_bucket": _s3_bucket(),
                },
            },
            level="error",
        )

        raise


def _convert_flag_to_crm_value(flag: Optional[bool]) -> str:
    """
    Convert boolean flag to Crm CRM "Yes"/"No" string.

    Args:
        flag: Boolean flag value (True, False, or None)

    Returns:
        "Yes" if True, "No" otherwise (for False or None)
    """
    return "Yes" if flag is True else "No"


def _get_composite_config(request: PostCallRequest) -> PostCallCompositeConfig:
    persona = getattr(request, "persona", "tam") or "tam"
    return POST_CALL_COMPOSITE_CONFIG_BY_PERSONA.get(
        persona, POST_CALL_COMPOSITE_CONFIG_BY_PERSONA["tam"]
    )


def _get_created_by_role(request: PostCallRequest) -> str:
    return _get_composite_config(request).created_by_role


def _get_detail_type(request: PostCallRequest) -> str:
    return _get_composite_config(request).detail_type


def _get_detailed_products_display(request: PostCallRequest) -> str:
    config = _get_composite_config(request)
    if request.detailed_products_display:
        return request.detailed_products_display

    product_names = []
    for product in request.discussed_products:
        name = product.get("product_description")
        detail_group_name = product.get("detail_product_group_name")
        if name and detail_group_name:
            product_names.append(f"{name}({detail_group_name})")
        elif name:
            product_names.append(name)

    return "; ".join(product_names) or config.default_detailed_products


def _get_call_detailed_products_display(request: PostCallRequest) -> str:
    return _get_detailed_products_display(request)


def _add_persona_call_fields(body: Dict[str, Any], request: PostCallRequest) -> None:
    config = _get_composite_config(request)
    if not config.use_msl_call_fields:
        return

    body["GT_Created_by_Role__c"] = config.created_by_role
    body["GT_Primary_Interaction_Purpose__c"] = (
        request.primary_interaction_purpose
        or config.primary_interaction_purpose
        or "Proactive"
    )
    body["Parent_Address_vod__c"] = request.hco_address_id
    body["Detailed_Products_vod__c"] = _get_call_detailed_products_display(request)

    if request.hco_account_id:
        body["Location_Name_vod__c"] = request.hco_account_id
        body["Location_Id_vod__c"] = request.hco_account_id
    if request.hco_name:
        body["Location_Text_vod__c"] = request.hco_name


def _normalize_picklist_value(value: Any, default: str = "") -> str:
    raw_values = value if isinstance(value, list) else [value]
    for raw_value in raw_values:
        if raw_value is None:
            continue
        for candidate in str(raw_value).split(";"):
            normalized_value = candidate.strip()
            if normalized_value:
                return normalized_value

    return default


def _get_discussion_activity_value(product: Dict[str, Any]) -> str:
    return _normalize_picklist_value(
        product.get("activity")
        or product.get("activity__c")
        or product.get("Activity__c")
    )


def _add_discussion_fields(
    body: Dict[str, Any], product: Dict[str, Any], request: PostCallRequest
) -> None:
    config = _get_composite_config(request)
    if not config.use_medical_discussion_fields:
        body["Discussion_Topics__c"] = _normalize_picklist_value(
            product.get("topic"), config.default_discussion_topic
        )
        return

    body["Activity__c"] = _get_discussion_activity_value(product)
    body["Indication__c"] = _normalize_picklist_value(
        product.get("indication")
        or product.get("indication__c")
        or product.get("Indication__c"),
        config.default_indication,
    )
    body["GT_Medical_Discussion_Topic__c"] = _normalize_picklist_value(
        product.get("medical_discussion_topic")
        or product.get("gt_medical_discussion_topic__c")
        or product.get("GT_Medical_Discussion_Topic__c")
        or product.get("topic"),
        config.default_discussion_topic,
    )


def _get_presentation(request: PostCallRequest, product: Dict[str, Any]) -> str:
    return (
        product.get("presentation")
        or product.get("presentation__c")
        or product.get("Presentation__c")
        or request.presentation
        or ""
    )


def construct_composite_request(
    request: PostCallRequest, session_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Construct composite request payload for Crm CRM.

    Creates a composite request with either:
    - WITH HCO (has_hco=True): 1 parent HCO call + N child HCP calls
      (MSL parent and each child with product details and discussion records;
      TAM children only)
    - WITHOUT HCO (has_hco=False): N standalone HCP calls
      (each with product details and discussion records)

    Structure:
    - WITH HCO: 1 + N + product detail/discussion records
      where N = number of HCPs
      1. Parent Call2_vod__c record (HCO)
         - For MSL only, each product also creates:
           - Call2_Detail_vod__c record (product details)
           - Call2_Discussion_vod__c record
      2. For each HCP:
         - Child Call2_vod__c record (HCP) with Parent_Call_vod__c reference
         - For each product:
           - Call2_Detail_vod__c record (product details)
           - Call2_Discussion_vod__c record

    - WITHOUT HCO: N standalone calls + product detail/discussion records
      where N = number of HCPs
      For each HCP:
         - Call2_vod__c record (HCP, standalone)
         - For each product:
           - Call2_Detail_vod__c record (product details)
           - Call2_Discussion_vod__c record

    Args:
        request: Post-call request data with discussed_products array
        session_id: Optional session ID for generating external IDs to prevent duplicates

    Returns:
        Composite request payload for Crm API
    """
    logger.debug(
        f"Constructing composite request for Crm CRM (has_hco={request.has_hco}, hcp_count={len(request.hcps)})"
    )
    _validate_request(request)

    composite_requests = []
    config = _get_composite_config(request)

    if request.has_hco:
        # WITH HCO: Create parent HCO call + child HCP calls
        logger.debug("Creating composite request WITH parent HCO call")

        # Parent call record (HCO/Group Account)
        parent_call_body = {
            "GT_Created_by_Role__c": _get_created_by_role(request),
            "Account_vod__c": request.hco_account_id,
            "Call_Datetime_vod__c": request.post_call_log_datetime,
            "Call_Channel_vod__c": request.post_call_log_medium,
            "Parent_Address_Id_vod__c": request.hco_address_id,
            "zvod_Unique_Group_Activities_vod__c": config.unique_group_activities,
            "Status_vod__c": request.call_status,
            "Call_Date_vod__c": request.post_call_log_date,
            "Call_Type_vod__c": request.call_type,
            "Address_Line_1_vod__c": request.address_line_1,
            "Address_Line_2_vod__c": request.address_line_2,
            "City_vod__c": request.address_city,
            "Duration_vod__c": int(request.post_call_duration),
            "GT_Duration_in_min__c": request.post_call_duration,
            "State_vod__c": request.address_state,
            "Zip_vod__c": request.address_zip_code,
            "Address_vod__c": request.hco_address,
            "Attendee_Type_vod__c": AttendeeType.GROUP_ACCOUNT,
            "OwnerId": request.tam_so_id,
            "Territory_vod__c": request.territory_id or "",
            "Attendees_vod__c": len(request.hcps),
            "GT_Reportable_AE__c": _convert_flag_to_crm_value(request.ae_flag),
            "GT_Reportable_PC__c": _convert_flag_to_crm_value(request.pc_flag),
        }
        _add_persona_call_fields(parent_call_body, request)

        # Add record type ID if provided
        if request.call_record_type_id:
            parent_call_body["RecordTypeId"] = request.call_record_type_id

        # Add reference numbers if provided
        if request.ae_reference_number:
            parent_call_body["GT_AE_Ref__c"] = request.ae_reference_number
        if request.pc_reference_number:
            parent_call_body["GT_PC_Ref__c"] = request.pc_reference_number

        # Add external ID if session_id is provided to prevent duplicates
        if session_id:
            parent_call_body["GT_External_ID__c"] = (
                f"Acme:parent_call:{session_id}"
            )

        parent_call = {
            "method": "POST",
            "url": "/services/data/v52.0/sobjects/Call2_vod__c",
            "referenceId": "refParentCall",
            "body": parent_call_body,
        }
        composite_requests.append(parent_call)

        if config.include_hco_parent_detail_discussion:
            for product_idx, product in enumerate(request.discussed_products, start=1):
                product_id = product.get("product_id")
                parent_product_id = product.get("parent_product_id")

                parent_call_detail_body = {
                    "Call2_vod__c": "@{refParentCall.id}",
                    "Detail_Group_vod__c": parent_product_id,
                    "Detail_Priority_vod__c": product_idx,
                    "Product_vod__c": product_id,
                    "Type_vod__c": _get_detail_type(request),
                }

                if session_id:
                    parent_call_detail_body["GT_External_ID__c"] = (
                        f"Acme:parent_product_detail_product_{product_idx}:{session_id}"
                    )

                parent_call_detail = {
                    "method": "POST",
                    "url": "/services/data/v52.0/sobjects/Call2_Detail_vod__c",
                    "referenceId": f"refParentDetailProduct{product_idx}",
                    "body": parent_call_detail_body,
                }

                parent_call_discussion_body = {
                    "Call2_vod__c": "@{refParentCall.id}",
                    "Account_vod__c": request.hco_account_id,
                    "Detail_Group_vod__c": parent_product_id,
                    "Product_vod__c": product_id,
                    "Presentation__c": _get_presentation(request, product),
                    "GT_Discussion__c": request.conversation_summary,
                }
                _add_discussion_fields(parent_call_discussion_body, product, request)

                composite_requests.append(parent_call_detail)
                if request.call_discussion_record_type_id:
                    parent_call_discussion_body["RecordTypeId"] = (
                        request.call_discussion_record_type_id
                    )

                if session_id:
                    parent_call_discussion_body["GT_External_ID__c"] = (
                        f"Acme:parent_discussion_product_{product_idx}:{session_id}"
                    )

                parent_call_discussion = {
                    "method": "POST",
                    "url": "/services/data/v52.0/sobjects/Call2_Discussion_vod__c",
                    "referenceId": f"refParentDiscussionProduct{product_idx}",
                    "body": parent_call_discussion_body,
                }
                composite_requests.append(parent_call_discussion)

        # Loop through HCPs and create child calls with Parent_Call_vod__c reference
        for idx, hcp in enumerate(request.hcps, start=1):
            hcp_account_id = hcp.get("hcp_account_id")

            # Child call record (HCP/Person Account)
            child_call_body = {
                "GT_Created_by_Role__c": _get_created_by_role(request),
                "Account_vod__c": hcp_account_id,
                "Call_Datetime_vod__c": request.post_call_log_datetime,
                "Call_Date_vod__c": request.post_call_log_date,
                "Parent_Call_vod__c": "@{refParentCall.id}",  # Reference to parent call
                "Call_Channel_vod__c": request.post_call_log_medium,
                "zvod_Unique_Group_Activities_vod__c": config.unique_group_activities,
                "Status_vod__c": request.call_status,
                "Call_Type_vod__c": request.call_type,
                "Parent_Address_Id_vod__c": request.hco_address_id,
                "Address_Line_1_vod__c": request.address_line_1,
                "Address_Line_2_vod__c": request.address_line_2,
                "City_vod__c": request.address_city,
                "State_vod__c": request.address_state,
                "Duration_vod__c": int(request.post_call_duration),
                "GT_Duration_in_min__c": request.post_call_duration,
                "Zip_vod__c": request.address_zip_code,
                "Address_vod__c": request.hco_address,
                "Salutation_vod__c": "Ms.",
                "Territory_vod__c": request.territory_id or "",
                "Attendees_vod__c": 0,
                "Incurred_Expense_vod__c": False,
                "GT_Reportable_AE__c": _convert_flag_to_crm_value(request.ae_flag),
                "GT_Reportable_PC__c": _convert_flag_to_crm_value(request.pc_flag),
                "Detailed_Products_vod__c": _get_call_detailed_products_display(
                    request
                ),
                "Attendee_Type_vod__c": request.attendee_type,
                "OwnerId": request.tam_so_id,
            }
            _add_persona_call_fields(child_call_body, request)

            # Add record type ID if provided
            if request.call_record_type_id:
                child_call_body["RecordTypeId"] = request.call_record_type_id

            # Add reference numbers if provided
            if request.ae_reference_number:
                child_call_body["GT_AE_Ref__c"] = request.ae_reference_number
            if request.pc_reference_number:
                child_call_body["GT_PC_Ref__c"] = request.pc_reference_number

            # Add external ID if session_id is provided
            if session_id:
                child_call_body["GT_External_ID__c"] = (
                    f"Acme:child_call_{idx}:{session_id}"
                )

            child_call = {
                "method": "POST",
                "url": "/services/data/v52.0/sobjects/Call2_vod__c",
                "referenceId": f"refChildCall{idx}",
                "body": child_call_body,
            }

            # Add child call first
            composite_requests.append(child_call)

            # Create detail and discussion records for each product
            for product_idx, product in enumerate(request.discussed_products, start=1):
                product_id = product.get("product_id")
                parent_product_id = product.get("parent_product_id")

                # Call detail record (product information)
                call_detail_body = {
                    "Call2_vod__c": f"@{{refChildCall{idx}.id}}",
                    "Detail_Group_vod__c": parent_product_id,
                    "Detail_Priority_vod__c": product_idx,
                    "Product_vod__c": product_id,
                    "Type_vod__c": _get_detail_type(request),
                }

                # Add external ID if session_id is provided
                if session_id:
                    call_detail_body["GT_External_ID__c"] = (
                        f"Acme:product_detail_{idx}_product_{product_idx}:{session_id}"
                    )

                call_detail = {
                    "method": "POST",
                    "url": "/services/data/v52.0/sobjects/Call2_Detail_vod__c",
                    "referenceId": f"refDetail{idx}Product{product_idx}",
                    "body": call_detail_body,
                }

                # Discussion records (conversation notes)
                call_discussion_body = {
                    "Call2_vod__c": f"@{{refChildCall{idx}.id}}",
                    "Account_vod__c": hcp_account_id,
                    "Detail_Group_vod__c": parent_product_id,
                    "Product_vod__c": product_id,
                    "Presentation__c": _get_presentation(request, product),
                    "GT_Discussion__c": request.conversation_summary,
                }
                _add_discussion_fields(call_discussion_body, product, request)
                composite_requests.append(call_detail)
                # Add discussion record type ID if provided
                if request.call_discussion_record_type_id:
                    call_discussion_body["RecordTypeId"] = (
                        request.call_discussion_record_type_id
                    )

                # Add external ID if session_id is provided
                if session_id:
                    call_discussion_body["GT_External_ID__c"] = (
                        f"Acme:discussion_{idx}_product_{product_idx}:{session_id}"
                    )

                call_discussion = {
                    "method": "POST",
                    "url": "/services/data/v52.0/sobjects/Call2_Discussion_vod__c",
                    "referenceId": f"refDiscussion{idx}Product{product_idx}",
                    "body": call_discussion_body,
                }
                composite_requests.append(call_discussion)

    else:
        # WITHOUT HCO: Create standalone HCP calls (no parent reference)
        logger.debug(
            "Creating composite request WITHOUT parent HCO call (standalone HCP calls)"
        )

        for idx, hcp in enumerate(request.hcps, start=1):
            hcp_account_id = hcp.get("hcp_account_id")

            # Standalone HCP call record (no Parent_Call_vod__c)
            hcp_call_body = {
                "GT_Created_by_Role__c": _get_created_by_role(request),
                "Account_vod__c": hcp_account_id,
                "Attendee_Type_vod__c": request.attendee_type,
                "Call_Channel_vod__c": request.post_call_log_medium,
                "Call_Type_vod__c": request.call_type,
                "Status_vod__c": request.call_status,
                "OwnerId": request.tam_so_id,
                "Call_Datetime_vod__c": request.post_call_log_datetime,
                "Call_Date_vod__c": request.post_call_log_date,
                "Parent_Address_Id_vod__c": request.hco_address_id,
                "Address_Line_1_vod__c": request.address_line_1,
                "Address_Line_2_vod__c": request.address_line_2,
                "City_vod__c": request.address_city,
                "State_vod__c": request.address_state,
                "Zip_vod__c": request.address_zip_code,
                "Address_vod__c": request.hco_address,
                "Duration_vod__c": int(request.post_call_duration),
                "GT_Duration_in_min__c": request.post_call_duration,
                "Incurred_Expense_vod__c": False,
                "Territory_vod__c": request.territory_id or "",
                "Detailed_Products_vod__c": _get_call_detailed_products_display(
                    request
                ),
                "GT_Reportable_AE__c": _convert_flag_to_crm_value(request.ae_flag),
                "GT_Reportable_PC__c": _convert_flag_to_crm_value(request.pc_flag),
            }
            _add_persona_call_fields(hcp_call_body, request)

            # Add record type ID if provided
            if request.call_record_type_id:
                hcp_call_body["RecordTypeId"] = request.call_record_type_id

            # Add reference numbers if provided
            if request.ae_reference_number:
                hcp_call_body["GT_AE_Ref__c"] = request.ae_reference_number
            if request.pc_reference_number:
                hcp_call_body["GT_PC_Ref__c"] = request.pc_reference_number

            # Add external ID if session_id is provided
            if session_id:
                hcp_call_body["GT_External_ID__c"] = (
                    f"Acme:hcp_call_{idx}:{session_id}"
                )

            hcp_call = {
                "method": "POST",
                "url": "/services/data/v52.0/sobjects/Call2_vod__c",
                "referenceId": f"hcpCall{idx}",
                "body": hcp_call_body,
            }

            # Add HCP call first
            composite_requests.append(hcp_call)

            # Create detail and discussion records for each product
            for product_idx, product in enumerate(request.discussed_products, start=1):
                product_id = product.get("product_id")
                parent_product_id = product.get("parent_product_id")

                # Call detail record (product information)
                call_detail_body = {
                    "Call2_vod__c": f"@{{hcpCall{idx}.id}}",
                    "Detail_Priority_vod__c": product_idx,
                    "Detail_Group_vod__c": parent_product_id,
                    "Product_vod__c": product_id,
                    "Type_vod__c": _get_detail_type(request),
                }

                # Add external ID if session_id is provided
                if session_id:
                    call_detail_body["GT_External_ID__c"] = (
                        f"Acme:hcp_product_detail_{idx}_product_{product_idx}:{session_id}"
                    )

                call_detail = {
                    "method": "POST",
                    "url": "/services/data/v52.0/sobjects/Call2_Detail_vod__c",
                    "referenceId": f"hcpDetail{idx}Product{product_idx}",
                    "body": call_detail_body,
                }

                # Discussion records (conversation notes)
                call_discussion_body = {
                    "Account_vod__c": hcp_account_id,
                    "Call2_vod__c": f"@{{hcpCall{idx}.id}}",
                    "Detail_Group_vod__c": parent_product_id,
                    "Product_vod__c": product_id,
                    "GT_Discussion__c": request.conversation_summary,
                }
                presentation = _get_presentation(request, product)
                if presentation:
                    call_discussion_body["Presentation__c"] = presentation
                _add_discussion_fields(call_discussion_body, product, request)

                composite_requests.append(call_detail)
                # Add discussion record type ID if provided
                if request.call_discussion_record_type_id:
                    call_discussion_body["RecordTypeId"] = (
                        request.call_discussion_record_type_id
                    )

                # Add external ID if session_id is provided
                if session_id:
                    call_discussion_body["GT_External_ID__c"] = (
                        f"Acme:hcp_discussion_{idx}_product_{product_idx}:{session_id}"
                    )

                call_discussion = {
                    "method": "POST",
                    "url": "/services/data/v52.0/sobjects/Call2_Discussion_vod__c",
                    "referenceId": f"hcpDiscussion{idx}Product{product_idx}",
                    "body": call_discussion_body,
                }
                composite_requests.append(call_discussion)

    composite_request = {
        "allOrNone": True,
        "collateSubrequests": True,
        "compositeRequest": composite_requests,
    }

    # Calculate expected record count based on structure
    product_count = len(request.discussed_products)
    parent_product_record_count = (
        product_count * 2
        if request.has_hco and config.include_hco_parent_detail_discussion
        else 0
    )
    expected_count = (
        1
        + len(request.hcps)
        + parent_product_record_count
        + (len(request.hcps) * product_count * 2)
        if request.has_hco
        else len(request.hcps) + (len(request.hcps) * product_count * 2)
    )

    logger.debug(
        "Composite request constructed",
        extra={
            "has_hco": request.has_hco,
            "request_count": len(composite_request["compositeRequest"]),
            "expected_count": expected_count,
            "hco_account_id": request.hco_account_id if request.has_hco else None,
            "hcp_count": len(request.hcps),
        },
    )

    return composite_request


def _validate_request(request: PostCallRequest) -> None:
    """
    Validate post-call request data.

    Args:
        request: Post-call request to validate

    Raises:
        ValueError: If validation fails
    """
    # Base required fields (always needed)
    required_fields = [
        "post_call_log_datetime",
        "post_call_log_date",
        "post_call_log_medium",
        "call_status",
        "call_type",
        "attendee_type",
        "tam_so_id",
        "discussed_products",
        "conversation_summary",
        "address_line_1",
        "address_city",
        "address_state",
        "address_zip_code",
        "hco_address",
    ]

    # HCO-specific required fields (only when has_hco=True)
    if getattr(request, "has_hco", True):
        required_fields.extend(["hco_account_id", "hco_address_id"])

    missing_fields = []
    for field in required_fields:
        if not getattr(request, field, None):
            missing_fields.append(field)

    if missing_fields:
        raise ValueError(f"Missing required fields: {', '.join(missing_fields)}")

    # Validate HCPs list
    if not request.hcps or len(request.hcps) == 0:
        raise ValueError("HCPs list cannot be empty")

    # Validate each HCP has required fields
    for idx, hcp in enumerate(request.hcps):
        if not hcp.get("hcp_account_id"):
            raise ValueError(
                f"HCP at index {idx} missing required field: hcp_account_id"
            )

    # Validate discussed_products array
    if not request.discussed_products or len(request.discussed_products) == 0:
        raise ValueError("discussed_products array cannot be empty")

    # Validate each product has required fields
    required_product_fields = ["product_id", "parent_product_id"]
    config = _get_composite_config(request)
    for idx, product in enumerate(request.discussed_products):
        missing_product_fields = []
        for field in required_product_fields:
            if not product.get(field):
                missing_product_fields.append(field)
        if config.use_medical_discussion_fields and not _get_discussion_activity_value(
            product
        ):
            missing_product_fields.append("activity")
        if missing_product_fields:
            raise ValueError(
                f"Product at index {idx} missing required fields: {', '.join(missing_product_fields)}"
            )

    # Validate enum values
    try:
        CallChannel(request.post_call_log_medium)
    except ValueError:
        raise ValueError(f"Invalid call channel: {request.post_call_log_medium}")

    try:
        CallStatus(request.call_status)
    except ValueError:
        raise ValueError(f"Invalid call status: {request.call_status}")

    try:
        CallType(request.call_type)
    except ValueError:
        raise ValueError(f"Invalid call type: {request.call_type}")

    try:
        AttendeeType(request.attendee_type)
    except ValueError:
        raise ValueError(f"Invalid attendee type: {request.attendee_type}")

    # Validate datetime format
    try:
        datetime.fromisoformat(request.post_call_log_datetime.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"Invalid datetime format: {request.post_call_log_datetime}")

    logger.debug("Post-call request validation passed")


def _validate_submission_result(result) -> bool:
    """
    Validate the submission result from Crm CRM.

    Args:
        result: Response from Crm composite API (can be list or dict)

    Returns:
        True if all submissions were successful, False otherwise
    """
    # Handle response - it might be a list or dict depending on API version
    if isinstance(result, list):
        # If result is directly a list of composite responses
        composite_response = result
    elif isinstance(result, dict):
        # If result is wrapped in a dict with compositeResponse key
        composite_response = result.get("compositeResponse", [])
    else:
        logger.error(f"Unexpected result type: {type(result)}. Result: {result}")
        return False

    if not composite_response:
        logger.error("No composite response received from Crm")
        return False

    success_count = 0
    total_count = len(composite_response)

    for i, response in enumerate(composite_response):
        body = response.get("body", {})
        success = body.get("success", False)
        reference_id = response.get("referenceId", f"request_{i}")

        if success:
            success_count += 1
            record_id = body.get("id")
            logger.debug(
                "Crm submission successful",
                extra={
                    "reference_id": reference_id,
                    "record_id": record_id,
                    "status_code": response.get("httpStatusCode"),
                },
            )
        else:
            errors = body.get("errors", [])
            logger.error(
                "Crm submission failed",
                extra={
                    "reference_id": reference_id,
                    "errors": errors,
                    "status_code": response.get("httpStatusCode"),
                },
            )

    success_rate = success_count / total_count if total_count > 0 else 0

    logger.debug(
        f"Crm submission completed: {success_count}/{total_count} successful",
        extra={
            "success_count": success_count,
            "total_count": total_count,
            "success_rate": success_rate,
        },
    )

    # Consider successful if all submissions succeeded
    return success_count == total_count


def create_post_call_request_from_dict(data: Dict[str, Any]) -> PostCallRequest:
    """
    Create PostCallRequest from dictionary data.

    Args:
        data: Dictionary containing post-call data. The 'hcps' field should be a list
              of dictionaries, each containing at least 'hcp_account_id'.

    Returns:
        PostCallRequest instance

    Raises:
        KeyError: If required fields are missing
    """
    logger.debug(
        f"DEBUG create_post_call_request_from_dict: product_id={data.get('product_id')}"
    )
    logger.debug(
        f"DEBUG create_post_call_request_from_dict: hco_address_id={data.get('hco_address_id')}"
    )

    # Handle both old format (single hcp_account_id) and new format (hcps list)
    hcps = data.get("hcps")
    if not hcps and data.get("hcp_account_id"):
        # Backward compatibility: convert single hcp_account_id to list format
        hcps = [{"hcp_account_id": data["hcp_account_id"]}]

    return PostCallRequest(
        hco_account_id=data["hco_account_id"],
        hcps=hcps,
        post_call_log_datetime=data["post_call_log_datetime"],
        post_call_log_date=data["post_call_log_date"],
        post_call_log_medium=data["post_call_log_medium"],
        call_status=data["call_status"],
        call_type=data["call_type"],
        attendee_type=data["attendee_type"],
        hco_address_id=data["hco_address_id"],
        tam_so_id=data["tam_so_id"],
        product_id=data["product_id"],
        discussion_topics=data.get("discussion_topics", ""),
        presentation=data.get("presentation", ""),
        conversation_summary=data["conversation_summary"],
        parent_product_id=data["parent_product_id"],
        address_line_1=data["address_line_1"],
        address_line_2=data["address_line_2"],
        address_city=data["address_city"],
        address_state=data["address_state"],
        address_zip_code=data["address_zip_code"],
        hco_address=data["hco_address"],
        post_call_duration=data["post_call_duration"],
        call_record_type_id=data.get("call_record_type_id"),
        call_discussion_record_type_id=data.get("call_discussion_record_type_id"),
        territory_id=data.get("territory_id"),
    )
