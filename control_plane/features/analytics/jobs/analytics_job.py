#!/usr/bin/env python3
"""
Analytics Job Processor v2

Modern, modular analytics processor that uses efficient GSI queries and
separate extractors for each data type.

Copied from ``processors/analytics_processors/analytics_job_processor_v2.py``.
Changes: ``AnalyticsJob`` is the queue's handler (the worker's reader polls
and deletes, keeping a failed message for retry, as ``BaseAsyncProcessor``
did; the job is registered ``raw`` so the body reaches it unread and a bad
body fails here, as before). The old processor ran on its own thread; the work
runs in a worker thread (``asyncio.to_thread``) so the shared event loop keeps
serving the other queues. Messages are the raw SQS dicts (``Body``,
``MessageId``). The bucket is Settings ``analytics.s3_bucket`` (raw), the
region ``aws.region``; S3 calls go through ``S3Storage``'s boto3
pass-throughs (same calls, same errors); the extractors are this feature's
copies.
"""

import asyncio
import csv
import io
import json
from datetime import datetime
from typing import Any, Dict, List

from botocore.exceptions import ClientError
from libs.logging.logging import get_logger
from libs.sentry import add_breadcrumb, capture_exception
from libs.sentry.crons import cron_monitor

from control_plane.config import get_settings
from control_plane.connectors.storage import S3Storage
from control_plane.features.analytics.services.extractors.feedback import (
    FeedbackAnalyticsExtractor,
)
from control_plane.features.analytics.services.extractors.notifications import (
    NotificationsAnalyticsExtractor,
)
from control_plane.features.analytics.services.extractors.runs import (
    RunsAnalyticsExtractor,
)
from control_plane.features.analytics.services.extractors.sessions import (
    SessionsAnalyticsExtractor,
)
from control_plane.features.analytics.services.extractors.users import (
    UsersAnalyticsExtractor,
)

logger = get_logger(__name__)


class AnalyticsJob:
    """
    Modern analytics processor using modular extractors and efficient GSI queries.

    Expected message format:
    {
        "job_type": "hourly_extraction",
        "timestamp": "2025-11-12T18:00:00Z",
        "last_hours": 1
    }
    """

    def __init__(self, region: str | None = None):
        settings = get_settings()
        self.region = region or settings.aws.region

        # Environment variables
        self.s3_analytics_bucket = settings.analytics.s3_bucket

        # Initialize S3 client
        self.s3_client = S3Storage(region=self.region)

        # Initialize extractors
        self.sessions_extractor = SessionsAnalyticsExtractor()
        self.runs_extractor = RunsAnalyticsExtractor()
        self.feedback_extractor = FeedbackAnalyticsExtractor()
        self.users_extractor = UsersAnalyticsExtractor(region=self.region)
        self.notifications_extractor = NotificationsAnalyticsExtractor()

        logger.info("Initialized Analytics Job Processor v2 with GSI support")

    async def __call__(self, message: dict) -> None:
        await asyncio.to_thread(self.handle_message, message)

    def handle_message(self, message: dict):
        """Process an analytics job message under a Sentry cron monitor."""
        with cron_monitor("analytics-hourly-extraction"):
            self._handle_message(message)

    def _handle_message(self, message: dict):
        """Process an analytics job message."""
        try:
            # Parse the message
            message_data = json.loads(message.get("Body", ""))
            job_type = message_data.get("job_type", "hourly_extraction")
            timestamp = message_data.get("timestamp", datetime.now().isoformat())

            add_breadcrumb(
                message=f"Processing analytics job: {job_type}",
                category="analytics_job_v2",
                level="info",
                data={"timestamp": timestamp, "message_id": message.get("MessageId")},
            )

            logger.info(f"Processing analytics job v2: {job_type} at {timestamp}")

            if job_type == "hourly_extraction":
                success = self._run_hourly_extraction(message_data)
            else:
                logger.warning(f"Unknown job type: {job_type}")
                return

            if success:
                logger.info(f"Analytics job {job_type} completed successfully")
            else:
                logger.error(f"Analytics job {job_type} failed")
                raise Exception(f"Analytics job {job_type} failed")

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse analytics job message: {e}")
            capture_exception(
                e,
                tags={
                    "component": "analytics_job_processor_v2",
                    "error_type": "json_decode_error",
                },
                extra={"message_body": message.get("Body", "")},
            )
            raise

        except Exception as e:
            logger.error(f"Error processing analytics job message: {e}")
            capture_exception(
                e,
                tags={
                    "component": "analytics_job_processor_v2",
                    "error_type": "processing_error",
                },
                extra={"message_body": message.get("Body", "")},
            )
            raise

    def _run_hourly_extraction(self, message_data: Dict[str, Any]) -> bool:
        """Run the hourly data extraction using modular extractors."""
        try:
            # Extract parameters from message
            last_hours = message_data.get("last_hours", 1)

            logger.info(
                f"Starting GSI-optimized data extraction: last_hours={last_hours}"
            )

            # Run data extraction using modular extractors
            self._extract_all_data_v2(last_hours=last_hours)

            logger.info("GSI-optimized data extraction completed successfully")
            add_breadcrumb(
                message="GSI-optimized data extraction completed successfully",
                category="analytics_job_v2",
                level="info",
                data={"last_hours": last_hours},
            )
            return True

        except Exception as e:
            logger.error(f"Error running hourly extraction: {e}")
            capture_exception(
                e,
                tags={
                    "component": "analytics_job_processor_v2",
                    "error_type": "execution_error",
                },
                extra={"message_data": message_data, "error": str(e)},
            )
            return False

    def _extract_all_data_v2(self, last_hours=None):
        """Extract all data using modular extractors with GSI optimization."""
        logger.info("Starting GSI-optimized data extraction process...")
        if last_hours:
            logger.info(f"Time filter: Last {last_hours} hours")

        # Extract and save user data
        logger.info("Extracting users data...")
        users_data = self.users_extractor.extract_data(last_hours=last_hours)
        self._write_csv_and_upload(
            "user_data.csv", users_data, self.users_extractor.get_fieldnames()
        )

        # Extract and save session data using GSI
        logger.info("Extracting sessions data using GSI...")
        sessions_data = self.sessions_extractor.extract_data(last_hours=last_hours)
        self._write_csv_and_upload(
            "sessions_data.csv", sessions_data, self.sessions_extractor.get_fieldnames()
        )

        # Extract and save run messages data using GSI
        logger.info("Extracting runs data using GSI...")
        run_messages_data = self.runs_extractor.extract_data(last_hours=last_hours)
        self._write_csv_and_upload(
            "run_messages.csv", run_messages_data, self.runs_extractor.get_fieldnames()
        )

        # Extract and save feedback data using GSI
        logger.info("Extracting feedback data using GSI...")
        feedback_data = self.feedback_extractor.extract_data(last_hours=last_hours)
        self._write_csv_and_upload(
            "feedback_data.csv", feedback_data, self.feedback_extractor.get_fieldnames()
        )

        # Extract and save notification data using GSI (with read/unread separation)
        logger.info("Extracting notification data using GSI...")
        notification_data = self.notifications_extractor.extract_data(
            last_hours=last_hours
        )
        self._process_notification_data(
            notification_data, self.notifications_extractor.get_fieldnames()
        )

        logger.info("GSI-optimized data extraction completed successfully!")
        logger.info("All files created and uploaded to S3")

    def _write_csv_and_upload(
        self, base_filename: str, data: List[Dict[str, Any]], fieldnames: List[str]
    ):
        """Write data directly to S3 with timestamp."""
        if not data:
            logger.warning(f"No data to write for {base_filename}")
            return

        # Generate timestamped filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name_without_ext = base_filename.replace(".csv", "")
        filename = f"{name_without_ext}_{timestamp}.csv"

        # S3 key based on data type
        data_type = name_without_ext  # e.g., 'feedback_data'
        s3_key = f"data/{data_type}/{filename}"

        try:
            # Clean all string values and convert timestamps using base extractor utilities
            cleaned_data = []
            for row in data:
                cleaned_row = {}
                for key, value in row.items():
                    # Convert timestamp fields to human-readable format
                    if key in [
                        "created_at",
                        "updated_at",
                        "run_created_at",
                        "run_updated_at",
                        "message_created_at",
                        "message_updated_at",
                    ]:
                        # Use the conversion method from base extractor
                        if hasattr(self.sessions_extractor, "convert_unix_timestamp"):
                            cleaned_row[key] = (
                                self.sessions_extractor.convert_unix_timestamp(value)
                            )
                        else:
                            cleaned_row[key] = str(value) if value else ""
                    else:
                        # Use the cleaning method from base extractor
                        if hasattr(self.sessions_extractor, "clean_string"):
                            cleaned_row[key] = self.sessions_extractor.clean_string(
                                value
                            )
                        else:
                            cleaned_row[key] = str(value) if value else ""
                cleaned_data.append(cleaned_row)

            # Create CSV content in memory
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(cleaned_data)
            csv_content = output.getvalue()
            output.close()

            # Upload directly to S3
            self.s3_client.put_object(
                Bucket=self.s3_analytics_bucket,
                Key=s3_key,
                Body=csv_content,
                ContentType="text/csv",
            )

            logger.info(
                f"Uploaded {filename} with {len(data)} records to s3://{self.s3_analytics_bucket}/{s3_key}"
            )

        except Exception as e:
            logger.error(f"Error processing {filename}: {e}")
            raise

    def _process_notification_data(
        self, data: List[Dict[str, Any]], fieldnames: List[str]
    ):
        """
        Process notification data with read/unread separation.

        - Read notifications:
          - Written to timestamped file: data/notification_data/read/notification_data_read_<timestamp>.csv
          - Corresponding unread files are deleted from unread/ folder
        - Unread notifications:
          - Written to individual files: data/notification_data/unread/notification_data_unread_<notification_id>.csv
          - One CSV per notification for easy deletion when marked as read

        Args:
            data: List of notification records
            fieldnames: CSV column names
        """
        if not data:
            logger.warning("No notification data to process")
            return

        # Separate read and unread notifications
        read_notifications = [row for row in data if row.get("is_read") is True]
        unread_notifications = [row for row in data if row.get("is_read") is not True]

        logger.info(
            f"Notification split: {len(read_notifications)} read, {len(unread_notifications)} unread"
        )

        # Process read notifications (create timestamped file + delete unread files)
        if read_notifications:
            self._process_read_notifications(read_notifications, fieldnames)

        # Process unread notifications (create individual files per notification_id)
        if unread_notifications:
            self._process_unread_notifications(unread_notifications, fieldnames)

    def _process_read_notifications(
        self, data: List[Dict[str, Any]], fieldnames: List[str]
    ):
        """
        Process read notifications:
        1. Create a timestamped CSV file with all read notifications from this job run
        2. Delete corresponding individual unread files from unread/ folder

        Args:
            data: List of read notification records
            fieldnames: CSV column names
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"notification_data_read_{timestamp}.csv"
        s3_key = f"data/notification_data/read/{filename}"

        try:
            # Clean data first
            cleaned_data = self._clean_notification_data(data, fieldnames)

            # Create CSV content
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(cleaned_data)
            csv_content = output.getvalue()
            output.close()

            # Upload to S3
            self.s3_client.put_object(
                Bucket=self.s3_analytics_bucket,
                Key=s3_key,
                Body=csv_content,
                ContentType="text/csv",
            )

            logger.info(
                f"Created read notifications file with {len(data)} records "
                f"to s3://{self.s3_analytics_bucket}/{s3_key}"
            )

            # Delete corresponding unread files for these notifications
            self._delete_unread_notification_files(data)

        except Exception as e:
            logger.error(f"Error processing read notifications: {e}")
            raise

    def _delete_unread_notification_files(
        self, read_notifications: List[Dict[str, Any]]
    ):
        """
        Delete individual unread notification files for notifications that are now read.

        Args:
            read_notifications: List of notification records that have been marked as read
        """
        deleted_count = 0
        errors = []

        for notification in read_notifications:
            notification_id = notification.get("notification_id", "")
            if hasattr(self.notifications_extractor, "clean_string"):
                notification_id = self.notifications_extractor.clean_string(
                    notification_id
                )

            if not notification_id:
                continue

            unread_s3_key = f"data/notification_data/unread/notification_data_unread_{notification_id}.csv"

            try:
                self.s3_client.delete_object(
                    Bucket=self.s3_analytics_bucket,
                    Key=unread_s3_key,
                )
                deleted_count += 1
            except ClientError as e:
                # NoSuchKey is fine - file might not exist (notification was never synced as unread)
                if e.response["Error"]["Code"] != "NoSuchKey":
                    errors.append(f"{notification_id}: {str(e)}")

        if deleted_count > 0:
            logger.info(f"Deleted {deleted_count} unread notification files from S3")

        if errors:
            logger.warning(f"Errors deleting some unread files: {errors}")

    def _process_unread_notifications(
        self, data: List[Dict[str, Any]], fieldnames: List[str]
    ):
        """
        Process unread notifications by creating individual CSV files per notification.
        Each file is named: notification_data_unread_<notification_id>.csv

        This allows easy deletion when a notification is marked as read.
        If the notification was already synced before, the file is overwritten with latest data.

        Args:
            data: List of unread notification records
            fieldnames: CSV column names
        """
        # Clean all data first
        cleaned_data = self._clean_notification_data(data, fieldnames)

        created_count = 0
        errors = []

        for cleaned_row in cleaned_data:
            notification_id = cleaned_row.get("notification_id", "")
            if not notification_id:
                continue

            filename = f"notification_data_unread_{notification_id}.csv"
            s3_key = f"data/notification_data/unread/{filename}"

            try:
                # Create CSV content for single notification
                output = io.StringIO()
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(cleaned_row)
                csv_content = output.getvalue()
                output.close()

                # Upload to S3 (overwrites if exists - keeps data fresh)
                self.s3_client.put_object(
                    Bucket=self.s3_analytics_bucket,
                    Key=s3_key,
                    Body=csv_content,
                    ContentType="text/csv",
                )
                created_count += 1

            except Exception as e:
                errors.append(f"{notification_id}: {str(e)}")

        logger.info(
            f"Created/updated {created_count} individual unread notification files in S3"
        )

        if errors:
            logger.error(f"Errors creating some unread files: {errors}")
            raise Exception(f"Failed to create {len(errors)} unread notification files")

    def _clean_notification_data(
        self, data: List[Dict[str, Any]], fieldnames: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Clean notification data for CSV export.

        Args:
            data: Raw notification data
            fieldnames: Expected field names

        Returns:
            Cleaned data ready for CSV export
        """
        cleaned_data = []
        timestamp_fields = ["created_at", "updated_at", "queued_at"]

        for row in data:
            cleaned_row = {}
            for key in fieldnames:
                value = row.get(key, "")
                if key in timestamp_fields:
                    # Convert timestamp to human-readable format
                    if hasattr(self.notifications_extractor, "convert_unix_timestamp"):
                        cleaned_row[key] = (
                            self.notifications_extractor.convert_unix_timestamp(value)
                        )
                    else:
                        cleaned_row[key] = str(value) if value else ""
                else:
                    # Clean string values
                    if hasattr(self.notifications_extractor, "clean_string"):
                        cleaned_row[key] = self.notifications_extractor.clean_string(
                            value
                        )
                    else:
                        cleaned_row[key] = str(value) if value else ""
            cleaned_data.append(cleaned_row)

        return cleaned_data
