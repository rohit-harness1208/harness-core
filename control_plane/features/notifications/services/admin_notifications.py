"""
Admin Notification Service

Handles business logic for admin notification operations including user management and bulk notifications.

Copied from ``admin/services/notification_service.py``. Changes: tenant,
Cognito user pool and region come from Settings.
"""

import json
from datetime import datetime
from typing import Dict, List, Tuple

import boto3
from libs.data_models.notification.notification_models import (
    AdminNotificationHistoryItem,
    AdminNotificationHistoryRequest,
    AdminNotificationHistoryResponse,
    AdminUserResponse,
    AdminUsersListResponse,
)
from libs.data_models.notification.notification_table_models import NotificationStatus
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.features.notifications.services.table import NotificationTableService
from control_plane.tenancy import client_user_directory

logger = get_logger(__name__)


class NotificationService:
    """Service for managing notification operations in admin panel."""

    def get_available_users(self) -> AdminUsersListResponse:
        """
        Get list of users available for bulk notifications.

        Starts with all Cognito users and enriches with TAM data when available.
        Returns all Cognito users, with TAM data fields populated when data exists.

        Returns:
            AdminUsersListResponse with list of users and statistics
        """
        try:
            # Get Cognito users first
            cognito_users = self._get_all_cognito_users()

            # Get user seeder data
            tenant_id = get_settings().deployment.tenant_name
            all_tam_data = (
                client_user_directory(tenant_id).get_all_user_data()
                if tenant_id
                else {}
            )

            # Create lookup map: provider_user_id -> tam_data
            tam_lookup = {}
            for key, tam_data in all_tam_data.items():
                unix_id = tam_data.get("unix_id")
                if unix_id:
                    tam_lookup[unix_id.strip().lower()] = tam_data

            users = []
            users_with_tam_data = 0

            for cognito_user in cognito_users:
                user_id = cognito_user.get("user_id")  # Cognito sub
                email = cognito_user.get("email", "")
                email_verified = cognito_user.get("email_verified", "false")
                provider_user_id = cognito_user.get("provider_user_id")  # unix_id

                # Try to get TAM data for this user
                tam_data = (
                    tam_lookup.get(provider_user_id) if provider_user_id else None
                )

                if tam_data:
                    users_with_tam_data += 1
                    # User has TAM data - use TAM info
                    first_name = tam_data.get("first_name", "")
                    last_name = tam_data.get("last_name", "")
                    unix_id = tam_data.get("unix_id", "")
                    team_code = tam_data.get("team_code", "")
                    tenant = tam_data.get("tenant", "")
                else:
                    # User doesn't have TAM data - use empty values
                    first_name = ""
                    last_name = ""
                    unix_id = provider_user_id or ""
                    team_code = ""
                    tenant = ""

                users.append(
                    AdminUserResponse(
                        user_id=user_id,
                        email=email,
                        first_name=first_name,
                        last_name=last_name,
                        unix_id=unix_id,
                        team_code=team_code,
                        tenant=tenant,
                        email_verified=email_verified,
                    )
                )

            logger.debug(
                f"Retrieved {len(users)} Cognito users, {users_with_tam_data} have TAM data, {len(all_tam_data)} total TAM records"
            )

            return AdminUsersListResponse(
                users=users,
                total_count=len(users),
                tam_count=len(all_tam_data),
                cognito_count=len(users),
            )

        except Exception as e:
            logger.error(f"Error getting available users: {e}")
            raise

    def _get_all_cognito_users(self) -> List[Dict]:
        """
        Get all users from Cognito User Pool.

        Returns:
            List of user dictionaries with user_id, email, email_verified, provider_user_id
        """

        user_pool_id = get_settings().auth.cognito.user_pool_id
        if not user_pool_id:
            logger.warning("COGNITO_USER_POOL_ID not set, returning empty user list")
            return []

        try:
            cognito_client = boto3.client(
                "cognito-idp", region_name=get_settings().aws.region
            )

            users = []
            pagination_token = None

            while True:
                # List users with pagination
                list_params = {
                    "UserPoolId": user_pool_id,
                    "Limit": 60,  # Max allowed by Cognito
                }

                if pagination_token:
                    list_params["PaginationToken"] = pagination_token

                response = cognito_client.list_users(**list_params)
                cognito_users = response.get("Users", [])

                for user in cognito_users:
                    # Extract user attributes
                    attributes = {}
                    for attr in user.get("Attributes", []):
                        attributes[attr["Name"]] = attr["Value"]

                    # Extract provider_user_id from identities
                    provider_user_id = None
                    identities_str = attributes.get("identities")

                    if identities_str:
                        try:
                            identities = json.loads(identities_str)
                            if identities and len(identities) > 0:
                                provider_user_id = identities[0].get("userId")
                        except (json.JSONDecodeError, KeyError, IndexError):
                            pass

                    # Also check custom attribute as fallback
                    if not provider_user_id:
                        provider_user_id = attributes.get("custom:provider_user_id")

                    if provider_user_id:
                        provider_user_id = provider_user_id.strip().lower()

                    users.append(
                        {
                            "user_id": attributes.get("sub", ""),
                            "email": attributes.get("email", ""),
                            "email_verified": attributes.get("email_verified", "false"),
                            "provider_user_id": provider_user_id,
                        }
                    )

                # Check if there are more pages
                pagination_token = response.get("PaginationToken")
                if not pagination_token:
                    break

            logger.debug(f"Retrieved {len(users)} users from Cognito")
            return users

        except Exception as e:
            logger.error(f"Error fetching users from Cognito: {e}")
            raise

    def validate_user_ids(self, user_ids: List[str]) -> Tuple[List[str], List[str]]:
        """
        Validate that user IDs exist in the system.

        Args:
            user_ids: List of user IDs to validate

        Returns:
            Tuple of (valid_user_ids, invalid_user_ids)
        """
        try:
            available_users = self.get_available_users()
            available_user_ids = {user.user_id for user in available_users.users}

            valid_user_ids = [uid for uid in user_ids if uid in available_user_ids]
            invalid_user_ids = [
                uid for uid in user_ids if uid not in available_user_ids
            ]

            if invalid_user_ids:
                logger.warning(
                    f"Found {len(invalid_user_ids)} invalid user IDs: {invalid_user_ids}"
                )

            return valid_user_ids, invalid_user_ids

        except Exception as e:
            logger.error(f"Error validating user IDs: {e}")
            raise

    def get_notification_history(
        self, request: AdminNotificationHistoryRequest
    ) -> AdminNotificationHistoryResponse:
        """
        Get paginated notification history with filtering capabilities.

        Args:
            request: AdminNotificationHistoryRequest with pagination and filter parameters

        Returns:
            AdminNotificationHistoryResponse with notifications and pagination info
        """
        try:
            notification_table_service = NotificationTableService()

            # Parse date filters
            start_date_parsed = None
            end_date_parsed = None

            if request.date_from:
                try:
                    start_date_parsed = int(
                        datetime.fromisoformat(
                            request.date_from.replace("Z", "+00:00")
                        ).timestamp()
                    )
                except ValueError:
                    logger.warning(f"Invalid date_from format: {request.date_from}")

            if request.date_to:
                try:
                    end_date_parsed = int(
                        datetime.fromisoformat(
                            request.date_to.replace("Z", "+00:00")
                        ).timestamp()
                    )
                except ValueError:
                    logger.warning(f"Invalid date_to format: {request.date_to}")

            # Parse status filter
            status_filter = None
            if request.status:
                try:
                    status_filter = NotificationStatus(request.status.lower())
                except ValueError:
                    logger.warning(f"Invalid status filter: {request.status}")

            # Get notifications using the table service admin method
            result = notification_table_service.get_admin_notifications_paginated(
                page=request.page,
                page_size=request.page_size,
                user_id=request.user_id,  # Optional - if None, gets all users
                status=status_filter,
                start_date=start_date_parsed,
                end_date=end_date_parsed,
            )

            # Transform notifications to match the required format
            notifications_data = []
            for notification in result.get("notifications", []):
                # Handle status - could be string or enum
                status_value = notification.status
                if hasattr(status_value, "value"):
                    status_value = status_value.value

                # Handle channels - could be strings or enums
                channels_values = []
                for channel in notification.channels:
                    if hasattr(channel, "value"):
                        channels_values.append(channel.value)
                    else:
                        channels_values.append(str(channel))

                # Extract title and message from content
                content = notification.content or {}
                title = content.get("title", "")
                message = content.get("message", "")

                # Use created_at as queued_at (when the notification was first created/queued)
                queued_at = notification.created_at

                notification_item = AdminNotificationHistoryItem(
                    notification_id=notification.notification_id,
                    user_id=notification.user_id,
                    is_read=notification.is_read,
                    queued_at=queued_at,
                    created_at=notification.created_at,
                    updated_at=notification.updated_at,
                    status=status_value,
                    sent_by=notification.sent_by,
                    title=title,
                    message=message,
                    event_id=notification.event_id,
                    channels=channels_values,
                )
                notifications_data.append(notification_item)

            # Build pagination info following the response transformer pattern
            total_results = result.get("total_count", 0)
            total_pages = result.get("total_pages", 1)
            has_next = result.get("has_next", False)
            has_prev = result.get("has_prev", False)

            # Follow the response transformer pagination structure
            pagination_info = {
                "total": total_results,
                "page": request.page,
                "limit": request.page_size,
                "pages": total_pages,
                # Additional fields for compatibility
                "current_page": request.page,
                "page_size": request.page_size,
                "total_results": total_results,
                "total_pages": total_pages,
                "has_next_page": has_next,
                "has_previous_page": has_prev,
                "next_page": request.page + 1 if has_next else None,
                "previous_page": request.page - 1 if has_prev else None,
            }

            # Build filters applied info
            filters_applied = {
                "has_user_filter": bool(request.user_id),
                "has_status_filter": bool(request.status),
                "has_date_filter": bool(request.date_from or request.date_to),
            }

            logger.debug(
                f"Retrieved {len(notifications_data)} notifications (page {request.page}, total {total_results})"
            )

            return AdminNotificationHistoryResponse(
                notifications=notifications_data,
                pagination=pagination_info,
                filters_applied=filters_applied,
            )

        except Exception as e:
            logger.error(f"Error getting notification history: {e}")
            raise
