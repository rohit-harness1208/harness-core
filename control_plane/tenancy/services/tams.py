"""The client's user directory as the admin TAM list (``GET /tenant/tams``).

Copied from ``tenant/services/tenant_service.py`` (``TenantService
.get_list_of_tams`` and its search helpers). Changes: the admin-role check
(403) is the route's, run before this as the old service ran it first
(tenancy holds no role names). The directory is still the old per-tenant user
seeder registry (phase 10), looked up for the tenant the caller names, as
before.
"""

import re
from typing import Any, Dict, Optional

from control_plane.tenancy.services.extensions import client_user_directory


class TamDirectory:
    @staticmethod
    def _normalize_search_text(text: str) -> str:
        """Ignore case, repeated whitespace, and spacing around dash separators."""
        return " ".join(re.sub(r"[-‐‑‒–—―]", " ", text.casefold()).split())

    @classmethod
    def _matches_search(
        cls, tam_record: Dict[str, Any], search_term: Optional[str]
    ) -> bool:
        """Match the complete normalized search phrase within a TAM field.

        Similarity scores are unsuitable for filtering short role/area labels:
        for example, ABS - Heme must not match ABS - Oncology or TAM - Heme.
        """
        if search_term is None or not search_term.strip():
            return True

        search_text = cls._normalize_search_text(search_term)
        if not search_text:
            return False

        searchable_fields = (
            "tam_user_id",
            "email",
            "first_name",
            "last_name",
            "full_name",
            "workday_id",
            "field_title_description",
            "position_name",
            "persona",
            "team_code",
            "product_brand_name",
            "therapeutic_area_description",
        )
        return any(
            search_text in cls._normalize_search_text(str(field_value))
            for field in searchable_fields
            if (field_value := tam_record.get(field))
        )

    @classmethod
    def get_list_of_tams(
        cls,
        user: Any,
        tenant: str,
        page: int = 1,
        limit: int = 10,
        search: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get paginated list of TAMs with role-based access control and optional search.

        Args:
            user: Authenticated user
            tenant: Tenant identifier
            page: Page number (1-based, default: 1)
            limit: Number of records per page (default: 10)
            search: Case-insensitive search phrase across TAM fields (optional)

        Returns:
            Dictionary containing paginated TAM data and metadata

        The admin-role check (403) runs first in the route, as the old
        service ran it first; ``user`` is unused here.
        """
        # Get TAM data from seeder (persona label already built by the seeder)
        all_tam_data = client_user_directory(tenant).get_all_user_data()

        # Filter TAMs for the specified tenant and apply search
        tenant_tams = []
        filtered_count = 0
        search_matches = 0

        for key, tam_data in all_tam_data.items():
            if key.startswith(f"{tenant}:"):
                filtered_count += 1

                tam_record = {
                    "tam_user_id": tam_data.get("unix_id")
                    or tam_data.get("email")
                    or "",
                    "email": tam_data.get("email"),
                    "workday_id": tam_data.get("workday_id"),
                    "first_name": tam_data.get("first_name"),
                    "last_name": tam_data.get("last_name"),
                    "full_name": f"{tam_data.get('first_name', '')} {tam_data.get('last_name', '')}".strip(),
                    "field_title_code": tam_data.get("field_title_code"),
                    "field_title_description": tam_data.get("field_title_description"),
                    "assignment_start_date": tam_data.get("assignment_start_date"),
                    "assignment_end_date": tam_data.get("assignment_end_date"),
                    "position_number": tam_data.get("position_number"),
                    "position_name": tam_data.get("position_name"),
                    "team_code": tam_data.get("team_code"),
                    "product_brand_name": tam_data.get("product_brand_name"),
                    "therapeutic_area_description": tam_data.get(
                        "therapeutic_area_description"
                    ),
                    "therapeutic_area_code": tam_data.get("therapeutic_area_code"),
                    "tenant": tam_data.get("tenant"),
                    "persona": tam_data.get("persona"),
                    "sub_tas": tam_data.get("sub_tas") or [],
                }

                # Apply search filter if search term is provided
                if cls._matches_search(tam_record, search):
                    search_matches += 1
                    tenant_tams.append(tam_record)

        # Sort by last name, then first name (None-safe)
        tenant_tams.sort(
            key=lambda x: (x.get("last_name") or "", x.get("first_name") or "")
        )

        # Calculate pagination
        total_records = len(tenant_tams)

        # Validate pagination parameters
        if page < 1:
            page = 1
        if limit < 1:
            limit = 10
        if limit > 100:  # Cap maximum limit
            limit = 100

        # Calculate offset and slice data
        offset = (page - 1) * limit
        paginated_tams = tenant_tams[offset : offset + limit]

        # Return paginated result with metadata
        return {
            "data": paginated_tams,
            "total": total_records,
            "page": page,
            "limit": limit,
            "pages": (total_records + limit - 1) // limit if total_records > 0 else 1,
        }
