#!/usr/bin/env python3
"""
Daily Run Categorizer - Simplified version
Gets daily categorized runs data and uploads CSV to S3
Runs at 11:59 PM with 15-minute buffer for current day data

Copied from ``processors/analytics_processors/daily_run_categorizer.py``.
Changes:

- the model call goes through the LLM gateway (``run_categorizer`` use case,
  the same request; see ``_llm``), with the prompts from the client's prompt
  provider (``get_run_category_prompt``: each pack's copy, byte-for-byte the
  old ones; a client without one gets the default category);
- the env values (``RUNS_TABLE_NAME``, ``SESSION_TABLE_NAME``,
  ``AWS_S3_ANALYTICS_BUCKET``) are Settings ``analytics.*`` read raw when the
  categorizer is built (were read at import); the region is ``aws.region``;
- S3 writes use ``S3Storage.put_object`` (boto3's call as it is);
- session and run reads go through ``Conversations`` and the run-category
  upsert through this feature's ``upsert_run_category_rows``.
"""

import csv
import io
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from libs.commons.utils.convert_floats_to_decimal import convert_decimals_to_float
from libs.database.author_persona_repository import (
    FIELD_REP_ROLE,
    get_author_role_persona_map,
)
from libs.logging.logging import get_logger
from libs.sentry import add_breadcrumb, capture_exception
from pydantic import BaseModel

from control_plane.config import get_settings
from control_plane.connectors.llm.gateway import LlmGateway
from control_plane.connectors.storage import S3Storage
from control_plane.features.analytics.domain.run_categories import (
    MSL_CATEGORIES,
    MSL_CATEGORY_DESCRIPTIONS,
    POSTCALL_CATEGORIES,
    POSTCALL_CATEGORY_DESCRIPTIONS,
    REGULAR_CATEGORIES,
    REGULAR_CATEGORY_DESCRIPTIONS,
    TLL_CATEGORIES,
    TLL_CATEGORY_DESCRIPTIONS,
)
from control_plane.features.conversations import Conversations
from control_plane.prompts.base import RenderedPrompt
from control_plane.prompts.provider import BasePromptProvider
from control_plane.tenancy import get_extensions, get_tenant_context

# Default persona when a run's author is a real field rep (role='user') but has
# no persona mapping — falls back to the TAM taxonomy (see ENG-646).
DEFAULT_PERSONA = "tam"

# Persona → (categories, descriptions, prompt kind) for the text/voice path; the
# prompt's wording is the client's (its prompt provider's
# ``get_run_category_prompt``). post_call is intentionally NOT persona-branched
# (keeps the POSTCALL taxonomy).
_PERSONA_TAXONOMY = {
    "tam": (REGULAR_CATEGORIES, REGULAR_CATEGORY_DESCRIPTIONS, "text_and_voice"),
    "msl": (MSL_CATEGORIES, MSL_CATEGORY_DESCRIPTIONS, "msl"),
    "tll": (TLL_CATEGORIES, TLL_CATEGORY_DESCRIPTIONS, "tll"),
}


def category_prompt(kind: str, categories_with_desc: str, content: str) -> str:
    """The client's run category prompt (its pack's prompt provider)."""
    provider = get_extensions().get(BasePromptProvider)
    return provider.get_run_category_prompt(kind, categories_with_desc, content)


# Fallback category used when the LLM call errors, per persona (text/voice).
# TAM keeps its original catch-all so TAM behavior is unchanged.
_PERSONA_DEFAULT_CATEGORY = {
    "tam": "System Help, Feedback & Conversational Meta-requests",
    "msl": "Medical Response / Scientific Q&A Support",
    "tll": "Pocket and profiling questions",
}

logger = get_logger(__name__)

# The prompt variant name the gateway requires.
PROMPT_VARIANT = "run_categorizer"


class RunCategorization(BaseModel):
    """Structured output for single run categorization"""

    run_id: str
    categories: List[str]
    confidence: float
    primary_category: str
    reasoning: str


class DailyRunCategorizer:
    def __init__(self, api_key: str = None, region: str = None):
        """Initialize the categorizer with its LLM gateway and AWS resources"""
        settings = get_settings()
        analytics = settings.analytics
        # The old client took ``api_key or OPENAI_API_KEY``; the gateway's
        # public OpenAI plug reads the same key (an explicit key is unused).
        self._llm = LlmGateway.for_client(get_tenant_context().config, settings)

        if not analytics.runs_table_name:
            raise Exception("RUNS_TABLE_NAME environment variable not set")
        if not analytics.session_table_name:
            raise Exception("SESSION_TABLE_NAME environment variable not set")
        if not analytics.s3_bucket:
            raise Exception("AWS_S3_ANALYTICS_BUCKET environment variable not set")

        self.s3_client = S3Storage(region=region or settings.aws.region)
        self.s3_bucket = analytics.s3_bucket

    def get_daily_boundaries(self) -> tuple:
        """Get start and end timestamps for current day with 15-minute buffer"""
        now = datetime.now(timezone.utc)

        # Start of current day with 15-minute buffer backwards to catch late-arriving data
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(
            minutes=15
        )

        # End time: current time minus 15-minute buffer to avoid late-arriving data
        # This matches the analytics_job_processor_v2.py approach
        buffered_end = now - timedelta(minutes=15)

        return day_start, buffered_end

    def get_session_conversation_summary(self, session_id: str) -> Optional[str]:
        """Get conversation summary for a session from PostgreSQL (read-from-PG)."""
        if not session_id:
            return None

        try:
            session_data = Conversations().get_session_row_sync(session_id)
            if session_data:
                return session_data.get("conversationSummary")
            return None
        except Exception as e:
            logger.error(
                f"Error getting session conversation summary for {session_id}: {e}"
            )
            return None

    def extract_daily_runs_data(
        self, target_user_ids: List[str] = None
    ) -> List[Dict[str, Any]]:
        """Extract runs data for current day with buffer (read from PG). If target_user_ids is None, processes all users."""
        try:
            day_start, day_end = self.get_daily_boundaries()
            start_timestamp = int(day_start.timestamp() * 1000)
            end_timestamp = int(day_end.timestamp() * 1000)

            logger.info(
                f"Extracting daily runs from {day_start} to {day_end} (with 15min buffer)"
            )
            add_breadcrumb(
                message="Starting daily runs extraction",
                category="daily_run_categorizer",
                level="info",
                data={"day_start": str(day_start), "day_end": str(day_end)},
            )

            items = Conversations().list_runs_created_in_range(
                since_ms=start_timestamp,
                until_ms=end_timestamp,
                user_ids=target_user_ids,
            )

            all_runs = []
            for item in items:
                run_data = item.get("data") or {}
                messages = run_data.get("messages", [])
                json_safe_messages = convert_decimals_to_float(messages)

                human_queries = []
                for message in json_safe_messages:
                    if message.get("type") == "human":
                        message_data = message.get("data", {})
                        content = message_data.get("content", "")
                        if content and content.strip():
                            human_queries.append(content.strip())

                if human_queries:
                    run_info = {
                        "run_id": item.get("runId", ""),
                        "session_id": item.get("sessionId", ""),
                        "user_id": item.get("userId", ""),
                        "created_at": item.get("createdAt", 0),
                        "run_type": run_data.get("run_type", "text"),
                        "human_queries": human_queries,
                        "primary_query": human_queries[0] if human_queries else "",
                    }
                    all_runs.append(run_info)

            logger.info(f"Extracted {len(all_runs)} runs for daily processing")
            add_breadcrumb(
                message="Daily runs extraction completed",
                category="daily_run_categorizer",
                level="info",
                data={"total_runs": len(all_runs)},
            )
            return convert_decimals_to_float(all_runs)

        except Exception as e:
            logger.error(f"Error extracting daily runs data: {e}")
            capture_exception(
                e,
                tags={
                    "component": "daily_run_categorizer",
                    "error_type": "extraction_error",
                },
                extra={"target_user_ids": target_user_ids},
            )
            raise

    def categorize_single_run(
        self,
        primary_query: str,
        run_id: str,
        run_type: str = "text",
        session_id: str = "",
        persona: str = DEFAULT_PERSONA,
    ) -> RunCategorization:
        """Categorize a single run using predefined categories.

        ``persona`` selects the taxonomy on the text/voice path (tam→REGULAR,
        msl→MSL, tll→TLL; unknown→TAM). ``post_call`` is not persona-branched.
        """
        # For post_call runs, try to get conversation summary instead of primary query
        content_to_categorize = primary_query
        if run_type == "post_call" and session_id:
            conversation_summary = self.get_session_conversation_summary(session_id)
            if conversation_summary and conversation_summary.strip():
                content_to_categorize = conversation_summary
                logger.debug(f"Using conversation summary for post_call run {run_id}")
            else:
                logger.warning(
                    f"No conversation summary found for session {session_id}, using primary query"
                )

        persona_key = (persona or DEFAULT_PERSONA).strip().lower()

        # Select category set. post_call keeps its own taxonomy regardless of
        # persona; text/voice picks the persona taxonomy (default TAM).
        if run_type == "post_call":
            categories = POSTCALL_CATEGORIES
            descriptions = POSTCALL_CATEGORY_DESCRIPTIONS
            kind, content = "post_call", content_to_categorize
        else:
            categories, descriptions, kind = _PERSONA_TAXONOMY.get(
                persona_key, _PERSONA_TAXONOMY[DEFAULT_PERSONA]
            )
            content = primary_query

        categories_with_desc = "\n".join(
            [f"- {cat}: {desc}" for cat, desc in zip(categories, descriptions)]
        )

        try:
            # A client without run category wording (NotImplementedError) gets
            # the default category below, like a failed call.
            prompt = category_prompt(kind, categories_with_desc, content)
            response = self._llm.parse(
                "run_categorizer",
                RenderedPrompt(prompt, PROMPT_VARIANT),
                RunCategorization,
            )

            result = response.choices[0].message.parsed
            result.run_id = run_id
            return result

        except Exception as e:
            logger.error(f"Error categorizing {run_type} run {run_id}: {e}")
            # Return default categorization based on run type / persona
            if run_type == "post_call":
                default_category = "Clinical Information Needs"
            else:
                default_category = _PERSONA_DEFAULT_CATEGORY.get(
                    persona_key, _PERSONA_DEFAULT_CATEGORY[DEFAULT_PERSONA]
                )

            return RunCategorization(
                run_id=run_id,
                categories=[default_category],
                confidence=0.0,
                primary_category=default_category,
                reasoning=f"Error during categorization, assigned default category due to: {str(e)[:100]}",
            )

    def categorize_all_runs_with_batching(
        self, runs_data: List[Dict[str, Any]], batch_size: int = 100
    ) -> List[RunCategorization]:
        """Categorize all runs with batching and intermediate CSV saves"""
        logger.info(
            f"Starting categorization of {len(runs_data)} runs in batches of {batch_size}"
        )
        add_breadcrumb(
            message="Starting batch categorization",
            category="daily_run_categorizer",
            level="info",
            data={"total_runs": len(runs_data), "batch_size": batch_size},
        )

        all_categorizations = []
        total_runs = len(runs_data)

        for batch_start in range(0, total_runs, batch_size):
            batch_end = min(batch_start + batch_size, total_runs)
            batch_runs = runs_data[batch_start:batch_end]

            logger.info(
                f"Processing batch {batch_start // batch_size + 1}: runs {batch_start + 1}-{batch_end}"
            )

            # Categorize current batch
            batch_categorizations = []
            for run_data in batch_runs:
                categorization = self.categorize_single_run(
                    run_data["primary_query"],
                    run_data["run_id"],
                    run_data.get("run_type", "text"),
                    run_data.get("session_id", ""),
                    run_data.get("persona", DEFAULT_PERSONA),
                )
                batch_categorizations.append(categorization)

            # Add to overall list
            all_categorizations.extend(batch_categorizations)

            logger.info(
                f"Completed batch {batch_start // batch_size + 1}: {len(batch_categorizations)} runs categorized"
            )

            # Save intermediate results after each batch
            try:
                self.save_batch_results(
                    batch_runs, batch_categorizations, batch_start // batch_size + 1
                )
            except Exception as e:
                logger.warning(
                    f"Failed to save batch {batch_start // batch_size + 1}: {e}"
                )
                capture_exception(
                    e,
                    tags={
                        "component": "daily_run_categorizer",
                        "error_type": "batch_save_error",
                    },
                    extra={
                        "batch_number": batch_start // batch_size + 1,
                        "batch_size": len(batch_categorizations),
                    },
                )
                # Continue processing even if batch save fails

            logger.info(
                f"Progress: {len(all_categorizations)}/{total_runs} runs completed ({len(all_categorizations) / total_runs * 100:.1f}%)"
            )

        logger.info(f"Completed categorization of all {len(all_categorizations)} runs")
        add_breadcrumb(
            message="Batch categorization completed",
            category="daily_run_categorizer",
            level="info",
            data={"total_categorizations": len(all_categorizations)},
        )
        return all_categorizations

    def save_batch_results(
        self,
        batch_runs: List[Dict[str, Any]],
        batch_categorizations: List[RunCategorization],
        batch_number: int,
    ):
        """Save intermediate batch results to CSV (local and S3)"""
        # Create session categories for this batch
        batch_session_categories = self.aggregate_session_categories(
            batch_runs, batch_categorizations
        )

        # Create JSON structure for this batch
        batch_json = self.create_session_categorizations_json(
            batch_runs, batch_session_categories
        )

        # Convert to CSV data
        batch_csv_data = self.convert_json_to_csv_data(batch_json)

        if batch_csv_data:
            # Generate batch filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            batch_filename = f"run_categories_batch_{batch_number:03d}_{timestamp}.csv"

            # Save batch locally and to S3
            self.save_csv_batch(batch_csv_data, batch_filename)

            logger.info(
                f"Saved batch {batch_number} with {len(batch_csv_data)} records"
            )

    def save_csv_batch(self, csv_data: List[Dict[str, str]], filename: str):
        """Save CSV data for a batch (local and S3)"""
        s3_key = f"data/run_categories/{filename}"  # Save directly to root folder

        # CSV headers
        fieldnames = [
            "run_id",
            "session_id",
            "user_id",
            "category",
            "category_type",
            "created_at",
            "created_date",
            "primary_query",
            "run_type",
            "persona",
            "reasoning",
            "confidence",
        ]

        # Create CSV content
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_data)
        csv_content = output.getvalue()
        output.close()

        # Skip local save - upload directly to S3

        # Upload to S3
        try:
            self.s3_client.put_object(
                Bucket=self.s3_bucket,
                Key=s3_key,
                Body=csv_content,
                ContentType="text/csv",
            )
            logger.info(f"Uploaded batch to S3: s3://{self.s3_bucket}/{s3_key}")
        except Exception as e:
            logger.warning(f"Failed to upload batch to S3: {e}")
            capture_exception(
                e,
                tags={
                    "component": "daily_run_categorizer",
                    "error_type": "s3_upload_error",
                },
                extra={"s3_key": s3_key, "filename": filename},
            )

        # Dual-write the same rows into Postgres (Rep Dashboard Section 3).
        # S3 stays the source of truth: a Postgres failure is logged but never
        # blocks the run, and the backfill script reconciles any gap on its
        # next pass. Idempotent via UNIQUE(run_id, category, category_type).
        self._upsert_rows_to_postgres(csv_data, filename=filename)

    def _upsert_rows_to_postgres(
        self, csv_rows: List[Dict[str, str]], filename: str = ""
    ) -> None:
        """Best-effort upsert of categorizer rows into public.run_categories.

        Delegates to the shared, idempotent write path used by both this daily
        job and scripts/backfill_run_categories.py. Never raises — failures are
        logged and reported to Sentry so the S3 write (already done) stands.
        """
        if not csv_rows:
            return
        try:
            from control_plane.features.analytics.services.run_category_rows import (
                upsert_run_category_rows,
            )

            result = upsert_run_category_rows(csv_rows)
            logger.info(
                f"Upserted batch to Postgres run_categories: "
                f"upserted={result['upserted']} skipped={result['skipped']}"
            )
        except Exception as e:
            logger.warning(f"Failed to upsert batch to Postgres: {e}")
            capture_exception(
                e,
                tags={
                    "component": "daily_run_categorizer",
                    "error_type": "postgres_upsert_error",
                },
                extra={"csv_record_count": len(csv_rows), "filename": filename},
            )

    def categorize_all_runs(
        self, runs_data: List[Dict[str, Any]]
    ) -> List[RunCategorization]:
        """Legacy method - now uses batching by default"""
        return self.categorize_all_runs_with_batching(runs_data, batch_size=10)

    def aggregate_session_categories(
        self,
        runs_data: List[Dict[str, Any]],
        run_categorizations: List[RunCategorization],
    ) -> Dict[str, Any]:
        """Aggregate distinct categories by session"""
        logger.info("Aggregating categories by session")

        # Create mapping of run_id to categorization
        run_cat_map = {cat.run_id: cat for cat in run_categorizations}

        # Group runs by session
        session_runs = defaultdict(list)
        for run_data in runs_data:
            session_runs[run_data["session_id"]].append(run_data)

        session_categories = {}

        for session_id, session_run_list in session_runs.items():
            # Collect all distinct categories for this session
            session_cats = set()
            session_primary_cats = []
            run_details = []

            for run_data in session_run_list:
                run_id = run_data["run_id"]
                if run_id in run_cat_map:
                    categorization = run_cat_map[run_id]
                    session_cats.update(categorization.categories)
                    session_primary_cats.append(categorization.primary_category)

                    run_details.append(
                        {
                            "run_id": run_id,
                            "primary_query": run_data["primary_query"],
                            "categories": categorization.categories,
                            "primary_category": categorization.primary_category,
                            "confidence": categorization.confidence,
                            "reasoning": categorization.reasoning,
                            "created_at": run_data["created_at"],
                            "run_type": run_data[
                                "run_type"
                            ],  # Include original run_type from DB
                            "persona": run_data.get("persona", DEFAULT_PERSONA),
                        }
                    )

            # Sort runs by creation time
            run_details.sort(key=lambda x: x["created_at"])

            session_categories[session_id] = {
                "session_id": session_id,
                "user_id": session_run_list[0]["user_id"],
                "distinct_categories": sorted(list(session_cats)),
                "total_categories": len(session_cats),
                "total_runs": len(run_details),
                "primary_categories": session_primary_cats,
                "most_common_primary": (
                    max(set(session_primary_cats), key=session_primary_cats.count)
                    if session_primary_cats
                    else None
                ),
                "runs": run_details,
            }

        logger.info(f"Processed {len(session_categories)} sessions")
        return session_categories

    def create_session_categorizations_json(
        self, runs_data: List[Dict[str, Any]], session_categories: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create session_categorizations JSON structure"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Determine which category sets were used
        run_types = set(run_data.get("run_type", "text") for run_data in runs_data)

        categories_metadata = {}
        if "post_call" in run_types:
            categories_metadata["postcall_categories"] = POSTCALL_CATEGORIES
        if any(rt != "post_call" for rt in run_types):
            categories_metadata["regular_categories"] = REGULAR_CATEGORIES

        session_results = {
            "metadata": {
                "total_sessions": len(session_categories),
                "total_runs": len(runs_data),
                "run_types_processed": list(run_types),
                "categories_used": categories_metadata,
                "timestamp": timestamp,
            },
            "session_categorizations": list(session_categories.values()),
        }

        return session_results

    def clean_category_name(self, category: str) -> str:
        """Clean category names by removing description suffixes and commas"""
        clean_name = category.split(":")[0].strip()
        clean_name = clean_name.replace(",", "")
        return clean_name

    def remove_commas(self, text: str) -> str:
        """Remove all commas from text to prevent CSV parsing issues"""
        if text is None:
            return ""
        return str(text).replace(",", "")

    def convert_timestamp_to_date(self, timestamp: float) -> str:
        """Convert timestamp to YYYY-MM-DD date format"""
        try:
            dt = datetime.fromtimestamp(timestamp / 1000)
            return dt.strftime("%Y-%m-%d")
        except:
            return "1970-01-01"

    def convert_timestamp_to_datetime(self, timestamp: float) -> str:
        """Convert timestamp to YYYY-MM-DD HH:MM:SS format"""
        try:
            dt = datetime.fromtimestamp(timestamp / 1000)
            return dt.strftime("%Y-%m-%d %H:%M:%S")
        except:
            return "1970-01-01 00:00:00"

    def convert_json_to_csv_data(
        self, session_categorizations_json: Dict[str, Any]
    ) -> List[Dict[str, str]]:
        """Convert session categorizations JSON to CSV data format"""
        logger.info("Converting JSON to CSV data format")

        # We'll use the actual run_type from each run instead of a default
        # Get current date for insight creation
        current_date = datetime.now().strftime("%Y-%m-%d")

        csv_rows = []

        # Process each session
        for session in session_categorizations_json["session_categorizations"]:
            session_id = session["session_id"]
            user_id = session["user_id"]

            # Process each run in the session
            for run in session["runs"]:
                run_id = self.remove_commas(run["run_id"])
                primary_query = self.remove_commas(run["primary_query"])
                created_at = self.convert_timestamp_to_datetime(run["created_at"])
                created_date = (
                    current_date  # Use current timestamp for insight creation
                )
                primary_category = self.clean_category_name(run["primary_category"])
                reasoning = self.remove_commas(run.get("reasoning", ""))
                confidence = run.get("confidence", 0.0)
                # Use the original run_type from the DB
                original_run_type = run.get("run_type", "text")
                persona = run.get("persona", DEFAULT_PERSONA)

                # Create records for all assigned categories
                for category in run["categories"]:
                    clean_category = self.clean_category_name(category)
                    csv_rows.append(
                        {
                            "run_id": run_id,
                            "session_id": self.remove_commas(session_id),
                            "user_id": self.remove_commas(user_id),
                            "category": self.remove_commas(clean_category),
                            "category_type": "assigned",
                            "created_at": created_at,
                            "created_date": created_date,
                            "primary_query": self.remove_commas(primary_query),
                            "run_type": original_run_type,
                            "persona": persona,
                            "reasoning": reasoning,
                            "confidence": confidence,
                        }
                    )

                # Create additional record for primary category
                assigned_clean = [
                    self.clean_category_name(cat) for cat in run["categories"]
                ]
                csv_rows.append(
                    {
                        "run_id": run_id,
                        "session_id": self.remove_commas(session_id),
                        "user_id": self.remove_commas(user_id),
                        "category": self.remove_commas(primary_category),
                        "category_type": "primary",
                        "created_at": created_at,
                        "created_date": created_date,
                        "primary_query": self.remove_commas(primary_query),
                        "run_type": original_run_type,
                        "persona": persona,
                        "reasoning": reasoning,
                        "confidence": confidence,
                    }
                )

        logger.info(f"Converted to {len(csv_rows)} CSV records")
        return csv_rows

    def upload_csv_to_s3(self, csv_data: List[Dict[str, str]]) -> str:
        """Upload CSV data directly to S3"""
        if not csv_data:
            logger.warning("No CSV data to upload")
            return ""

        # Generate timestamped filename for daily run
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"daily_run_categories_{timestamp}.csv"
        s3_key = f"data/run_categories/{filename}"

        # CSV headers
        fieldnames = [
            "run_id",
            "session_id",
            "user_id",
            "category",
            "category_type",
            "created_at",
            "created_date",
            "primary_query",
            "run_type",
            "persona",
            "reasoning",
            "confidence",
        ]

        try:
            # Create CSV content in memory
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_data)
            csv_content = output.getvalue()
            output.close()

            # Skip local save - upload directly to S3

            # Upload to S3
            self.s3_client.put_object(
                Bucket=self.s3_bucket,
                Key=s3_key,
                Body=csv_content,
                ContentType="text/csv",
            )

            s3_url = f"s3://{self.s3_bucket}/{s3_key}"
            logger.info(f"Uploaded {filename} with {len(csv_data)} records to {s3_url}")
            add_breadcrumb(
                message="CSV upload to S3 completed",
                category="daily_run_categorizer",
                level="info",
                data={"s3_url": s3_url, "record_count": len(csv_data)},
            )
            return s3_url

        except Exception as e:
            logger.error(f"Error uploading CSV to S3: {e}")
            capture_exception(
                e,
                tags={
                    "component": "daily_run_categorizer",
                    "error_type": "s3_upload_error",
                },
                extra={"csv_record_count": len(csv_data), "filename": filename},
            )
            raise

    def _apply_author_persona_and_exclude_admins(
        self, runs_data: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Attach author persona to each run and drop admin/impersonation runs.

        A run's ``user_id`` is the true author's sub (impersonation only sets
        provider_user_id). Only real field reps (``role='user'``) are kept;
        their persona (default ``tam`` when unmapped) is attached for taxonomy
        selection and the ``run_categories.persona`` stamp. Admin roles and
        unresolved/orphan authors are excluded.

        On resolution failure we return ``[]`` (skip the run safely) rather than
        risk categorizing admin/mislabeled data — Sentry captures the error.
        """
        if not runs_data:
            return runs_data

        subs = {r.get("user_id") for r in runs_data if r.get("user_id")}
        try:
            author_map = get_author_role_persona_map(subs)
        except Exception as e:
            logger.error(f"Author persona/role resolution failed: {e}")
            capture_exception(
                e,
                tags={
                    "component": "daily_run_categorizer",
                    "error_type": "author_resolution_error",
                },
                extra={"distinct_authors": len(subs)},
            )
            return []

        kept: List[Dict[str, Any]] = []
        excluded = 0
        for run in runs_data:
            info = author_map.get(run.get("user_id")) or {}
            if info.get("role_name") != FIELD_REP_ROLE:
                excluded += 1
                continue
            run["persona"] = info.get("persona") or DEFAULT_PERSONA
            kept.append(run)

        logger.info(
            f"Author filter: kept {len(kept)} field-rep runs, "
            f"excluded {excluded} admin/unresolved runs"
        )
        add_breadcrumb(
            message="Author persona filter applied",
            category="daily_run_categorizer",
            level="info",
            data={"kept": len(kept), "excluded": excluded},
        )
        return kept

    def process_daily_runs_categorization(
        self, target_user_ids: List[str] = None
    ) -> str:
        """Main process: extract, categorize, convert to CSV and upload to S3 (DAILY RUN). If target_user_ids is None, processes all users."""
        logger.info("Starting DAILY runs categorization process")
        add_breadcrumb(
            message="Starting daily runs categorization",
            category="daily_run_categorizer",
            level="info",
            data={
                "target_user_ids": target_user_ids,
                "process_all_users": target_user_ids is None,
            },
        )

        # Step 1: Extract daily runs data with buffer
        runs_data = self.extract_daily_runs_data(target_user_ids)
        if not runs_data:
            logger.warning("No runs found for today")
            add_breadcrumb(
                message="No runs found for daily processing",
                category="daily_run_categorizer",
                level="warning",
                data={
                    "target_user_ids": target_user_ids,
                    "process_all_users": target_user_ids is None,
                },
            )
            return ""

        # Step 1b: Attach author persona + exclude admin/impersonation runs so
        # only real field-rep activity is categorized (ENG-646).
        runs_data = self._apply_author_persona_and_exclude_admins(runs_data)
        if not runs_data:
            logger.warning("No field-rep runs to categorize after admin exclusion")
            return ""

        # Step 2: Categorize all runs (this handles batching and uploads batch files)
        run_categorizations = self.categorize_all_runs(runs_data)

        # Note: Individual batch files are already uploaded to S3 during categorization
        # No need for additional daily summary file

        # Log summary
        logger.info("DAILY runs categorization completed successfully")
        logger.info(f"Processed {len(runs_data)} runs with batch files uploaded to S3")

        add_breadcrumb(
            message="Daily runs categorization completed successfully",
            category="daily_run_categorizer",
            level="info",
            data={
                "runs_processed": len(runs_data),
                "batch_processing": True,
            },
        )

        return "Batch processing completed - check S3 for individual batch files"


def main():
    """Main execution function - processes all users"""

    try:
        logger.info("Starting daily run categorizer main process")
        add_breadcrumb(
            message="Daily categorizer main process started",
            category="daily_run_categorizer",
            level="info",
            data={"processing_mode": "all_users"},
        )

        categorizer = DailyRunCategorizer()
        # Process all users by passing None (remove target_user_ids filter)
        s3_url = categorizer.process_daily_runs_categorization(target_user_ids=None)

        if s3_url:
            logger.info("Daily runs categorization completed successfully!")
            logger.info(f"Result: {s3_url}")
        else:
            logger.warning("No data processed for today")

    except Exception as e:
        logger.error(f"Error in daily runs categorization: {e}")
        capture_exception(
            e,
            tags={
                "component": "daily_run_categorizer",
                "error_type": "main_process_error",
            },
            extra={"processing_mode": "all_users"},
        )
        raise


if __name__ == "__main__":
    main()
