# UNUSED: no callers on dev as of 2026-11-04 (only its own __main__ and a test);
# copied by the copy rule, review after the refactor.
"""PostHog device metrics (HogQL).

Copied from ``processors/analytics_processors/get_device_metrics.py``.
Unchanged; PostHog is reached through the shared ``libs.utils.posthog_utils``
(choice A6).
"""

from libs.utils.posthog_utils import run_hogql_query


def get_device_metrics(start_date: str, end_date: str, email_list: list[str]) -> dict:
    """
    Get device type breakdown from PostHog within a date range for specified emails.

    Note: This query filters by timestamp range but doesn't group by day, so timezone
    conversion is handled by the caller (analytics_processor) which passes UTC boundaries.

    Args:
        start_date: Start date in format 'YYYY-MM-DD HH:MM:SS' (assumed UTC)
        end_date: End date in format 'YYYY-MM-DD HH:MM:SS' (assumed UTC)
        email_list: List of email addresses to filter by

    Returns:
        Query results with device type breakdown for the specified time range
    """
    # Convert email list to tuple format for the query
    emails_tuple = ", ".join([f"'{email}'" for email in email_list])

    query = f"""
    SELECT
        SUM(total) AS total,
        arrayMap(i -> if(ifNull(greaterOrEquals(row_number, 26), 0), '$$_posthog_breakdown_other_$$', i), breakdown_value) AS breakdown_value
    FROM
        (SELECT
            count AS total,
            breakdown_value AS breakdown_value,
            row_number() OVER (ORDER BY total DESC) AS row_number
        FROM
            (SELECT
                sum(total) AS count,
                [ifNull(toString(breakdown_value_1), '$$_posthog_breakdown_null_$$')] AS breakdown_value
            FROM
                (SELECT
                    count() AS total,
                    ifNull(nullIf(toString(properties.$device_type), ''), '$$_posthog_breakdown_null_$$') AS breakdown_value_1
                FROM
                    events AS e SAMPLE 1
                WHERE
                    and(greaterOrEquals(timestamp, toStartOfInterval(assumeNotNull(toDateTime('{start_date}')), toIntervalDay(1))), lessOrEquals(timestamp, assumeNotNull(toDateTime('{end_date}'))), in(person.properties.email, tuple({emails_tuple})))
                GROUP BY
                    breakdown_value_1)
            GROUP BY
                breakdown_value_1
            ORDER BY
                breakdown_value ASC)
        ORDER BY
            total DESC,
            breakdown_value ASC)
    WHERE
        arrayExists(x -> isNotNull(x), breakdown_value)
    GROUP BY
        breakdown_value
    ORDER BY
        if(has(breakdown_value, '$$_posthog_breakdown_other_$$'), 2, if(has(breakdown_value, '$$_posthog_breakdown_null_$$'), 1, 0)) ASC,
        total DESC,
        breakdown_value ASC
    LIMIT 50000
    """

    return run_hogql_query(query)


# Example usage
if __name__ == "__main__":
    import json

    from dotenv import load_dotenv
    from libs.commons.utils.analytics_utils import load_analytics_email_list

    load_dotenv()

    # Load email list from TAM seeder
    emails = load_analytics_email_list()

    if not emails:
        print("Error: No emails found in TAM seeder")
        print("Make sure TAM data is loaded with await seeder.load_tam_data()")
        exit(1)

    print(f"=== Device Metrics for {len(emails)} users ===")
    result = get_device_metrics(
        start_date="2025-11-01 00:00:00",
        end_date="2025-11-08 23:59:59",
        email_list=emails,
    )
    print(json.dumps(result, indent=2))
