import os

import requests
from dotenv import load_dotenv

load_dotenv()

# Configuration
POSTHOG_API_KEY = os.getenv("POSTHOG_API_KEY")
POSTHOG_PROJECT_ID = os.getenv("POSTHOG_PROJECT_ID")
POSTHOG_HOST = os.getenv("POSTHOG_HOST")

# Headers for authentication
headers = {
    "Authorization": f"Bearer {POSTHOG_API_KEY}",
    "Content-Type": "application/json",
}


def run_hogql_query(query):
    """
    Execute a HogQL query (PostHog's SQL-like language)
    Example query: "SELECT event, count() FROM events WHERE timestamp > now() - INTERVAL 7 DAY GROUP BY event"
    """
    url = f"{POSTHOG_HOST}/api/projects/{POSTHOG_PROJECT_ID}/query"

    data = {"query": {"kind": "HogQLQuery", "query": query}}

    response = requests.post(url, headers=headers, json=data)
    return response.json()
