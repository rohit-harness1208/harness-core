import os

AUTH_CALLBACK_URLS_MAPPING = os.getenv("AUTH_CALLBACK_URLS_MAPPING")


def get_callback_url_for_request(request_url: str) -> str:
    """Get the appropriate callback URL based on request URL domain"""
    if not AUTH_CALLBACK_URLS_MAPPING:
        return os.getenv("AUTH_CALLBACK_URL", "http://localhost:8000/api/auth/callback")

    try:
        # Extract domain from request_url
        domain = None
        if request_url:
            from urllib.parse import urlparse

            parsed_url = urlparse(request_url)
            if parsed_url.netloc:
                # Parse the mapping: "domain1|url1,domain2|url2"
                url_mappings = {}
                for mapping in AUTH_CALLBACK_URLS_MAPPING.split(","):
                    if "|" in mapping:
                        mapped_domain, callback_url = mapping.strip().split("|", 1)
                        url_mappings[mapped_domain.strip()] = callback_url.strip()

                # First, try exact netloc match (includes port, e.g., localhost:5173)
                if parsed_url.netloc in url_mappings:
                    return url_mappings[parsed_url.netloc]

                # Fallback to primary domain matching
                domain_parts = parsed_url.netloc.split(".")
                if len(domain_parts) >= 2:
                    domain = ".".join(domain_parts[-2:])
                    if domain in url_mappings:
                        return url_mappings[domain]

    except (ValueError, Exception):
        pass

    # Fallback to default callback URL
    return os.getenv("AUTH_CALLBACK_URL", "http://localhost:8000/api/auth/callback")
