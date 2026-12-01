from typing import Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from libs.logging.logging import get_logger

logger = get_logger("security")


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """
    Middleware for adding security headers to responses.

    This middleware adds the following security headers:
    - Strict-Transport-Security (HSTS): Forces HTTPS connections
    - X-Content-Type-Options: Prevents MIME type sniffing
    - X-Frame-Options: Prevents clickjacking attacks
    - X-XSS-Protection: Enables browser XSS protection (legacy browsers)
    """

    def __init__(
        self,
        app,
        hsts_max_age: int = 31536000,  # 1 year in seconds
        hsts_include_subdomains: bool = True,
        hsts_preload: bool = False,
    ):
        """
        Initialize the security headers middleware.

        Args:
            app: The ASGI application
            hsts_max_age: How long browsers should remember to use HTTPS (default: 1 year)
            hsts_include_subdomains: Whether to apply HSTS to subdomains (default: True)
            hsts_preload: Whether to include preload directive (default: False)
                         Note: Only enable if you're ready to submit to browser preload lists
        """
        super().__init__(app)
        self.hsts_max_age = hsts_max_age
        self.hsts_include_subdomains = hsts_include_subdomains
        self.hsts_preload = hsts_preload

        # Build HSTS header value
        hsts_parts = [f"max-age={self.hsts_max_age}"]
        if self.hsts_include_subdomains:
            hsts_parts.append("includeSubDomains")
        if self.hsts_preload:
            hsts_parts.append("preload")
        self.hsts_header_value = "; ".join(hsts_parts)

        logger.info(
            f"Security headers middleware initialized with HSTS: {self.hsts_header_value}"
        )

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """
        Process the request and add security headers to the response.
        """
        # Process the request
        response = await call_next(request)

        # Only add HSTS header if the request was made over HTTPS
        # Check both the X-Forwarded-Proto header (from ALB) and the request scheme
        forwarded_proto = request.headers.get("x-forwarded-proto", "")
        request_scheme = request.url.scheme

        if forwarded_proto.lower() == "https" or request_scheme == "https":
            # Add HSTS header for HTTPS requests
            response.headers["Strict-Transport-Security"] = self.hsts_header_value

        # Add other security headers (these apply to both HTTP and HTTPS)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; frame-ancestors 'none';"
        )
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = (
            "geolocation=(), microphone=(), camera=()"
        )

        return response
