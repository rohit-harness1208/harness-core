"""
HTTP Helper Module

Abstract base class for making HTTP requests with standardized error handling,
logging, and retry logic.
"""

import asyncio
import json
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union
from urllib.parse import urljoin

import aiohttp
import sentry_sdk

from libs.logging.logging import get_logger

logger = get_logger(__name__)


class HTTPHelper(ABC):
    """
    Abstract base class for HTTP operations with built-in error handling,
    logging, and retry logic.
    """

    def __init__(
        self,
        base_url: str,
        timeout: int = 30,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        """
        Initialize HTTP helper.

        Args:
            base_url: Base URL for API requests
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            retry_delay: Delay between retries in seconds
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    @abstractmethod
    def get_default_headers(self) -> Dict[str, str]:
        """
        Get default headers for requests.
        Must be implemented by subclasses.

        Returns:
            Dict of default headers
        """
        pass

    async def get(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Make GET request.

        Args:
            endpoint: API endpoint (relative to base_url)
            params: Query parameters
            headers: Additional headers
            **kwargs: Additional aiohttp parameters

        Returns:
            Response data as dictionary

        Raises:
            HTTPError: If request fails after all retries
        """
        return await self._make_request(
            "GET", endpoint, params=params, headers=headers, **kwargs
        )

    async def post(
        self,
        endpoint: str,
        data: Optional[Union[Dict[str, Any], str]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Make POST request.

        Args:
            endpoint: API endpoint (relative to base_url)
            data: Form data or raw string data
            json_data: JSON data (takes precedence over data)
            headers: Additional headers
            **kwargs: Additional aiohttp parameters

        Returns:
            Response data as dictionary

        Raises:
            HTTPError: If request fails after all retries
        """
        return await self._make_request(
            "POST", endpoint, data=data, json=json_data, headers=headers, **kwargs
        )

    async def put(
        self,
        endpoint: str,
        data: Optional[Union[Dict[str, Any], str]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Make PUT request.

        Args:
            endpoint: API endpoint (relative to base_url)
            data: Form data or raw string data
            json_data: JSON data (takes precedence over data)
            headers: Additional headers
            **kwargs: Additional aiohttp parameters

        Returns:
            Response data as dictionary

        Raises:
            HTTPError: If request fails after all retries
        """
        return await self._make_request(
            "PUT", endpoint, data=data, json=json_data, headers=headers, **kwargs
        )

    async def delete(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Make DELETE request.

        Args:
            endpoint: API endpoint (relative to base_url)
            params: Query parameters
            headers: Additional headers
            **kwargs: Additional aiohttp parameters

        Returns:
            Response data as dictionary

        Raises:
            HTTPError: If request fails after all retries
        """
        return await self._make_request(
            "DELETE", endpoint, params=params, headers=headers, **kwargs
        )

    async def _make_request(
        self, method: str, endpoint: str, **kwargs
    ) -> Dict[str, Any]:
        """
        Make HTTP request with retry logic.

        Args:
            method: HTTP method
            endpoint: API endpoint
            **kwargs: Request parameters

        Returns:
            Response data as dictionary

        Raises:
            HTTPError: If request fails after all retries
        """
        url = urljoin(self.base_url + "/", endpoint.lstrip("/"))

        # Merge headers
        headers = self.get_default_headers()
        if kwargs.get("headers"):
            headers.update(kwargs.pop("headers"))

        request_start_time = time.time()
        last_error = None

        for attempt in range(self.max_retries + 1):
            try:
                logger.debug(
                    f"Making {method} request to {url}",
                    extra={
                        "method": method,
                        "url": url,
                        "attempt": attempt + 1,
                        "max_attempts": self.max_retries + 1,
                    },
                )

                async with aiohttp.ClientSession(
                    timeout=self.timeout, headers=headers
                ) as session:
                    async with session.request(method, url, **kwargs) as response:
                        response_time = time.time() - request_start_time

                        # Log response details
                        logger.debug(
                            f"Received response {response.status}",
                            extra={
                                "method": method,
                                "url": url,
                                "status_code": response.status,
                                "response_time": f"{response_time:.3f}s",
                                "attempt": attempt + 1,
                            },
                        )

                        # Handle successful responses
                        if 200 <= response.status < 300:
                            try:
                                response_data = await response.json()
                                return response_data
                            except (json.JSONDecodeError, aiohttp.ContentTypeError):
                                # Return text if not JSON
                                text_response = await response.text()
                                return {
                                    "text": text_response,
                                    "status_code": response.status,
                                }

                        # Handle error responses
                        error_text = await response.text()
                        error_msg = f"HTTP {response.status}: {error_text}"

                        # Don't retry on redirects (3xx) or client errors
                        # (4xx) — retrying cannot change the outcome. A 3xx
                        # only reaches this point when aiohttp didn't follow
                        # it (e.g. allow_redirects=False or an unfollowable
                        # redirect).
                        if 300 <= response.status < 500:
                            raise HTTPError(
                                error_msg,
                                status_code=response.status,
                                response_text=error_text,
                            )

                        # Retry on server errors (5xx)
                        last_error = HTTPError(
                            error_msg,
                            status_code=response.status,
                            response_text=error_text,
                        )

            except HTTPError:
                # Re-raise immediately for 4xx (raised just above, inside this
                # same try) — the broad `except Exception` below would
                # otherwise swallow it and retry, defeating the documented
                # "don't retry on client errors" behavior.
                raise
            except aiohttp.ClientError as e:
                last_error = HTTPError(f"Client error: {str(e)}", original_error=e)
            except asyncio.TimeoutError as e:
                last_error = HTTPError(f"Request timeout: {str(e)}", original_error=e)
            except Exception as e:
                last_error = HTTPError(f"Unexpected error: {str(e)}", original_error=e)

            # Don't wait after the last attempt
            if attempt < self.max_retries:
                wait_time = self.retry_delay * (2**attempt)  # Exponential backoff
                logger.warning(
                    f"Request failed, retrying in {wait_time}s: "
                    f"{method} {url} -> {last_error}",
                    extra={
                        "method": method,
                        "url": url,
                        "attempt": attempt + 1,
                        "error": str(last_error),
                        "retry_delay": wait_time,
                    },
                )
                await asyncio.sleep(wait_time)

        # All retries exhausted
        logger.error(
            f"Request failed after {self.max_retries + 1} attempts: "
            f"{method} {url} -> {last_error}",
            extra={
                "method": method,
                "url": url,
                "final_error": str(last_error),
            },
        )

        # Report to Sentry
        sentry_sdk.set_context(
            "http_request",
            {
                "method": method,
                "url": url,
                "attempts": self.max_retries + 1,
                "total_time": time.time() - request_start_time,
            },
        )

        raise last_error


class HTTPError(Exception):
    """Custom HTTP error with additional context."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        response_text: Optional[str] = None,
        original_error: Optional[Exception] = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.response_text = response_text
        self.original_error = original_error

    def __str__(self):
        if self.status_code:
            return f"HTTPError({self.status_code}): {super().__str__()}"
        return f"HTTPError: {super().__str__()}"
