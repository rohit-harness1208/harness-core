from fastapi import Request
from user_agents import parse


def is_mobile_device(request: Request) -> bool:
    """
    Detect if the request is from a mobile device or tablet based on User-Agent header.

    Args:
        request: FastAPI request object
    Returns:
        True if mobile device or tablet, False if desktop/web
    """
    user_agent_string = request.headers.get("user-agent", "")
    user_agent = parse(user_agent_string)

    # Consider both mobile phones and tablets as "mobile" for deep link purposes
    return user_agent.is_mobile or user_agent.is_tablet


def get_user_agent_info(request: Request) -> dict:
    """
    Extract detailed user agent information for logging/analytics.

    Args:
        request: FastAPI request object

    Returns:
        Dictionary with comprehensive user agent info
    """
    user_agent_string = request.headers.get("user-agent", "")
    user_agent = parse(user_agent_string)

    return {
        "user_agent": user_agent_string,
        "is_mobile": user_agent.is_mobile,
        "is_tablet": user_agent.is_tablet,
        "is_pc": user_agent.is_pc,
        "is_touch_capable": user_agent.is_touch_capable,
        "is_bot": user_agent.is_bot,
        "browser": {
            "family": user_agent.browser.family,
            "version": user_agent.browser.version_string,
        },
        "os": {"family": user_agent.os.family, "version": user_agent.os.version_string},
        "device": {
            "family": user_agent.device.family,
            "brand": user_agent.device.brand,
            "model": user_agent.device.model,
        },
        "platform": (
            "mobile" if (user_agent.is_mobile or user_agent.is_tablet) else "web"
        ),
        "description": str(user_agent),
    }
