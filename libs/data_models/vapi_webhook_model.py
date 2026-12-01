from typing import Any, Dict

from pydantic import BaseModel, ConfigDict


# ---------- VAPI Webhook Request ----------
class WebhookPayload(BaseModel):
    """Basic webhook payload model for validation"""

    model_config = ConfigDict(extra="allow")

    message: Dict[str, Any]
