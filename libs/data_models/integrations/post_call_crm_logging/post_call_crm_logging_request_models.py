from typing import List, Optional

from pydantic import BaseModel


class PostCallCrmUserLoggingConfigRequest(BaseModel):
    provider_user_id: str
    provider: str
    current_hcp_mdm_ids: Optional[List[str]] = None
