import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from libs.database.session_repository import (
    get_by_session_id_async as session_repo_get_by_session_id_async,
)
from libs.database.session_repository import (
    update_async as session_repo_update_async,
)
from libs.logging.logging import get_logger
from libs.workflow.langfuse_client import apply_langfuse
from libs.workflow.llm_models import chat_model, get_llm_config
from libs.workflow.prompts.generate_title_prompt import (
    get_conversation_title_from_messages_prompt,
)

logger = get_logger(__name__)


# TODO: Add caching on this - since most of the time the title would already be there
async def get_session_details(session_id: str) -> Optional[Dict]:
    """Get session details from PostgreSQL (read-from-PG during migration)."""
    if not session_id:
        return None

    try:
        return await session_repo_get_by_session_id_async(session_id)
    except Exception as e:
        logger.error(f"Failed to get session details for {session_id}: {e}")
        return None


def _should_generate_session_title(session_details, user_messages) -> bool:
    is_title_generated = session_details.get("isTitleGenerated")
    user_messages_str = "\n".join(user_messages)
    if is_title_generated:
        return False
    elif len(user_messages_str) >= 30:
        return True
    return False


async def generate_and_save_session_title(
    session_id: str,
    messages: List[Dict],
    llm=None,
    terminology: str = "",
) -> Optional[str]:
    """Generate session title using LLM and save to session table."""
    if not messages or not session_id:
        return None

    try:
        # Step 4: Get Session Details
        session_details = await get_session_details(session_id)
        if not session_details:
            logger.debug(f"Session {session_id} not found, skipping title generation")
            return None

        # Extract full conversation (human + AI) for title generation
        user_messages = []
        conversation_turns = []
        for message in messages:
            msg_type = message.get("type")
            data = message.get("data", {})
            content = data.get("content", "")
            if not content or not isinstance(content, str):
                continue
            if msg_type == "human":
                user_messages.append(content)
                conversation_turns.append(f"Rep: {content}")
            elif msg_type == "ai":
                conversation_turns.append(f"Nexa: {content}")

        if not user_messages:
            logger.debug(f"No user messages found for session {session_id}")
            return None

        # Step 5: If session_title already exists then skip generating session title
        existing_title = session_details.get("sessionTitle")
        if not _should_generate_session_title(session_details, user_messages):
            return existing_title or None

        # Generate title using the prompt
        title_prompt = get_conversation_title_from_messages_prompt(
            conversation_turns, terminology=terminology
        )

        if llm is None:
            # Skip gracefully when no LLM key is configured instead of building a
            # client that raises "api_key client option must be set" on every turn
            # (turns a recurring error log into a single debug line).
            if not os.getenv("OPENAI_API_KEY"):
                logger.debug(
                    "No title LLM configured (OPENAI_API_KEY unset); "
                    "skipping title generation for %s",
                    session_id,
                )
                return None
            llm = chat_model(
                get_llm_config("session_title_default"),
                lambda model, **params: ChatOpenAI(model=model, **params),
            )

        llm_start_time = time.time()
        title_config = apply_langfuse(
            session_id=session_id,
            trace_name="session-title",
            tags=["session-title"],
        )
        response = await llm.ainvoke(
            [HumanMessage(content=title_prompt)], config=title_config
        )
        session_title = response.content.strip()
        llm_duration = time.time() - llm_start_time
        logger.info(
            f"LLM title generation time: {llm_duration:.3f}s for session_id: {session_id}"
        )

        # Remove any quotes or extra formatting
        session_title = session_title.strip("\"'")

        # Save title to session table. Write to Postgres only (DynamoDB write commented out).
        current_time = int(datetime.now(timezone.utc).timestamp() * 1000)
        storage_start = time.time()

        try:
            await session_repo_update_async(
                session_id,
                session_title=session_title,
                updated_at=current_time,
                is_title_generated=True,
            )
        except Exception as pg_err:
            logger.warning("PG session title update failed: %s", pg_err)

        storage_duration = time.time() - storage_start
        logger.info(
            f"Title storage time: {storage_duration:.3f}s for session_id: {session_id}"
        )
        logger.debug(f"Saved session title for session {session_id}: {session_title}")
        return session_title

    except Exception as e:
        logger.error(f"Failed to generate or save session title: {e}")
        # Don't raise - this is not critical for the main flow
        return None
