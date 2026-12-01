"""The VAPI ``get-analysis`` tool: run a chat turn synchronously for a voice call.

Copied from ``workflow/services/get_analysis.py``. Changes: catches
``WorkflowRequestError`` where it caught ``HTTPException`` (same status codes);
the chat turn is started through conversations' ``Chat`` (the same
``WorkflowService.execute_streaming``, of which ``process_message_streaming``
was an alias); moved here from the orchestration feature.
"""

import asyncio
import re
import time

from libs.data_models.streaming.streaming_models import StreamingStatusResponse
from libs.logging.logging import get_logger

from control_plane.features.conversations import Chat, WorkflowRequestError

logger = get_logger(__name__)


class GetAnalysisService:
    # VAPI docs: tool result must be a single-line string; large or multiline
    # results are silently dropped (content: null) or cause parsing errors.
    # Evidence: ~2k chars succeeded, ~20k chars failed. 5000 is a safe ceiling.
    MAX_VAPI_RESULT_CHARS = 5000

    # Appended to the query the inner chat agent answers. _prepare_vapi_result
    # truncates from the END, so an answer that builds toward its conclusion
    # loses precisely the part the rep needed. Asking for the conclusion first
    # means the cap can only ever cost supporting detail. Sent as part of the
    # message because that is the one channel guaranteed to reach the agent —
    # an `options` key would need plumbing through SQS and the redis bus.
    _VOICE_ANSWER_STYLE = (
        "\n\n[Answering for a VOICE call: lead with the direct answer in one or "
        "two sentences, then supporting detail. Plain prose, no tables or "
        "markdown, and do not use render_table: state the items in prose. If "
        "there is no data, say so plainly in the first sentence.]"
    )

    @staticmethod
    def _strip_markdown(text: str) -> str:
        """Remove markdown formatting that doesn't translate well to voice."""
        # Remove markdown tables: | col1 | col2 | and |---|---|
        text = re.sub(r"\|[-:]+\|[-:|\s]*", " ", text)  # header separators
        text = re.sub(r"\|", ", ", text)  # pipe chars to commas
        # Remove bold/italic markers
        text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)  # **bold**
        text = re.sub(r"\*([^*]+)\*", r"\1", text)  # *italic*
        text = re.sub(r"__([^_]+)__", r"\1", text)  # __bold__
        text = re.sub(r"_([^_]+)_", r"\1", text)  # _italic_
        # Remove markdown links: [text](url) -> text
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        # Remove markdown headers: ## Header -> Header
        text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
        # Clean up multiple spaces/commas
        text = re.sub(r",\s*,", ",", text)
        text = re.sub(r"\s{2,}", " ", text)
        return text.strip()

    @staticmethod
    def _prepare_vapi_result(final_response) -> str:
        """Sanitize the LLM response so VAPI can reliably consume it."""
        if not final_response:
            return "Execution Completed"

        if isinstance(final_response, list):
            text_parts = []
            for block in final_response:
                if isinstance(block, dict) and block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif isinstance(block, str):
                    text_parts.append(block)
            result = " ".join(text_parts) if text_parts else "Execution Completed"
        else:
            result = str(final_response)

        # Strip markdown formatting before truncation (tables inflate char count)
        result = GetAnalysisService._strip_markdown(result)

        if len(result) > GetAnalysisService.MAX_VAPI_RESULT_CHARS:
            logger.warning(
                f"Truncating get-analysis response from {len(result)} "
                f"to {GetAnalysisService.MAX_VAPI_RESULT_CHARS} chars for VAPI"
            )
            result = (
                result[: GetAnalysisService.MAX_VAPI_RESULT_CHARS]
                + " [Truncated for voice. Full results available in chat.]"
            )

        # VAPI requires single-line strings; newlines cause parsing errors
        result = result.replace("\n", " ").replace("\r", "")
        return result

    @staticmethod
    async def process_analysis(request, tenant_id: str):
        """Process analysis request from voice interaction (tenant_id for consistency with other handlers)."""
        start = time.monotonic()
        tool_call_id = None
        session_id = None

        try:
            # Handle both dict and object types
            if isinstance(request, dict):
                message_data = request.get("message", {})
                tool_call_list = message_data.get("toolCallList", [])
                assistant_data = message_data.get("assistant", {})
                metadata = assistant_data.get("metadata", {})
            else:
                message_data = request.message
                tool_call_list = message_data.toolCallList
                assistant_data = message_data.assistant
                metadata = assistant_data.metadata

            tool_call = tool_call_list[0]
            tool_call_id = (
                tool_call.get("id") if isinstance(tool_call, dict) else tool_call.id
            )

            function_data = (
                tool_call.get("function")
                if isinstance(tool_call, dict)
                else tool_call.function
            )
            arguments = (
                function_data.get("arguments")
                if isinstance(function_data, dict)
                else function_data.arguments
            )
            query = (
                arguments.get("query")
                if isinstance(arguments, dict)
                else arguments.get("query")
            )

            session_id = (
                metadata.get("sessionId")
                if isinstance(metadata, dict)
                else metadata.sessionId
            )
            user_id = (
                metadata.get("userId")
                if isinstance(metadata, dict)
                else metadata.userId
            )
            tam_user_id = (
                metadata.get("tamUserId")
                if isinstance(metadata, dict)
                else metadata.tamUserId
            )

            logger.info(
                f"[get-analysis] START session={session_id} tool_call={tool_call_id} "
                f"query_len={len(query) if query else 0}"
            )

            try:
                response: StreamingStatusResponse = await Chat().execute_streaming(
                    message=f"{query}{GetAnalysisService._VOICE_ANSWER_STYLE}",
                    user_id=user_id,
                    session_id=session_id,
                    session_type="voice",
                    user_role="user",
                    run_synchronously=True,
                    options={
                        "skip_generation_title": True,
                        "external_voice_tool_call_id": tool_call_id,
                    },
                    tam_user_id=tam_user_id,
                )
            except WorkflowRequestError as e:
                if e.status_code == 403:
                    return {
                        "results": [
                            {
                                "toolCallId": tool_call_id,
                                "result": "You don't have permission to provide tam user id",
                            }
                        ]
                    }
                raise

            elapsed = time.monotonic() - start
            final_response = response.final_response
            tool_calls = response.metadata.get("tool_calls", {})

            vapi_result = GetAnalysisService._prepare_vapi_result(final_response)

            logger.info(
                f"[get-analysis] DONE in {elapsed:.1f}s session={session_id} "
                f"tool_call={tool_call_id} result_len={len(vapi_result)}"
            )

            return {
                "results": [
                    {
                        "toolCallId": tool_call_id,
                        "result": vapi_result,
                        "metadata": {
                            "toolCalls": tool_calls,
                        },
                    }
                ]
            }

        except asyncio.CancelledError:
            elapsed = time.monotonic() - start
            logger.warning(
                f"[get-analysis] CANCELLED after {elapsed:.1f}s "
                f"session={session_id} tool_call={tool_call_id} "
                f"(VAPI likely closed the connection / ended the call)"
            )
            raise

        except Exception as e:
            elapsed = time.monotonic() - start
            logger.error(
                f"[get-analysis] FAILED after {elapsed:.1f}s "
                f"session={session_id} tool_call={tool_call_id}: {e}"
            )
            raise
