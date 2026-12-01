import textwrap


def get_conversation_title_from_messages_prompt(
    conversation_turns: list,
    terminology: str = "",
) -> str:
    """Generate a prompt for creating conversation titles from the full conversation.

    Args:
        conversation_turns: List of formatted conversation turn strings.
        terminology: Optional tenant-specific terminology block injected before
            the conversation so the LLM maps field shorthand to proper names.
    """
    context = "\n".join(conversation_turns)
    terminology_block = f"\n{terminology}\n" if terminology else ""

    prompt_text = textwrap.dedent(
        """\
        Generate a concise, descriptive title (max 50 characters or 4 words (whichever is shorter)) for this conversation between an AI assistant and the session user.
        {terminology_block}
        <conversation>
        {context}
        </conversation>

        Good titles are:
        - "Dr. Smith Patient Support"
        - "Dr. Jones Post-Op Follow-up"
        - "Dr. Davis Prescription Volume"
        - "Today's schedule"

        Requirements:
        - If a doctor is mentioned in the conversation, the title MUST start with the Doctor's name in the format "Dr. [Name] [Context/Topic]"
        - If no doctor is mentioned, use a descriptive title without the doctor's name
        - This title will be used in the chat sidebar.
        - Maximum 50 characters or 4 words (whichever is shorter)
        - Focus on the main topic
        - Avoid generic words like "Analysis" - be specific about the context
        - No quotes or punctuation at the end
        - Professional and clear

        Title:"""
    ).format(context=context, terminology_block=terminology_block)

    return prompt_text
