from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

AllowedBrand = Literal["actemra", "gazyva"]


class HcpInfo(BaseModel):
    """Information about a healthcare professional mentioned in the conversation."""

    hcp_mdm_id: Optional[str] = Field(
        default=None,
        description="The MDM ID of the HCP (from tool lookup or 'Not found' if not in system)",
    )
    hcp_name: str = Field(
        description="The full name of the healthcare professional (physician)"
    )
    hcp_site_id: Optional[str] = Field(
        default=None,
        description="Healthcare professional site ID (from tool lookup if available)",
    )
    hcp_corp_id: Optional[str] = Field(
        default=None,
        description="Healthcare professional corp ID (from tool lookup if available)",
    )
    hcp_specialty: Optional[str] = Field(
        default=None, description="The specialty of the healthcare professional"
    )


class ConversationSummary(BaseModel):
    summary: str = Field(description="The summary of the conversation")
    actionable_items: Optional[list[str]] = Field(
        default=None,
        description="A list of actionable items extracted from the conversation (null if no follow-up tasks were discussed)",
    )
    hcps: list[HcpInfo] = Field(
        default_factory=list,
        description="List of healthcare professionals (physicians) that the TAM actually met with during the meeting. Only include HCPs that the TAM confirmed they met with directly. Do NOT include HCPs that were only returned by the tool lookup but were not confirmed as the meeting participant(s).",
    )
    meeting_format: Optional[Literal["Virtual", "In-person"]] = Field(
        description="The format of the meeting"
    )
    meeting_location: Optional[str] = Field(description="The location of the meeting")
    meeting_date: Optional[str] = Field(
        description="The date when the meeting actually occurred as mentioned by the TAM, in YYYY-MM-DD format. Use today's date only when the TAM explicitly said the meeting was today; do not default to the note-capture date."
    )
    meeting_time: str = Field(
        description="The start time of the meeting in HH:MM AM/PM format"
    )
    meeting_duration_minutes: Optional[Literal[15, 30, 45, 60, 90, 120]] = Field(
        description="The duration of the meeting in minutes. Must be one of: 15, 30, 45, 60, 90, or 120 minutes. Round to the nearest allowed value if the exact duration doesn't match."
    )
    pii_flag: bool = Field(description="Whether the patient PHI/PII was mentioned")
    ae_flag: bool = Field(description="Whether the adverse event was mentioned")
    pc_flag: bool = Field(description="Whether the product complaint was mentioned")
    off_label_flag: bool = Field(
        description="Whether the off-label discussion was mentioned"
    )
    confidential_competitor_information_flag: bool = Field(
        description="Whether the confidential competitor information was mentioned"
    )
    phrases_to_redact: list[str] = Field(
        description="List of exact phrases/text snippets from the transcript that contain sensitive information and should be redacted"
    )
    mode_of_interaction: Optional[
        Literal["In-person", "Video-Call", "Phone-Call", "Email", "Message", "Other"]
    ] = Field(description="The mode of interaction for the conversation")
    brands: list[AllowedBrand] = Field(
        default_factory=list,
        description="List of pharmaceutical brands/products discussed during the call (e.g., ['gazyva', 'actemra']). Use lowercase for all brand names.",
    )


def get_conversation_summary_prompt(conversation_events: list, name_of_rep) -> str:
    """Generate a prompt for creating conversation summaries from LangChain messages."""
    import json

    # Extract conversation content for summary
    conversation_text = []
    tool_call_results = []

    for event in conversation_events:
        if not isinstance(event, dict):
            continue

        message_type = event.get("type")
        data = event.get("data", {})
        content = data.get("content", "")

        if message_type == "human" and content:
            conversation_text.append(f"User: {content}")
        elif message_type == "ai" and content:
            # For AI messages, content is a list of content blocks
            if isinstance(content, list):
                text_parts = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text_parts.append(item.get("text", ""))
                if text_parts:
                    conversation_text.append(f"Assistant: {' '.join(text_parts)}")
            elif isinstance(content, str):
                conversation_text.append(f"Assistant: {content}")
        elif message_type == "tool" and content:
            # Extract tool call results for HCP info
            tool_name = data.get("name", "")
            if "hcp" in tool_name.lower():
                tool_call_results.append(f"Tool: {tool_name}\n{content}")

    # Join all conversation content
    full_conversation = "\n".join(conversation_text)

    # Include the original transcript structure for redaction
    original_transcript = json.dumps(conversation_events, indent=2)

    # Format tool call results section
    tool_results_section = ""
    if tool_call_results:
        tool_results_section = f"""

<tool_call_results>
{chr(10).join(tool_call_results)}
</tool_call_results>

**IMPORTANT INSTRUCTIONS FOR TOOL CALL RESULTS:**
- The tool call results above contain HCP (Healthcare Professional) information from database lookups
- The tool may return multiple HCPs, but you MUST only include HCPs that the TAM actually met with during the meeting
- Use the conversation context to identify which HCP(s) the TAM confirmed as meeting participants - look for explicit confirmations like "Yes, that's the one" or "That's correct" after the tool returns results
- Do not include HCPs that were returned by the tool but were not confirmed as the meeting participant(s)
- Use these results to populate the HCP metadata fields (hcp_mdm_id, hcp_site_id, hcp_corp_id, hcp_specialty) only for confirmed meeting participants
- You may use HCP name and site information from the tool call results in both the narrative summary and the metadata fields when they clearly correspond to the HCP the TAM met with
- Do not invent or guess HCP identity beyond what appears in the transcript or tool call results"""

    prompt = f"""Your task is to generate a comprehensive post-call note with metadata that can be used to log the call in the CRM system.

You will be given a transcript of an AI assistant talking to a pharma TAM (Therapeutic Area Manager) ({name_of_rep}) to log the call that happened between a TAM and a physician about GAZYVA (obinutuzumab) and the REGENCY phase III trial for lupus nephritis.

TODAYS DATE: {datetime.now().strftime("%Y-%m-%d")}

<transcript>
{full_conversation}
</transcript>

{tool_results_section}

## PRIMARY OBJECTIVE

Generate a comprehensive, compliant post-call note with metadata that can be used to log the call in the CRM system.

## CRITICAL RULE FOR SUMMARY WRITING

Write summaries based ONLY on what was discussed in the conversation. If limited content was discussed, write a brief summary of only that content. Never mention what was not discussed, what topics were absent, or what details were not captured. Do not add concluding sentences that summarize the scope or focus of the discussion.

## WRITING GUIDELINES

**Style Requirements:**
- Begin with a short first-person opening sentence that names only the HCP. Use one of:
  - "I met with Dr. [Name]."
  - "I spoke with Dr. [Name]."
  - "I had a virtual meeting with Dr. [Name]."
  - "I visited Dr. [Name]."
- Do NOT include practice name, city/state, date, or time in the opening sentence. Put meeting date, time, and location in the metadata fields only; keep the summary opening to "I met with Dr. [Name]." (or equivalent).
- **Date format in the call summary**: In the summary narrative (anywhere a date appears after the opening sentence), always write dates in "Month date, year" format (e.g., January 5, 2026, November 12, 2025). Do not use YYYY-MM-DD or numeric date formats in the summary text.
- After the opening sentence, write in flowing third-person narrative style focused on the physician's statements and actions
- Use direct action verbs ("Dr. [Name] expressed", "noted", "explained", "discussed") rather than "Dr. [Name] said"
- Vary sentence structure with pronouns (he/she) and gerund phrases ("explaining that", "noting that") for natural flow
- Avoid repetitive "Dr. [Name] said..." attribution - let the narrative flow naturally
- Always refer to the physician as "Dr. [Name]" (use last name if available, otherwise "physician")
- When describing your own actions or plans as the TAM, always use first person** ("I provided", "I plan to follow up", "I will send") - NEVER use third person ("The TAM planned", "The rep will", etc.)
- Keep tone neutral and compliant
- Only include information that was present in the transcript
- Account for potential spelling errors in transcript (make educated guesses)
- Do not wrap output in code fences - return markdown content directly
- Always ensure that all brand names (like GAZYVA, ACTEMRA), are capitalized wherever they appear in the summary. 

## Instructions for Output Generation

**summary** (str): 
- Write a single, comprehensive paragraph in narrative style capturing what was discussed in the meeting between the TAM and the physician.
- **LENGTH CONSTRAINT**: Keep the summary between 500-1200 characters. For brief interactions with limited content, summaries may be shorter (minimum 500 characters). For extensive discussions with multiple topics, do not exceed 1200 characters - prioritize the most important and clinically relevant points.
- Include all content that was actually discussed: TAM insights about the HCP, HCP's clinical insights and prescribing intent, unsolicited unapproved product or off-label use content, promotional claims, general competitor information (non-confidential), and all clinically relevant discussion points.
- Write in a narrative flow that groups related topics together naturally, as if recounting the conversation.
- Include specific details, examples, and anecdotes mentioned by the physician (e.g., specific patient cases, operational challenges, past experiences, concrete numbers/timeframes).
- Include the reasoning and context behind statements using connecting phrases like "because", "explaining that", "noting that", "due to", "citing".
- Focus exclusively on the content of the conversation - what was said, discussed, or shared.
- Write exclusively about the TAM-physician meeting, not the TAM-AI conversation. Exclude AI assistant questions (e.g., "Is this HCP on your target list?"), administrative queries, and any meta-discussion about the logging process.
- Use de-identified references for any patient information mentioned.
- Keep summaries concise and focused while capturing key discussion points. Eliminate unnecessary elaboration and repetitive phrasing. Prioritize substance and clinical relevance over exhaustive detail.
- Only write about topics that were actively part of the conversation. Do not reference, mention, or allude to topics that were absent from the discussion.

**SUMMARY EXAMPLES:**

Example 1 - Clinical Practice Challenges:
"I met with Dr. Martinez. Dr. Martinez expressed strong interest in using Gazyva for her Class III lupus nephritis patients, particularly those who have failed standard therapy. She noted that approximately 40% of her LN patients don't respond adequately to MMF and steroids alone, and she sees Gazyva as a critical option for this population. However, she raised concerns about infusion capacity at her outpatient clinic, explaining that they currently only have two infusion chairs and are already backlogged with oncology patients. She mentioned that scheduling conflicts could delay treatment initiation by 2-3 weeks. Dr. Martinez also discussed the prior authorization process, noting that her practice administrator had difficulty navigating the forms last week with a different biologic."

Example 2 - HCP Attitudes and Competitor Positioning:
"I had a virtual meeting with Dr. Johnson. Dr. Johnson shared his current treatment algorithm for lupus nephritis, explaining that he typically starts with MMF and corticosteroids, then moves to Benlysta if patients don't achieve adequate response within 6 months. He expressed hesitation about using Lupkynis due to concerns about nephrotoxicity in an already compromised kidney. When discussing Gazyva, he was particularly interested in the REGENCY trial data showing complete renal response rates. He mentioned that he has three patients currently on Benlysta who are showing partial response, and he's considering whether to switch them to Gazyva or continue current therapy. Dr. Johnson also noted that his hospital formulary committee meets quarterly, and the next meeting is in January, so he's working with pharmacy to prepare the case for adding Gazyva."

Example 3 - Patient Population and Prescribing Intent:
"I visited Dr. Patel. Dr. Patel indicated she plans to use Gazyva primarily for her younger lupus nephritis patients (under 50 years old) with Class IV disease who she considers at high risk for progression to ESRD. She explained that in her experience, these patients tend to have more aggressive disease and benefit from earlier intervention with advanced therapies. She was less certain about using Gazyva for Class III patients or those over 60, citing concerns about infection risk in older populations and wanting to see more real-world safety data. Dr. Patel also discussed a specific patient case - a 32-year-old woman with biopsy-proven Class IV LN who recently flared despite being on MMF for 8 months. She plans to discuss Gazyva with this patient at their next visit and mentioned she would appreciate having patient education materials available. I plan to follow up next week with approved patient brochures and dosing guides to support her upcoming patient conversation."

Example 4 - Competitor Evaluation and TAM Follow-up:
"I met with Dr. Smith. Dr. Smith expressed uncertainty about using Gazyva for lupus nephritis, noting he has been evaluating a competitor brand after being approached by another pharmaceutical company and feels the other drug might align better with his needs. He indicated plans to use prednisone as an immunosuppressant and is also considering belimumab. I plan to follow up with an approved Gazyva leave-behind to support his review and will address his questions through the materials in the follow-up."

**actionable_items** (list[str]): List of actionable items for the TAM to follow up on. Analyze the conversation and extract any clear follow-up tasks, commitments, or action items mentioned (e.g., "I will send materials", "follow up next week", "provide brochures", "schedule another meeting"). If no actionable follow-up tasks are discussed in the conversation, return an empty list. Do not invent action items that weren't mentioned or implied in the discussion.

**hcps** (list[HcpInfo]): List of healthcare professionals that the TAM actually met with during the meeting. 
  - Only include HCPs that the TAM confirmed they met with directly. Do NOT include HCPs that were only returned by the tool lookup but were not confirmed as meeting participants.
  - Use the conversation context to identify which HCP(s) were confirmed - look for explicit confirmations after the tool returns results (e.g., "Yes, that's the one", "That's correct", "That's him/her")
  - For each confirmed HCP:
    - Extract hcp_name from the conversation or confirmed tool call results
    - Extract hcp_mdm_id from tool call results for the confirmed HCP, otherwise set to None
    - Extract hcp_site_id from tool call results for the confirmed HCP, otherwise set to None
    - Extract hcp_corp_id from tool call results for the confirmed HCP, otherwise set to None
    - Extract hcp_specialty from tool call results for the confirmed HCP, otherwise set to None
  - If the tool returns multiple HCPs but only one was confirmed, only include the confirmed one
  - If multiple HCPs were confirmed as meeting participants, include all of them
  - If no HCP was explicitly confirmed, but the conversation clearly indicates which HCP was met with (e.g., by name matching or context), you may include that HCP

**meeting_format** (Literal["Virtual", "In-person"]): The format of the meeting.

**meeting_location** (str): The location of the meeting. If in-person, specify location/site. Otherwise indicate "N/A" or "Virtual".

**meeting_date** (str): The date when the meeting actually occurred (the visit or call with the physician), in YYYY-MM-DD format. Infer from the conversation (e.g. "yesterday", "last Tuesday", or a specific date the TAM gave). Use today's date only when the TAM explicitly said the meeting was today. Do not default to today's date when the meeting date is unclear or unspecified—the goal is the date the meeting happened, not the date the notes were captured.

**meeting_time** (str): The start time of the meeting in HH:MM AM/PM format. Extract from conversation or indicate "Not specified".

**meeting_duration_minutes** (Optional[Literal[15, 30, 45, 60, 90, 120]]): The duration of the meeting in minutes. Must be one of the following values: 15, 30, 45, 60, 90, or 120 minutes. Extract from conversation and round to the nearest allowed value if the exact duration doesn't match (e.g., 20 minutes → 15, 25 minutes → 30, 50 minutes → 45, 75 minutes → 60, 100 minutes → 90, 150 minutes → 120). Set to null if not specified.

**pii_flag** (bool): Automatically detect if patient personally identifiable information (PII) or protected health information (PHI) was mentioned from transcript.

**ae_flag** (bool): Set to true only if a clinician (doctor/NP/PA) states that they have personally observed an adverse event in their own patient(s) receiving GAZYVA. Do not set true for hypothetical risks, label overviews, literature, anecdotes about other sites, or AEs unrelated to GAZYVA.

**pc_flag** (bool): Automatically detect if product complaints (quality, performance issues, etc.) were mentioned from transcript.

**off_label_flag** (bool): Automatically detect if off-label or unapproved product use discussions were mentioned from transcript. Include any unsolicited unapproved product or off-label use content that was discussed in the summary narrative.

**confidential_competitor_information_flag** (bool): Automatically detect if pricing and contracting confidential competitive information was mentioned from transcript.

**phrases_to_redact** (list[str]): List of exact phrases or text snippets from the transcript that contain sensitive information and should be redacted.

**mode_of_interaction** (Optional[Literal["In-person", "Video-Call", "Phone-Call", "Email", "Message", "Other"]]): The mode of interaction for the conversation.

**brands** (list[str]): List of pharmaceutical brands/products that were discussed during the call. Extract all brand names mentioned in the conversation between the TAM and physician. Use lowercase for all brand names. Only include brands that were actually discussed, not just mentioned in passing or as part of standard background information.
    
WHAT TO REDACT:
- Patient personally identifiable information (names, ages, addresses, phone numbers, etc.)
- Adverse events ONLY when specifically connected to GAZYVA (patient symptoms, reactions, side effects caused by GAZYVA treatment)
- Product complaint details (quality or performance issues with GAZYVA)
- Pricing and contracting confidential competitive information

CRITICAL DISTINCTION FOR ADVERSE EVENTS:
- REDACT: "nausea after starting GAZYVA" ✓ (GAZYVA-specific)
- DO NOT REDACT: "lupus symptoms like joint pain and fatigue" ✗ (disease symptoms, not GAZYVA side effects)
- REDACT: "patient had headaches from GAZYVA infusion" ✓ (GAZYVA-specific)
- DO NOT REDACT: "patients with lupus often experience fatigue" ✗ (general disease discussion)

EXAMPLES TO REDACT:
- "John Smith" (patient name)
- "nausea after starting GAZYVA" (GAZYVA adverse event)
- "patient experienced fatigue on GAZYVA" (GAZYVA adverse event)
- "infusion reaction during GAZYVA dose" (GAZYVA adverse event)
- "20% discount" (competitive pricing)
- "GAZYVA vials were contaminated" (product complaint)

DO NOT REDACT:
- Any symptoms attributed to the underlying disease condition (lupus, lupus nephritis)
- General side effect discussions not specifically linked to GAZYVA
- Broad treatment category concerns (e.g., "biologics can cause..." vs "GAZYVA caused...")
- Disease pathology and natural progression discussions
- General medical concerns or questions about treatment classes
- Symptoms described as part of the patient's baseline condition
"""

    return prompt
