# Predefined categories from session_run_categorizer.py
REGULAR_CATEGORIES = [
    "HCP Pre-Call Planning & Briefs",
    "HCP Targeting, Prioritization & NBA",
    "Patient Volume & Treatment-Mix Analysis",
    "Prescription & Therapy Adoption Tracking",
    "Sales & Account & Territory Performance",
    "Approved Content & Materials Retrieval",
    "Persona-Based Messaging & Key Messages",
    "Account & Site Operational Data Requests",
    "System Help, Feedback & Conversational Meta-requests",
]

REGULAR_CATEGORY_DESCRIPTIONS = [
    "Requests to prepare for upcoming HCP interactions, such as 2-minute briefs, call plans, talking points and suggested questions to ask during visits.",
    "Requests to identify which HCPs, practices or accounts to prioritize (by geography, access, or alerts), including asks for next-best-action (NBA) or visit prioritization for the week.",
    "Questions about counts and composition of patients (e.g., number of lupus nephritis patients, infusion capability, advanced therapy vs standard treatment) at physician or site level.",
    "Inquiries about prescribing behavior and adoption of therapies (e.g., who has written GAZYVA or other drugs, early adoption potential, national/regional prescription trends).",
    "Requests for sales- and performance-focused analytics such as top accounts by volume, year-to-date sales, growth trends, and comparison across therapies or ecosystems.",
    "Requests to find PRC/approved materials and compliant assets to show during a call, or to ask which approved pieces are relevant to a given conversation or sequencing scenario.",
    "Asks to tailor messaging based on an HCP's clinical persona, preferences or likely receptivity—selecting key messages most likely to resonate with a specific clinician.",
    "Operational or data-maintenance requests about accounts/sites such as addresses, phone numbers, clinic hours, infusion capabilities, data-source updates, and call recording actions.",
    "System-level interaction, troubleshooting, feedback or casual chat such as checking availability, conversation flow feedback, simple acknowledgements, or test prompts.",
]

# MSL (Medical Science Liaison) pre-call themes — text/voice only.
# Used when the run's author persona resolves to 'msl'. Medical/scientific
# framing (not commercial). See helpers/prompts.get_msl_category_prompt.
MSL_CATEGORIES = [
    "Medical Pre-Visit Planning & Briefs",
    "KOL/HCP Prioritization (Medical)",
    "Approved Medical Content Retrieval",
    "Medical Response / Scientific Q&A Support",
    "Clinical Data & Publication Deep Dives",
    "Congress & Scientific Exchange Tracking",
    "Strategic Medical Priorities & Execution",
]

MSL_CATEGORY_DESCRIPTIONS = [
    "Requests to prepare for an upcoming medical visit or scientific engagement — pre-visit briefs, talking points, objection handling, and clinical questions to raise with a KOL or HCP.",
    "Requests to identify or prioritize which KOLs/HCPs to engage from a medical standpoint (scientific influence, unmet need, advocacy, trial involvement), rather than commercial targeting.",
    "Requests to locate approved medical/scientific materials — MSL-approved slide decks, publications, medical information letters, or compliant scientific assets to reference in an exchange.",
    "Requests for help answering an HCP's scientific or medical question — unsolicited-request handling, mechanism of action, safety, dosing, or evidence-based responses to clinical queries.",
    "Requests to dig into clinical data or literature — trial results, endpoints, subgroup analyses, publication summaries, or deep dives into the evidence base for a therapy or disease state.",
    "Requests related to congresses and scientific exchange — session/abstract tracking, which KOLs are presenting, congress prep, and follow-ups on scientific-exchange activity.",
    "Requests about medical strategy and its execution — territory/account medical plans, strategic imperatives, KOL engagement plans, and how to operationalize medical priorities.",
]

# TLL pre-call themes — text/voice only. Used when author persona is 'tll'.
TLL_CATEGORIES = [
    "HCP & Site Pre-Call Planning",
    "Account/Site Targeting & Prioritization",
    "Congress & Social Listening Insights",
    "Site-Level Sales Performance Tracking",
    "Publications & Clinical Trial Insights",
    "Pocket and profiling questions",
]

TLL_CATEGORY_DESCRIPTIONS = [
    "Requests to prepare for an upcoming HCP or site interaction — pre-call briefs, call plans, talking points, and suggested questions ahead of a site visit.",
    "Requests to identify or prioritize which accounts/sites to focus on (by geography, access, opportunity, or alerts), including site-level next-best-action and visit prioritization.",
    "Requests for congress activity and social-listening insights — who is active at congresses, emerging scientific/community sentiment, and signals surfaced from public conversation.",
    "Requests for site-level sales and performance analytics — volumes, growth trends, and account/site performance comparisons at the site level.",
    "Requests about publications and clinical-trial activity — recent papers, trial participation, and clinical-evidence insights tied to HCPs or sites.",
    "Pocket and profiling questions — building a profile of an HCP/account or 'what do we know about X' pocket-brief style lookups covering background, interests, and history.",
]

POSTCALL_CATEGORIES = [
    "Practice & Workflow Context",
    "Patient Opportunities",
    "Clinical Information Needs",
    "Resource & Support Needs",
    "Access & Reimbursement Issues",
    "Competitive Perspectives",
]

POSTCALL_CATEGORY_DESCRIPTIONS = [
    "Updates or insights the HCP shares about their practice operations — staff roles, referral patterns, patient flow, or logistical constraints.",
    "Signals about potential or upcoming patients — intent to evaluate, eligibility cues, treatment interest, or anticipated cases.",
    "Clinical questions or gaps the HCP expresses — dosing, safety, evidence review, administration logistics, or comparison to standards of care.",
    "Materials or support the HCP requests — patient resources, product info, enrollment guidance, or practical tools.",
    "Payer and access concerns voiced by the HCP — coverage, billing, buy-and-bill pain points, copay, or distribution challenges.",
    "Any comments about alternative therapies — experiences, comparisons, preferences, frustrations, or market sentiment.",
]
