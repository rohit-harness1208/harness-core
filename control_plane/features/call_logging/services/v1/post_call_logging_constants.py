"""Copied from ``integrations/services/post_call_export/helpers/post_call_logging_
constants.py``. Changes: imports point at this feature's v1 copies and
``connectors.crm.crm.v1``; nothing else changed.
"""

from control_plane.features.call_logging.services.v1.crm_post_call import (
    CallChannel,
    CallStatus,
)

GAZYVA_DEFAULT_TOPICS = [
    {
        "label": "IMM: Attitudes toward early use of advanced therapy in LN",
        "value": "IMM: Attitudes toward early use of advanced therapy in LN",
        "brand": "Gazyva",
    },
    {
        "label": "IMM: Competitor prescribing habits / beliefs",
        "value": "IMM: Competitor prescribing habits / beliefs",
        "brand": "Gazyva",
    },
    {
        "label": "IMM: Gazyva access and dosing/administration preparedness",
        "value": "IMM: Gazyva access and dosing/administration preparedness",
        "brand": "Gazyva",
    },
    {
        "label": "IMM: Gazyva LN patient types",
        "value": "IMM: Gazyva LN patient types",
        "brand": "Gazyva",
    },
    {
        "label": "IMM: Primary barriers for Gazyva LN",
        "value": "IMM: Primary barriers for Gazyva LN",
        "brand": "Gazyva",
    },
    {
        "label": "IMM: Primary drivers for Gazyva LN",
        "value": "IMM: Primary drivers for Gazyva LN",
        "brand": "Gazyva",
    },
    {"label": "Other", "value": "Other", "brand": "Gazyva"},
    {"label": "Other", "value": "Other", "brand": "Actemra"},
]


def _option(value: str, brand: str | None = None) -> dict:
    option = {"label": value, "value": value}
    if brand:
        option["brand"] = brand
    return option


def _options(values: list[str], brand: str | None = None) -> list[dict]:
    return [_option(value, brand=brand) for value in values]


MSL_PRODUCT_AND_DETAIL_PRODUCT_GROUP_MAPPING = [
    {
        "product_id": "a005f000005YT9LAAW",
        "product_name": "No Product Discussed",
        "brand": "No Product Discussed",
        "detail_product_group_id": "a005f000005YTF3AAO",
        "detail_product_group_name": "General",
    },
    {
        "product_id": "a005f000005YT6GAAW",
        "product_name": "Other",
        "brand": "Other",
        "detail_product_group_id": "a005f000005YTF3AAO",
        "detail_product_group_name": "General",
    },
    {
        "product_id": "a005f000005YT6ZAAW",
        "product_name": "Actemra (tocilizumab)",
        "brand": "Actemra (tocilizumab)",
        "detail_product_group_id": "a005f000005YT7qAAG",
        "detail_product_group_name": "Immunology",
    },
    {
        "product_id": "a005f000005YT6MAAW",
        "product_name": "Gazyva (obinutuzumab)",
        "brand": "Gazyva (obinutuzumab)",
        "detail_product_group_id": "a005f000005YT7qAAG",
        "detail_product_group_name": "Immunology",
    },
    {
        "product_id": "a005f000008qZ7OAAU",
        "product_name": "Lunsumio (mosunetuzumab)",
        "brand": "Lunsumio (mosunetuzumab)",
        "detail_product_group_id": "a005f000005YT7qAAG",
        "detail_product_group_name": "Immunology",
    },
    {
        "product_id": "a00Pq00000LTZBDIA5",
        "product_name": "P-CD19CD20-ALLO1 (CAR-T)",
        "brand": "P-CD19CD20-ALLO1 (CAR-T)",
        "detail_product_group_id": "a005f000005YT7qAAG",
        "detail_product_group_name": "Immunology",
    },
    {
        "product_id": "a00Pq00000ImJAsIAN",
        "product_name": "PiaSky (crovalimab)",
        "brand": "PiaSky (crovalimab)",
        "detail_product_group_id": "a005f000005YT7qAAG",
        "detail_product_group_name": "Immunology",
    },
    {
        "product_id": "a005f000005YT6HAAW",
        "product_name": "Rituxan (rituximab)",
        "brand": "Rituxan (rituximab)",
        "detail_product_group_id": "a005f000005YT7qAAG",
        "detail_product_group_name": "Immunology",
    },
    {
        "product_id": "a005f00000F6LSZAA3",
        "product_name": "Sefaxersen (RG6299)",
        "brand": "Sefaxersen (RG6299)",
        "detail_product_group_id": "a005f000005YT7qAAG",
        "detail_product_group_name": "Immunology",
    },
    {
        "product_id": "a005f00000F1AWmAAN",
        "product_name": "cevostamab (FcRH5 x CD3) (RG6160)",
        "brand": "cevostamab (FcRH5 x CD3) (RG6160)",
        "detail_product_group_id": "a005f000005YT7qAAG",
        "detail_product_group_name": "Immunology",
    },
]

MSL_INDICATIONS_BY_PRODUCT = {
    "Gazyva (obinutuzumab)": _options(
        [
            "Childhood INS",
            "Lupus Nephritis",
            "None",
            "Other",
            "Primary MN",
            "Systemic Lupus (SLE)",
        ],
        brand="Gazyva (obinutuzumab)",
    ),
    "Actemra (tocilizumab)": _options(
        [
            "Covid-19",
            "Covid-19 pneumonia",
            "Cytokine Release Syndrome",
            "Giant Cell Arteritis",
            "None",
            "Other",
            "Rheumatoid Arthritis",
            "Systemic Juvenile Idiopathic Arthritis",
            "Systemic Scleroderma",
            "Systemic sclerosis-interstitial lung diesease",
        ],
        brand="Actemra (tocilizumab)",
    ),
    "Lunsumio (mosunetuzumab)": _options(
        ["None", "Other", "Systemic Lupus (SLE)"],
        brand="Lunsumio (mosunetuzumab)",
    ),
    "P-CD19CD20-ALLO1 (CAR-T)": _options(
        [
            "Multiple Sclerosis",
            "Neuromyelitis Optica",
            "None",
            "Other",
            "Primary Progressive Multiple Sclerosis",
            "Relapsing Multiple Sclerosis",
            "Systemic Lupus (SLE)",
        ],
        brand="P-CD19CD20-ALLO1 (CAR-T)",
    ),
    "PiaSky (crovalimab)": _options(
        [
            "atypical Hemolytic-Uremic Sydrome (aHUS)",
            "Guillan-Barre Syndrome",
            "Lupus Nephritis",
            "None",
            "Other",
            "Paroxysmal Nocturnal Hemoglobinuria",
            "Sickle Cell Disease",
        ],
        brand="PiaSky (crovalimab)",
    ),
    "Rituxan (rituximab)": _options(
        [
            "CLL",
            "Covid-19",
            "Granulomatosis with Polyangiitis",
            "None",
            "Non Hodgkin Lymphoma",
            "Other",
            "Rheumatoid Arthritis",
        ],
        brand="Rituxan (rituximab)",
    ),
    "Sefaxersen (RG6299)": _options(
        ["IgA nephropathy", "None", "Other"],
        brand="Sefaxersen (RG6299)",
    ),
    "cevostamab (FcRH5 x CD3) (RG6160)": _options(
        ["None", "Other", "Systemic Lupus (SLE)"],
        brand="cevostamab (FcRH5 x CD3) (RG6160)",
    ),
    "No Product Discussed": _options(
        [
            "1L DLBCL",
            "1st Line PD-L1 High Non Small Cell Lung Cancer",
            "Actemra - Systemic sclerosis-interstitial lung disease",
            "Acute Ischemic  Stroke",
            "Acute Massive Pulmonary Embolism",
            "Acute Myocardial Ifraction",
            "Adjuvant HCC",
            "Adjuvant HER2 Positive Breast Cancer",
            "ALK Positive Non-Small Cell Lung Cancer",
            "Allergic Asthma",
            "Alzheimers disease",
            "AML",
            "Asthma",
            "atypical Hemolytic-Uremic Sydrome (aHUS)",
            "Basal Cell Carcinoma",
            "Breast Cancer",
            "Central Venous Catheter Occlusion",
            "Cervical Cancer",
            "Chronic Cough",
            "Chronic Idiopathic Urticaria",
            "Chronic Kidney Disease",
            "Chronic Myelomonocytic Leukemia",
            "Chronic Spontaneous Urticaria",
            "CLL",
            "Colorectal Cancer",
            "COPD",
            "Covid-19",
            "Covid-19 pneumonia",
            "Crohns Disease",
            "Cystic Fibrosis",
            "Cytokine Release Syndrome",
            "Degenerative Myopia",
            "Diabetic Macular Edema",
            "Diabetic Retinopathy",
            "Diffuse Large B Cell (DLBCL)",
            "DLBCL",
            "DLBCL 1L",
            "Early non small cell lung cancer",
            "Early Stage ALK Mutation Positive Non-Small Cell Lung Cancer",
            "Early stage hormone receptor expression positive breast cancer",
            "Esophageal Cancer",
            "FL",
            "FL 3L+",
            "Follicular Lymphoma (FL)",
            "Food Allergy",
            "Gastric Cancer",
            "Geographic Atrophy (GA)",
            "Gaint Cell Arteritis",
            "Glioblastoma",
            "Graft Versus Host Disease",
            "Granulomatosis with Polyangiitis",
            "Growth Hormone Deficiency",
            "Guillan-Barre Syndrome",
            "Head and Neck Cancer",
            "Heart Transplant Rejection",
            "Hemophilia A",
            "Hepatocellular Carcinoma",
            "HER2 Positive Breast Cancer",
            "HER2 Positive Solid Cancer",
            "Hypertension",
            "Idiopathic Pulmonary Fibrosis",
            "Idiopathic Short Stature",
            "IgA nephropathy",
            "Inflammatory Bowel Disease",
            "Influenza Virus Infection",
            "Intermediate HCC",
            "Interstitial Lung Disease",
            "Kidney Transplant Rejection",
            "Liver Transplant Rejection",
            "Lung Cancer",
            "Lupus Nephritis",
            "Macular Degeneration",
            "Macular Edema",
            "Mantle Cell (MCL)",
            "Mantle Cell Lymphoma (MCL)",
            "MCL",
            "MDS",
            "Melanoma",
            "Membranous Glomerulonephritis",
            "Metastatic ALK Positive Non- Small Cell Lung Cancer",
            "Metastatic Her2 Positive Breast Cancer",
            "Metastatic HR Positive Breast Cancer",
            "Metastatic Melanoma",
            "Metastatic Triple Negative Breast Cancer",
            "MM",
            "Multiple Sclerosis",
            "nAMD",
            "Nasal Polyp",
            "Neoadjuvant HCC",
            "Neuromyelitis Optica",
            "None",
            "Non Hodgkin Lymphoma",
            "Non Hodgkins Lymphoma",
            "Non-Small Cell Lung Cancer",
            "Not Applicable",
            "Other",
            "Ovarian Cancer",
            "Pancreatic Cancer",
            "Paroxysmal Nocturnal Hemoglobinuria",
            "PDAC (Pancreatic Ductal Adenocarcinoma)",
            "Pediatric Nephrotic Syndrome",
            "Pemphigus Vulgaris",
            "Polyarticular Juvenile Idiopathic Arthritis",
            "Polyostotic Sclerosing Histiocytosis",
            "Post Influenza Virus Exposure Prophylaxis",
            "Primary Membranous Nephropathy",
            "Primary Progressive  Multiple Sclerosis",
            "Progressive Multiple Sclerosis",
            "Prostate Cancer",
            "R/R Diffuse Large B Cell Lymphoma",
            "R/R multiple Myeloma",
            "Relapsed Refractory Multiple Myeloma",
            "Relapsing Multiple Sclerosis",
            "Relapsing Remitting Multiple Sclerosis",
            "Renal Cell Carcinoma",
            "RET + mNSCLC",
            "Retinal Vein Occlusion",
            "Rheumatoid Arthritis",
            "ROS1 Positive Non-Small Cell Lung Cancer",
            "Sickle Cell Disease",
            "Small Cell Lung Cancer",
            "Solid tumors",
            "Spinal Muscular Atrophy",
            "Systemic Juvenile Idiopathic Arthritis",
            "Systemic Lupus Erythematosus",
            "Systemic Scleroderma",
            "Systemic sclerosis-interstitial lung disease",
            "Thyroid Cancer",
            "Thyroid Eye Disease (TED)",
            "Tumor agnostic biomarker positive cancer",
            "Turner Syndrome",
            "UIcerative Colitis",
            "Unresectable HCC",
            "Urothelial Cancer",
            "Urothelial Cell Carcinoma",
            "Uveitic Macular Edema",
            "Vasculitis",
        ],
        brand="No Product Discussed",
    ),
    "Other": _options(["None", "Other"], brand="Other"),
}

MSL_MEDICAL_DISCUSSION_TOPIC_OPTIONS = _options(
    [
        "Amplify",
        "Clinical Trial (IIS)",
        "Clinical Trial (Sponsored)",
        "Compassionate Use/EAP",
        "Congress Data",
        "Disease Area",
        "Dosage/Administration",
        "Drug Interaction",
        "Efficacy",
        "Health Economics & Real World Evidence",
        "Health Equity / Inclusive Research",
        "Introduction",
        "Other",
        "Payer & Policy Changes",
        "Pre-Approval Communications",
        "Profiling",
        "Safety",
        "Stability/Storage/Reconstitution/Quality",
        "Testing / Biomarker",
        "USDS Request Follow-up (LRN reqd)",
    ]
)

MSL_MEDICAL_DISCUSSION_TOPIC_OPTIONS_BY_PRODUCT = [
    _option(topic["value"], brand=product["brand"])
    for product in MSL_PRODUCT_AND_DETAIL_PRODUCT_GROUP_MAPPING
    for topic in MSL_MEDICAL_DISCUSSION_TOPIC_OPTIONS
]

CRM_MODE_OF_INTERACTIONS = [
    {
        "label": "In-person",
        "value": "In-person",
        "crm_value": CallChannel.FACE_TO_FACE,
    },
    {
        "label": "Video Call",
        "value": "Video-Call",
        "crm_value": CallChannel.VIDEO,
    },
    {
        "label": "Phone Call",
        "value": "Phone-Call",
        "crm_value": CallChannel.PHONE,
    },
    {
        "label": "Email",
        "value": "Email",
        "crm_value": CallChannel.EMAIL,
    },
    {
        "label": "Message",
        "value": "Message",
        "crm_value": CallChannel.MESSAGE,
    },
    {
        "label": "Other",
        "value": "Other",
        "crm_value": CallChannel.OTHER,
    },
]

MSL_CRM_MODE_OF_INTERACTIONS = [
    option
    for option in CRM_MODE_OF_INTERACTIONS
    if option["crm_value"] != CallChannel.OTHER
]

CRM_STATUS_OPTIONS = _options([CallStatus.PLANNED, CallStatus.SAVED])
CRM_DURATION_OPTIONS = _options(["15", "30", "45", "60", "90", "120"])

RECORD_TYPE_MAPPING = {
    "Genentech Commercial Profile": {
        "call_record_type_id": "0125f000000iFIGAA2",
        "call_discussion_record_type_id": "0125f000000iFI6AAM",
    },
    "Genentech Commercial Profile Sample": {
        "call_record_type_id": "0125f000000HSEdAAO",
        "call_discussion_record_type_id": "0125f000000HSESAA4",
    },
}

PRODUCT_AND_DETAIL_PRODUCT_GROUP_MAPPING = [
    # Actemra Products
    {
        "product_id": "a005f000005YT77AAG",
        "product_name": "Actemra",
        "brand": "Actemra",
        "detail_product_group_id": "a005f000005YTF3AAO",
        "detail_product_group_name": "General",
    },
    # {
    #     "product_id": "a005f000005YT5xAAG",
    #     "product_name": "Actemra - Covid-19",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT7BAAW",
    #     "detail_product_group_name": "Infectious Disease",
    # },
    # {
    #     "product_id": "a005f000005YT9zAAG",
    #     "product_name": "Actemra - Cytokine Release Syndrome",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT7qAAG",
    #     "detail_product_group_name": "Immunology",
    # },
    # {
    #     "product_id": "a005f000005YT5mAAG",
    #     "product_name": "Actemra - Giant Cell Arteritis",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT6uAAG",
    #     "detail_product_group_name": "Inflammatory Disease",
    # },
    # {
    #     "product_id": "a005f000005YT9oAAG",
    #     "product_name": "Actemra - Polyarticular Juvenile Idiopathic Arthritis",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT6uAAG",
    #     "detail_product_group_name": "Inflammatory Disease",
    # },
    # Commented this
    # {
    #     "product_id": "a005f000005YT53AAG",
    #     "product_name": "Actemra - Rheumatoid Arthritis",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT6uAAG",
    #     "detail_product_group_name": "Inflammatory Disease",
    # },
    # {
    #     "product_id": "a005f000005YT54AAG",
    #     "product_name": "Actemra - Systemic Juvenile Idiopathic Arthritis",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT6uAAG",
    #     "detail_product_group_name": "Inflammatory Disease",
    # },
    # {
    #     "product_id": "a005f000005YT9xAAG",
    #     "product_name": "Actemra - Systemic sclerosis-interstitial lung disease",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT6aAAG",
    #     "detail_product_group_name": "Respiratory Disease",
    # },
    # {
    #     "product_id": "a005f000005YT6ZAAW",
    #     "product_name": "Actemra (tocilizumab)",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT8zAAG",
    #     "detail_product_group_name": "Cytokine Release Syndrome",
    # },
    # {
    #     "product_id": "a005f000005YT6ZAAW",
    #     "product_name": "Actemra (tocilizumab)",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT8CAAW",
    #     "detail_product_group_name": "Systemic Juvenile Idiopathic Arthritis",
    # },
    # {
    #     "product_id": "a005f000005YT6ZAAW",
    #     "product_name": "Actemra (tocilizumab)",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT82AAG",
    #     "detail_product_group_name": "Systemic sclerosis-interstitial lung disease",
    # },
    # {
    #     "product_id": "a005f000005YT6ZAAW",
    #     "product_name": "Actemra (tocilizumab)",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT7qAAG",
    #     "detail_product_group_name": "Immunology",
    # },
    # {
    #     "product_id": "a005f000005YT6ZAAW",
    #     "product_name": "Actemra (tocilizumab)",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT8iAAG",
    #     "detail_product_group_name": "Giant Cell Arteritis",
    # },
    # {
    #     "product_id": "a005f000005YT6ZAAW",
    #     "product_name": "Actemra (tocilizumab)",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT8oAAG",
    #     "detail_product_group_name": "Covid-19",
    # },
    # {
    #     "product_id": "a005f000005YT6ZAAW",
    #     "product_name": "Actemra (tocilizumab)",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT84AAG",
    #     "detail_product_group_name": "Systemic Scleroderma",
    # },
    # {
    #     "product_id": "a005f000005YT6ZAAW",
    #     "product_name": "Actemra (tocilizumab)",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT8kAAG",
    #     "detail_product_group_name": "Rheumatoid Arthritis",
    # },
    # {
    #     "product_id": "a005f000005YT6ZAAW",
    #     "product_name": "Actemra (tocilizumab)",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT8MAAW",
    #     "detail_product_group_name": "Covid-19 pneumonia",
    # },
    # {
    #     "product_id": "a005f000005YT6ZAAW",
    #     "product_name": "Actemra (tocilizumab)",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT8LAAW",
    #     "detail_product_group_name": "None",
    # },
    # {
    #     "product_id": "a005f000005YT6ZAAW",
    #     "product_name": "Actemra (tocilizumab)",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT87AAG",
    #     "detail_product_group_name": "Other",
    # },
    # {
    #     "product_id": "a005f000005YT6ZAAW",
    #     "product_name": "Actemra (tocilizumab)",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT8vAAG",
    #     "detail_product_group_name": "Allergic Asthma",
    # },
    # {
    #     "product_id": "a005f000005YT6ZAAW",
    #     "product_name": "Actemra (tocilizumab)",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT95AAG",
    #     "detail_product_group_name": "Alzheimers Disease",
    # },
    # {
    #     "product_id": "a005f000005YT6ZAAW",
    #     "product_name": "Actemra (tocilizumab)",
    #     "brand": "Actemra",
    #     "detail_product_group_id": "a005f000005YT6fAAG",
    #     "detail_product_group_name": "Oncology",
    # },
    # Gazyva Products
    # {
    #     "product_id": "a005f000005YT7JAAW",
    #     "product_name": "Gazyva",
    #     "brand": "Gazyva",
    #     "detail_product_group_id": "a005f000005YTF3AAO",
    #     "detail_product_group_name": "General",
    # },
    # {
    #     "product_id": "a005f000005YT5NAAW",
    #     "product_name": "Gazyva - Chronic Lymphocytic Leukemia",
    #     "brand": "Gazyva",
    #     "detail_product_group_id": "a005f000005YT6fAAG",
    #     "detail_product_group_name": "Oncology",
    # },
    # {
    #     "product_id": "a005f000005YT60AAG",
    #     "product_name": "Gazyva - Follicular Lymphoma",
    #     "brand": "Gazyva",
    #     "detail_product_group_id": "a005f000005YT6fAAG",
    #     "detail_product_group_name": "Oncology",
    # },
    {
        "product_id": "a00Pq00000jm2ooIAA",
        "product_name": "Gazyva - Lupus Nephritis",
        "brand": "Gazyva",
        "detail_product_group_id": "a005f000005YT7qAAG",
        "detail_product_group_name": "Immunology",
    },
    # {
    #     "product_id": "a005f000005YT6MAAW",
    #     "product_name": "Gazyva (obinutuzumab)",
    #     "brand": "Gazyva",
    #     "detail_product_group_id": "a005f000005YT6fAAG",
    #     "detail_product_group_name": "Oncology",
    # },
    # {
    #     "product_id": "a005f000005YT6MAAW",
    #     "product_name": "Gazyva (obinutuzumab)",
    #     "brand": "Gazyva",
    #     "detail_product_group_id": "a005f000005YT8fAAG",
    #     "detail_product_group_name": "DLBCL",
    # },
    # {
    #     "product_id": "a005f000005YT6MAAW",
    #     "product_name": "Gazyva (obinutuzumab)",
    #     "brand": "Gazyva",
    #     "detail_product_group_id": "a005f000005YT8VAAW",
    #     "detail_product_group_name": "CLL",
    # },
    # {
    #     "product_id": "a005f000005YT6MAAW",
    #     "product_name": "Gazyva (obinutuzumab)",
    #     "brand": "Gazyva",
    #     "detail_product_group_id": "a005f000005YT8HAAW",
    #     "detail_product_group_name": "FL",
    # },
    # {
    #     "product_id": "a005f000005YT6MAAW",
    #     "product_name": "Gazyva (obinutuzumab)",
    #     "brand": "Gazyva",
    #     "detail_product_group_id": "a005f000005YT8sAAG",
    #     "detail_product_group_name": "Non Hodgkin Lymphoma",
    # },
    # {
    #     "product_id": "a005f000005YT6MAAW",
    #     "product_name": "Gazyva (obinutuzumab)",
    #     "brand": "Gazyva",
    #     "detail_product_group_id": "a005f000005YT87AAG",
    #     "detail_product_group_name": "Other",
    # },
    # {
    #     "product_id": "a005f000005YT6MAAW",
    #     "product_name": "Gazyva (obinutuzumab)",
    #     "brand": "Gazyva",
    #     "detail_product_group_id": "a005f000005YT8LAAW",
    #     "detail_product_group_name": "None",
    # },
    # {
    #     "product_id": "a005f000005YT6MAAW",
    #     "product_name": "Gazyva (obinutuzumab)",
    #     "brand": "Gazyva",
    #     "detail_product_group_id": "a005f000005YT8jAAG",
    #     "detail_product_group_name": "Lupus Nephritis",
    # },
    # {
    #     "product_id": "a005f000005YT6MAAW",
    #     "product_name": "Gazyva (obinutuzumab)",
    #     "brand": "Gazyva",
    #     "detail_product_group_id": "a005f000005YT7qAAG",
    #     "detail_product_group_name": "Immunology",
    # },
]

MSL_POST_CALL_SCHEMA_CONFIG = {
    "mode_of_interactions": MSL_CRM_MODE_OF_INTERACTIONS,
    "product_discussion": {
        "products": MSL_PRODUCT_AND_DETAIL_PRODUCT_GROUP_MAPPING,
        "indications_by_product": MSL_INDICATIONS_BY_PRODUCT,
        "medical_discussion_topic_options": MSL_MEDICAL_DISCUSSION_TOPIC_OPTIONS,
    },
    "indications_by_product": MSL_INDICATIONS_BY_PRODUCT,
    "medical_discussion_topic_options": MSL_MEDICAL_DISCUSSION_TOPIC_OPTIONS,
    "primary_interaction_purposes": _options(["Proactive"]),
    "call_types": _options(["Detail Only"]),
    "statuses": CRM_STATUS_OPTIONS,
    "durations": CRM_DURATION_OPTIONS,
    "reportable_options": _options(["Yes", "No"]),
}

TAM_POST_CALL_SCHEMA_CONFIG = {
    "mode_of_interactions": CRM_MODE_OF_INTERACTIONS,
    "product_discussion": {
        "products": PRODUCT_AND_DETAIL_PRODUCT_GROUP_MAPPING,
        "topics": GAZYVA_DEFAULT_TOPICS,
    },
}


def get_post_call_schema_config(persona: str | None = None) -> dict:
    """Return static CRM schema values for a field persona."""
    if persona and persona.strip().lower() == "msl":
        return MSL_POST_CALL_SCHEMA_CONFIG
    return TAM_POST_CALL_SCHEMA_CONFIG
