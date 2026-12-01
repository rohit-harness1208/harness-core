"""Feature access management: per-tenant flags decided by groups + rules.

``rules`` (schema + validation), ``evaluator`` (pure decision),
``access`` (load + evaluate for a signed-in user, ``require_feature``).
Tables: ``feature_access_features`` / ``feature_access_user_groups``; audit in
``user_management_audit_trail``. Independent of ``libs.feature_flagging``
(tenant_settings / PostHog), which this does not read or change.
"""
