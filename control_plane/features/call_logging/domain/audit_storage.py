"""Where this feature's CRM audit artifacts live, as a storage-browser scope.

Copied from the ``crm-audit`` entry of ``libs/aws/s3_browser.py``'s ``SCOPES``:
the CRM side names the location (its integrations bucket and the
``post-call-crm-logging/`` prefix it writes under); the admin storage browser
lists it and CRM Overview links rows into it.
"""

from control_plane.connectors.storage.s3_browse import StorageScope

CRM_AUDIT_SCOPE = StorageScope(
    name="crm-audit",
    bucket_env="AWS_S3_INTEGRATIONS_BUCKET",
    base_prefix="post-call-crm-logging/",
    bucket=lambda settings: settings.crm.integrations_bucket,
)
