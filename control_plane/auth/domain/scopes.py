"""
Scope definitions organized by functional areas.

Copied from ``libs.acls.scopes_store`` and ``libs.acls.scopes_stores``.

Each scope is defined with:
- key: The scope identifier (e.g., "auth.login")
- description: Human-readable description

Scope naming convention: <area>.<action>
- area: Module or functional area (auth, tenant, workflow, etc.)
- action: Operation (create, read, update, delete, list, etc.)
"""

# Authentication & Authorization Scopes
AUTH_SCOPES = {
    "login": {"key": "auth.login", "description": "Login to the application"},
    "logout": {"key": "auth.logout", "description": "Logout from the application"},
    "me": {"key": "auth.me", "description": "View own user profile"},
}

# Tenant Management Scopes
TENANT_SCOPES = {
    "create": {"key": "tenant.create", "description": "Create new tenant"},
    "read": {"key": "tenant.read", "description": "View tenant details"},
    "update": {"key": "tenant.update", "description": "Update tenant information"},
    "delete": {"key": "tenant.delete", "description": "Delete tenant"},
    "list": {"key": "tenant.list", "description": "List all tenants"},
}

# User Management Scopes
USER_SCOPES = {
    "create": {"key": "user.create", "description": "Create new user"},
    "read": {"key": "user.read", "description": "View user details"},
    "update": {"key": "user.update", "description": "Update user information"},
    "delete": {"key": "user.delete", "description": "Delete user"},
    "list": {"key": "user.list", "description": "List all users"},
}

# Workflow/Session Scopes
WORKFLOW_SCOPES = {
    "create": {"key": "workflow.create", "description": "Create workflow/session"},
    "read": {"key": "workflow.read", "description": "View workflow details"},
    "update": {"key": "workflow.update", "description": "Update workflow"},
    "delete": {"key": "workflow.delete", "description": "Delete workflow"},
    "list": {"key": "workflow.list", "description": "List workflows"},
    "execute": {"key": "workflow.execute", "description": "Execute workflow"},
}

# Session Management Scopes
SESSION_SCOPES = {
    "create": {"key": "session.create", "description": "Create new session"},
    "read": {"key": "session.read", "description": "View session details"},
    "update": {"key": "session.update", "description": "Update session"},
    "delete": {"key": "session.delete", "description": "Delete session"},
    "list": {"key": "session.list", "description": "List sessions"},
}

# Notification Scopes
NOTIFICATION_SCOPES = {
    "create": {"key": "notification.create", "description": "Create notification"},
    "read": {"key": "notification.read", "description": "View notification"},
    "update": {"key": "notification.update", "description": "Update notification"},
    "delete": {"key": "notification.delete", "description": "Delete notification"},
    "list": {"key": "notification.list", "description": "List notifications"},
    "send": {"key": "notification.send", "description": "Send notification"},
}

# Feedback Scopes
FEEDBACK_SCOPES = {
    "create": {"key": "feedback.create", "description": "Submit feedback"},
    "read": {"key": "feedback.read", "description": "View feedback"},
    "list": {"key": "feedback.list", "description": "List feedback"},
}

# Analytics & Dashboard Scopes
ANALYTICS_SCOPES = {
    "view_dashboard": {
        "key": "analytics.dashboard",
        "description": "View analytics dashboard",
    },
    "view_reports": {
        "key": "analytics.reports",
        "description": "View analytics reports",
    },
}

# Metrics Scopes
METRICS_SCOPES = {
    "view_user_activity": {
        "key": "metrics.view_user_activity",
        "description": "View user activity metrics",
    },
}

# Admin Scopes
ADMIN_SCOPES = {
    "manage_acl": {"key": "admin.acl", "description": "Manage access control"},
    "manage_system": {"key": "admin.system", "description": "Manage system settings"},
    "view_logs": {"key": "admin.logs", "description": "View system logs"},
}

# VAPI Scopes
VAPI_SCOPES = {
    "webhook": {"key": "vapi.webhook", "description": "Receive VAPI webhooks"},
    "proxy": {"key": "vapi.proxy", "description": "Proxy VAPI calls"},
}

# User Preferences Scopes
USER_PREFERENCES_SCOPES = {
    "read": {"key": "preferences.read", "description": "View user preferences"},
    "update": {"key": "preferences.update", "description": "Update user preferences"},
}

# Unused placeholder kept from libs/acls/scopes_stores/workflow_scope_store.py.
WORKFLOW_SCOPES_STORE = {}

# Consolidated scope stores
SCOPE_STORES = {
    "AUTH": AUTH_SCOPES,
    "TENANT": TENANT_SCOPES,
    "USER": USER_SCOPES,
    "WORKFLOW": WORKFLOW_SCOPES,
    "SESSION": SESSION_SCOPES,
    "NOTIFICATION": NOTIFICATION_SCOPES,
    "FEEDBACK": FEEDBACK_SCOPES,
    "ANALYTICS": ANALYTICS_SCOPES,
    "METRICS": METRICS_SCOPES,
    "ADMIN": ADMIN_SCOPES,
    "VAPI": VAPI_SCOPES,
    "PREFERENCES": USER_PREFERENCES_SCOPES,
}


def get_all_scope_keys():
    """Get all scope keys from all stores"""
    all_keys = []
    for store in SCOPE_STORES.values():
        for scope_def in store.values():
            all_keys.append(scope_def["key"])
    return all_keys


def get_scope_by_key(scope_key: str):
    """Find a scope definition by its key"""
    for store in SCOPE_STORES.values():
        for scope_def in store.values():
            if scope_def["key"] == scope_key:
                return scope_def
    return None
