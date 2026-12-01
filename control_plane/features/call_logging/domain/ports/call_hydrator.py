"""The hydrate seam's values contract: a tenant mapper → HydrateExistingCall.

A tenant's reverse mapper (saved CRM call graph → form field ids) returns a plain
dict of form values. That dict is merged OVER a prefilled baseline built from the
session's own conversation-extracted facts, so a mapper that compacts empty values
away has no way to say "I looked this up and CRM genuinely has nothing" — the key is
simply absent, exactly like a field it never considered, and prefill's guess
survives. ``OWNED_KEYS`` is how a mapper says the difference out loud.

Copied from ``integrations/v2/domain/ports/call_hydrator.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

# Private key a tenant mapper may set on its returned values dict, naming the form
# fields it CONSIDERED — everything it looked up, whether or not CRM had a value.
# HydrateExistingCall lifts it out before returning, so it never reaches the FE.
# Optional: a mapper that doesn't set it reports no owned keys, which is the
# pre-existing merge behaviour.
OWNED_KEYS = "_owned_keys"
