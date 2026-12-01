# Pointing the OBO broker at a real IdP (Entra, Okta)

Status: NOT verified against a real IdP (no credentials were used). The adapter
(`idp.py`) speaks RFC 8693 / 9449 / 9396 / 7009 / 7636 and passes the same
conformance suite (`tests/.../obo_conformance.py`) as the local IdP; what is
below is the configuration a real tenant needs, from the vendors' documented
behaviour. Run the suite against a sandbox tenant before trusting it.

Everything is off unless `ADAPTIVE_TRUST_OBO_ENABLED=true`. Config is
`ADAPTIVE_TRUST_OBO_CONFIG` (JSON, secret; shape in `wiring.py`) and
`ADAPTIVE_TRUST_OBO_KMS_KEY` (32-byte base64 master key for custody wrapping; a
deployment with a real KMS passes its own `KmsPort`).

## Two layers of consent

1. The tenant admin registers the app (once per tenant): that creates the
   `registrations` entry (ceilings for scopes, hosts, methods, budget, lifetime,
   depth). A rep's consent can only narrow it.
2. Each rep consents inside it (authorization code with PKCE; the host sends the
   rep to the IdP's authorize endpoint and calls `OboBroker.complete_consent`
   with the code). Reps often cannot consent to agent identities themselves:
   that is why step 1 exists.

## Entra ID (Microsoft identity platform)

- Register a confidential client in the tenant. Prefer a certificate
  (`private_key_jwt`: `client_key_pem`) to a secret.
- Entra's on-behalf-of flow is its own variant of RFC 8693 (grant type
  `urn:ietf:params:oauth:grant-type:jwt-bearer` with `requested_token_use=on_behalf_of`
  and a `scope` of `api://<resource-app-id>/.default`). The standard
  `token-exchange` grant is not what Entra accepts today: write an
  `IdentityProvider` adapter for it (one class, `exchange` only; refresh,
  revoke and code exchange are standard) and run the conformance suite on it.
  `audience` maps the resource origin to the app id, and scopes come from
  `read_scopes`/`write_scopes`.
- Request `offline_access` so a refresh token exists (routines depend on it).
- Revocation: Entra has no RFC 7009 endpoint; revoke sessions through Graph
  (`revokeSignInSessions`) and treat `invalid_grant` / `interaction_required`
  as `needs_reconsent` (already mapped).
- DPoP: not supported for confidential-client OBO; leave `dpop` false and rely
  on resource binding plus short token life.

## Okta (Org or Custom Authorization Server)

- Create an OIDC web app (client secret or `private_key_jwt`) and an API
  service app for the resource; enable "Token Exchange" for the app on the
  custom authorization server (RFC 8693 `urn:ietf:params:oauth:grant-type:token-exchange`).
- Register the actor key: Okta validates `actor_token` as a JWT signed by a key
  you provide, which maps to the `act` claim through a claim rule; set
  `actor_key` from a persisted key (the broker, not the agent, signs it).
- `resource` / `audience` must be an allowed audience of the authorization
  server; set `audience` accordingly. `dpop: true` is available on custom
  authorization servers (RFC 9449, nonce supported).
- RFC 7009 revocation endpoint: set `revocation_endpoint`.

## Generic checklist for any IdP

- `token_endpoint`, `client_id`, secret or key, optional `revocation_endpoint`
  and `assertion_audience` (the issuer or token endpoint, whichever the IdP
  requires as `aud` of client assertions).
- Issued tokens must carry `sub` (the rep) and, for delegation, an `act` claim;
  the resource server must check `aud`, `exp`, `cnf.jkt` against the DPoP proof
  and reject a Bearer use of a bound token.
- Rotation: if the IdP rotates refresh tokens, reuse of an old one revokes the
  family. The broker single-flights refreshes per grant so parallel calls never
  spend one twice.
- Some IdPs issue no refresh token for OBO: that connector then cannot support
  unattended routines (`OboBroker.supports_routines` says so).
- Not implemented: `xaa` (ID-JAG / Cross App Access, draft), CIBA step-up,
  `user_token` custody, a durable grant table (use `snapshot` / `restore`).
