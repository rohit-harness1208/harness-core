# S2S pipeline flags

Voice calls use independent tenant-settings rows:

- Pre-call: `s2s_pipeline_pre_call_<tenant>` (ClientA: `s2s_pipeline_pre_call_clienta`).
- Post-call: `s2s_pipeline_post_call_<tenant>` (ClientA: `s2s_pipeline_post_call_clienta`).

Each controls its call type's `gptLive` / `realtime` block, ClientA OpenAI
transcriber override and pronunciation prompt block. Each has independent
user targeting and pipeline options. There is no env or PostHog override.

## Behaviour

| Effective row | Result |
|---|---|
| Missing, disabled, DB error, blank tenant | Classic STT -> LLM -> TTS |
| `{"status":"enabled","method":"all","data":[],"config":{}}` | S2S for everyone |
| `{"status":"enabled","method":"includes","data":["a@x.com"],"config":{}}` | S2S only for those emails |
| `{"status":"enabled","method":"excludes","data":["a@x.com"],"config":{}}` | S2S for everyone except those emails |

Emails are case-insensitive. `status` is trimmed and case-insensitive.
`config.pipeline` selects `gpt_live` (default) or `realtime`, mutually
exclusive and case-insensitive; invalid values warn and use `gpt_live`.
`config.transcriber_model` optionally selects `gpt-live-transcribe` or
`gpt-transcribe`; otherwise ClientA uses Deepgram nova-3.

Each call type's effective row is cached independently for ~30 seconds
(5 seconds after a failed lookup). A builder evaluates the row once, then shares
that decision across both pipeline blocks, the prompt and the transcriber, even
if an async prompt lookup crosses the cache expiry. Malformed record shapes or
condition-evaluation failures use classic instead of breaking call creation.
Existing calls keep their original pipeline.

## Alembic rollout

Revision `bcf0cbacadd5` (after `s2s_pipeline_seed_001`) creates both rows for
`TENANT_NAME`, copying the full legacy `s2s_pipeline_<tenant>` JSON value. This
preserves status, allowlists, conditions and pipeline/transcriber options.
`ON CONFLICT DO NOTHING` preserves any existing explicit scoped settings.
Without a legacy row, both new rows are seeded disabled. A blank tenant or
missing table is a no-op. The current Alembic search_path determines the schema.

Run `alembic -c libs/database/alembic.ini upgrade head` from `src/` (or `/app`
in Docker). Runtime reads **only the two scoped rows**; the old combined flag
is ignored. Apply the migration before routing calls to the new backend:
until it runs, missing rows use classic. Existing deployment automation runs
migration after pod startup, so that ordering can create a short classic window.

Downgrade retains both new rows to avoid deleting operator settings. Older code
ignores them and reads the untouched combined flag. Re-upgrade never overwrites
retained scoped settings. To roll back application behaviour after changing new
rows, explicitly reconcile the combined row before rolling back old code.

## ClientA: pre-call on, post-call off

This upsert works even if neither row exists. It replaces any previous targeting
or config on these two rows. Swap their statuses to enable only post-call.

```sql
INSERT INTO tenant_settings (tenant_name, setting_key, setting_value)
VALUES
    ('clienta', 's2s_pipeline_pre_call_clienta',
     '{"status":"enabled","method":"all","data":[],"config":{"pipeline":"gpt_live"}}'::jsonb),
    ('clienta', 's2s_pipeline_post_call_clienta',
     '{"status":"disabled","method":"all","data":[],"config":{}}'::jsonb)
ON CONFLICT (tenant_name, setting_key) DO UPDATE
SET setting_value = EXCLUDED.setting_value, updated_at = now()
RETURNING tenant_name, setting_key, setting_value;
```

To toggle an existing row while preserving its targeting/config:

```sql
UPDATE tenant_settings
SET setting_value = jsonb_set(setting_value, '{status}', '"enabled"'::jsonb),
    updated_at = now()
WHERE tenant_name = 'clienta' AND setting_key = 's2s_pipeline_post_call_clienta';
```

Use `"disabled"` to switch it off. To disable both pipelines, explicitly disable
both scoped rows. A missing scoped row also uses classic. Changing the old
combined row has no effect on the new backend. The older
`realtime_voice_<tenant>` and `transcriber_model_<tenant>` rows remain unused.

## Transcript cleanup

Each generated assistant records `metadata.s2sEnabled`. End-of-call processing
uses that snapshot for ClientA respelling -> brand cleanup, so a classic call remains
untouched when the other call type is enabled, and an S2S call is still cleaned
up if its flag is disabled before the webhook arrives. Older calls without the
snapshot use their actual `gptLive`/`realtime` enabled blocks. When neither is
available, cleanup is off. There is no flag re-read during transcript processing.
Ordinary text chat and summary rendering do not opt into S2S respelling cleanup;
other tenants retain their existing text corrections.
