PRAGMA foreign_keys = ON;

-- ############################################################
-- #  LAYER 0 — WALLET                                        #
-- ############################################################

-- Every wallet row belongs to the Eidola backend that issued it
-- (`backend_id`), and the foreign keys below carry that backend through
-- every link: a key, the issuances and spends made under it, the
-- credentials they produced and the inputs of one request all name one
-- backend, so a credential issued by one gateway can never be spent at,
-- refunded by or recorded against another.
-- The roots of that chain (`issuer_key`, `issuer_key_epoch`,
-- `spend_group`) name their backend by its gateway role too, so a direct
-- engine (an Eidola backend whose role is `engine`) and every other kind
-- can hold no wallet row at all.
CREATE TABLE issuer_key (
    backend_id      TEXT NOT NULL REFERENCES backend(id),
    -- Only a gateway issues credentials; a direct engine bills nothing.
    backend_role    TEXT NOT NULL DEFAULT 'gateway' CHECK (backend_role = 'gateway'),
    id              TEXT NOT NULL,
    params_hash     TEXT NOT NULL,
    public_key_data BLOB NOT NULL,
    params_data     BLOB NOT NULL,
    -- Two deadlines, both ms since epoch, both derived from the server's
    -- `accept_until` (the instant it stops accepting this key's credentials;
    -- one epoch after the key stops *issuing* at `issue_until`, which is why
    -- neither deadline is read from `issue_until`).
    --   spend_until:  the last instant a new spend may begin —
    --                 `accept_until` minus `CREDENTIAL_SPEND_MARGIN`, so a
    --                 spend started at the deadline still reaches the server
    --                 inside its acceptance window.
    --   accept_until: the server's deadline itself. A spend already in flight
    --                 stays recoverable until here.
    spend_until     INTEGER NOT NULL,
    accept_until    INTEGER NOT NULL,
    created_at      INTEGER NOT NULL,

    PRIMARY KEY (backend_id, id),
    FOREIGN KEY (backend_id, backend_role) REFERENCES backend(id, role),
    CHECK (spend_until <= accept_until)
);

-- The issuer key this client has seen for each epoch of the public issuer
-- calendar, per backend, server (`scope`: the base URL the backend resolved
-- to when the listing was read) and domain separator: another separator's
-- epochs are another calendar's. The first key seen for an epoch
-- is the only one this client will issue under for it: an honest server has
-- exactly one key per epoch and never rotates within one, so a second key
-- for an epoch already recorded is refused (`AppError::IssuerKeyRefused`).
-- Written from every `GET /v1/keys` listing the client acts on, which
-- includes the next epoch's key a whole epoch before it issues. Rows whose
-- epoch can no longer be listed are pruned.
CREATE TABLE issuer_key_epoch (
    backend_id    TEXT NOT NULL REFERENCES backend(id),
    backend_role  TEXT NOT NULL DEFAULT 'gateway' CHECK (backend_role = 'gateway'),
    scope         TEXT NOT NULL,
    domain_separator TEXT NOT NULL,
    epoch         INTEGER NOT NULL,
    issuer_key_id TEXT NOT NULL,
    -- ms since epoch; for the reader, nothing decides on it.
    first_seen    INTEGER NOT NULL,

    PRIMARY KEY (backend_id, scope, domain_separator, epoch),
    FOREIGN KEY (backend_id, backend_role) REFERENCES backend(id, role)
);

-- The inputs one request presents: one credential, or a drain and a fill.
-- Each input's spend row names its group, and the group names the backend
-- the request goes to, so every input of one request is a credential of
-- that backend.
CREATE TABLE spend_group (
    id          TEXT PRIMARY KEY,                  -- UUIDv7
    backend_id  TEXT NOT NULL REFERENCES backend(id),
    backend_role TEXT NOT NULL DEFAULT 'gateway' CHECK (backend_role = 'gateway'),
    created_at  INTEGER NOT NULL,

    UNIQUE (id, backend_id),
    FOREIGN KEY (backend_id, backend_role) REFERENCES backend(id, role)
);

CREATE TABLE pre_credential (
    id               TEXT PRIMARY KEY,         -- UUIDv7
    backend_id       TEXT NOT NULL,
    type             TEXT NOT NULL CHECK (type IN ('issuance', 'refund')),
    credential_nonce TEXT,
    issuer_key_id    TEXT NOT NULL,
    data             BLOB NOT NULL,
    credits          INTEGER,
    spend_amount     INTEGER,
    spend_proof_data BLOB,
    -- Spend only: the request this spend is an input of. A request presents
    -- one input or two (a drain and a fill), each its own row, written in one
    -- transaction; every input of one request shares this id, so the
    -- request's Record finds all of them. Recovery and settlement stay per
    -- row: each input is final when its own refund is.
    spend_group      TEXT,
    -- Issuance only, all written before the request is first sent, so a
    -- retry after a lost response or a crash sends the same request under the
    -- same idempotency key and the server answers it from what it stored:
    --   idempotency_key:  32 random bytes naming this issuance to the server.
    --   issuance_request: the CBOR IssuanceRequest exactly as sent (its proof
    --                     is randomized, so it cannot be rebuilt).
    --   account_id:       the account it was sent for; a retry is only ever
    --                     sent for that account.
    --   abandoned_at:     set when the server answered in a way that means
    --                     nothing was or will be debited for it, so nothing
    --                     is left to recover.
    idempotency_key  BLOB,
    issuance_request BLOB,
    account_id       TEXT,
    abandoned_at     INTEGER,
    created_at       INTEGER NOT NULL,

    UNIQUE (id, backend_id),
    FOREIGN KEY (backend_id, issuer_key_id) REFERENCES issuer_key(backend_id, id),
    FOREIGN KEY (backend_id, credential_nonce) REFERENCES credential(backend_id, nonce),
    FOREIGN KEY (spend_group, backend_id) REFERENCES spend_group(id, backend_id),
    CHECK (
        (type = 'issuance'
            AND credential_nonce IS NULL
            AND spend_amount IS NULL
            AND spend_proof_data IS NULL
            AND spend_group IS NULL
            AND credits IS NOT NULL
            AND idempotency_key IS NOT NULL
            AND length(idempotency_key) = 32
            AND issuance_request IS NOT NULL
            AND account_id IS NOT NULL)
        OR
        (type = 'refund'
            AND credential_nonce IS NOT NULL
            AND spend_amount IS NOT NULL
            AND spend_proof_data IS NOT NULL
            AND spend_group IS NOT NULL
            AND credits IS NULL
            AND idempotency_key IS NULL
            AND issuance_request IS NULL
            AND account_id IS NULL
            AND abandoned_at IS NULL)
    )
);

CREATE UNIQUE INDEX idx_one_spend_per_credential
    ON pre_credential (credential_nonce)
    WHERE type = 'refund';

CREATE INDEX idx_spend_group
    ON pre_credential (spend_group)
    WHERE type = 'refund';

CREATE TABLE credential (
    nonce             TEXT PRIMARY KEY,
    backend_id        TEXT NOT NULL,
    pre_credential_id TEXT NOT NULL UNIQUE,
    issuer_key_id     TEXT NOT NULL,
    data              BLOB NOT NULL,
    credits           INTEGER NOT NULL,
    generation        INTEGER NOT NULL DEFAULT 0,
    created_at        INTEGER NOT NULL,

    UNIQUE (backend_id, nonce),
    FOREIGN KEY (pre_credential_id, backend_id) REFERENCES pre_credential(id, backend_id),
    FOREIGN KEY (backend_id, issuer_key_id) REFERENCES issuer_key(backend_id, id)
);


-- ############################################################
-- #  LAYER 1 — TRANSPORT & ATTESTATION                       #
-- ############################################################

-- ============================================================
-- Backend: a *configured* inference destination — where an ask
-- can be routed. Distinct from `provider` (below), which is the
-- append-only forensic identity of whoever serviced a
-- connection: a backend is user configuration (mutable,
-- enable/disable-able, removable); a provider row is a record.
--
-- A backend row describes how to reach and trust that backend.
--
-- kind:
--   eidola    an Eidola gateway: the seeded `eidola` row, which is
--             never removed, and any the reader adds. Its base_url +
--             trust columns (trusted_measurements, hardware_root_ca,
--             hardware_intermediate_ca) are the connection + trust
--             bundle; each is NULL by default, which means "use the
--             embedded trust-root pin baked into this build."
--             Its `role` says which: a gateway, or a direct engine
--             (one inference node: base_url its own, trust columns
--             NULL = the engine pins compiled into this build).
--   local     on-device models served by llama.cpp engines
--             (singleton; its models are the `local_model` rows)
--   openai    any OpenAI-compatible HTTP server the user
--             configures (base_url + optional api_key)
--
-- model_overrides: JSON array of model ids. "OpenAI-compatible"
-- does not guarantee GET /v1/models (Azure's deployment model,
-- scoped gateway keys, partial proxy listings), so a backend's
-- model list can be pinned manually; NULL = trust the listing.
--
-- trusted_measurements: for the 'eidola' backend only, a JSON
-- array of whole pins (AllowedMeasurement), or of bare SEV-SNP ones
-- ({measurement, host_data, guest_policy}) as 0.1.x wrote them.
-- NULL/absent = the single build measurement pinned in the trust
-- root.
--
-- hardware_root_ca / hardware_intermediate_ca: for the 'eidola'
-- backend only, PEM certificate overrides for the AMD/Intel
-- attestation chain (the dev-shim ARK/ASK). NULL = the vendor
-- chain baked into the verifier.
--
-- removed_at: soft delete. Forensic rows (request.backend_id)
-- keep a valid FK target forever. Re-adding the same id revives
-- the row with the new configuration, unless it still holds an
-- account or wallet rows: then only a restore brings it back, as
-- it was (`db::insert_backend`, `db::restore_backend`).
-- ============================================================
CREATE TABLE backend (
    id              TEXT PRIMARY KEY,          -- user-visible slug
    kind            TEXT NOT NULL CHECK (kind IN (
                        'eidola', 'local', 'openai'
                    )),
    display_name    TEXT NOT NULL,
    enabled         INTEGER NOT NULL DEFAULT 1,
    base_url        TEXT,
    api_key         TEXT,
    model_overrides TEXT,                      -- JSON array
    trusted_measurements     TEXT,             -- eidola: JSON array of measurement overrides
    hardware_root_ca         TEXT,             -- eidola: PEM ARK override
    hardware_intermediate_ca TEXT,             -- eidola: PEM ASK override
    -- What every request to the backend is carried over. `default`
    -- follows the profile's transport (`network_settings.transport`);
    -- `direct` is a connection from this machine; `tor` is Tor, and
    -- `socks5h` the profile's pool of SOCKS5 proxies (`socks_proxy`),
    -- each with no fallback. The eidola row starts at `default` and an
    -- openai row at `direct`; the local engines run on this machine and
    -- are always `direct`.
    transport       TEXT NOT NULL DEFAULT 'direct' CHECK (transport IN (
                        'default', 'direct', 'tor', 'socks5h'
                    )),
    -- An Eidola backend's role: `gateway` (an Eidola gateway: account,
    -- wallet, attested catalog) or `engine` (one inference node reached
    -- directly with its bearer token, no account and no credits). NULL
    -- for every other kind. Fixed for the row's life.
    role            TEXT CHECK (role IN ('gateway', 'engine')),
    created_at      INTEGER NOT NULL,
    updated_at      INTEGER NOT NULL,
    removed_at      INTEGER,
    CHECK (kind IN ('eidola', 'openai') OR transport = 'direct'),
    CHECK ((kind = 'eidola') = (role IS NOT NULL)),
    -- A direct engine has no compiled-in address: its URL is its own.
    CHECK (role IS NULL OR role <> 'engine' OR base_url IS NOT NULL)
);

-- ============================================================
-- Network settings: the profile's transport, the singleton row
-- every backend whose own `transport` is `default` follows, and
-- the updater with them.
--
-- It lives here rather than in config.toml for the proxy
-- settings' reason: it is configuration about how destinations
-- are reached, and changing it forgets the prefix-cache keys of
-- the trust domain it leaves in the same transaction.
--
-- No row reads as `direct`. `tor` and `socks5h` are written only by
-- a core that can carry them (never the mobile app's).
--
-- `socks_preset` names the provider whose server list fills the
-- SOCKS pool (`socks_proxy` rows of that provider), with the
-- countries it is filtered to (a JSON array; empty = every one) and
-- when the list was last fetched.
-- ============================================================
CREATE TABLE network_settings (
    id          INTEGER PRIMARY KEY CHECK (id = 1),  -- singleton
    transport   TEXT NOT NULL DEFAULT 'direct' CHECK (transport IN (
                    'direct', 'tor', 'socks5h'
                )),
    socks_preset            TEXT CHECK (socks_preset IN ('mullvad')),
    socks_preset_countries  TEXT,
    socks_refreshed_at      INTEGER,
    updated_at  INTEGER NOT NULL
);

-- ============================================================
-- The SOCKS pool: every proxy a `socks5h` resolution draws an
-- isolation group's proxy from. A proxy is its address; `provider`
-- says which provider's list it came from (NULL = entered by hand),
-- and a fetch of that list replaces exactly its rows. Credentials are
-- both set or both absent; without them each isolation group offers
-- fresh ones of its own.
--
-- Changing the pool changes what a connection over it is, so a write
-- here forgets, in its own transaction, every prefix-cache key outside
-- the trust domain the eidola backend resolves to after it.
-- ============================================================
CREATE TABLE socks_proxy (
    host        TEXT NOT NULL,
    port        INTEGER NOT NULL CHECK (port BETWEEN 1 AND 65535),
    username    TEXT,
    password    TEXT,
    provider    TEXT CHECK (provider IN ('mullvad')),
    created_at  INTEGER NOT NULL,
    PRIMARY KEY (host, port),
    CHECK ((username IS NULL) = (password IS NULL))
);

-- The local backend is a singleton; every other kind may have any
-- number of rows.
CREATE UNIQUE INDEX idx_backend_singleton
    ON backend (kind)
    WHERE kind = 'local';

-- A backend never changes kind: its account, wallet, prefix-cache keys
-- and the Record's rows name it as the kind it was, removed or not.
CREATE TRIGGER backend_kind_is_fixed
BEFORE UPDATE OF kind ON backend
WHEN NEW.kind <> OLD.kind
BEGIN
    SELECT RAISE(ABORT, 'a backend never changes kind');
END;

-- What `backend_account` names a backend by: an account belongs only to an
-- Eidola backend.
CREATE UNIQUE INDEX idx_backend_id_kind ON backend (id, kind);

-- What the account, the wallet's roots and the engine token name a
-- backend by: an account and a wallet belong only to a gateway, a token
-- only to a direct engine.
CREATE UNIQUE INDEX idx_backend_id_role ON backend (id, role);

-- A backend never changes role either, for the reason it never changes
-- kind.
CREATE TRIGGER backend_role_is_fixed
BEFORE UPDATE OF role ON backend
WHEN COALESCE(NEW.role, '') <> COALESCE(OLD.role, '')
BEGIN
    SELECT RAISE(ABORT, 'a backend never changes role');
END;

-- ============================================================
-- An Eidola backend's account: the credentials its account
-- surface is called with, and the domain separator its issuer
-- keys are checked under. Beside the backend row, never on it:
-- the row travels over the control socket and the secret never
-- does (no control-protocol verb reads this table).
--
-- account_id / account_secret: both set or both NULL. A linked
-- account is never overwritten — `db::link_account` writes only
-- where none is set — so the one copy of a secret is replaced
-- only by an explicit reset.
--
-- domain_separator: NULL = the compiled-in separator.
--
-- The row outlives a soft-removed backend: it may hold the only
-- copy of a secret. Reviving a backend whose id still holds an
-- account is refused rather than handing the old account to a
-- new configuration (`db::insert_backend`); restoring it brings
-- the account back with the configuration it was made under.
-- ============================================================
CREATE TABLE backend_account (
    backend_id       TEXT PRIMARY KEY,
    backend_kind     TEXT NOT NULL DEFAULT 'eidola' CHECK (backend_kind = 'eidola'),
    backend_role     TEXT NOT NULL DEFAULT 'gateway' CHECK (backend_role = 'gateway'),
    account_id       TEXT,
    account_secret   TEXT,
    domain_separator TEXT,
    updated_at       INTEGER NOT NULL,

    FOREIGN KEY (backend_id, backend_kind) REFERENCES backend(id, kind),
    FOREIGN KEY (backend_id, backend_role) REFERENCES backend(id, role),
    CHECK ((account_id IS NULL) = (account_secret IS NULL)),
    CHECK (account_id IS NULL OR length(account_id) > 0),
    CHECK (account_secret IS NULL OR length(account_secret) > 0)
);

-- ============================================================
-- A direct engine's bearer token: what the inference node
-- authenticates a request by. Beside the backend row, never on
-- it, for the account secret's reason: the row travels over the
-- control socket and the token never does (no control-protocol
-- verb reads this table). Only an engine holds one.
--
-- Not a holding: the node's operator issued it and can issue it
-- again, so removing the backend does not ask about it. Reviving
-- a removed engine's id with a new configuration drops it; a
-- restore keeps it with the configuration it was set for.
-- ============================================================
CREATE TABLE backend_engine_token (
    backend_id   TEXT PRIMARY KEY,
    backend_role TEXT NOT NULL DEFAULT 'engine' CHECK (backend_role = 'engine'),
    token        TEXT NOT NULL CHECK (length(token) > 0),
    updated_at   INTEGER NOT NULL,

    FOREIGN KEY (backend_id, backend_role) REFERENCES backend(id, role)
);

-- ============================================================
-- Local models: one row per model the reader ADDED to the local
-- backend, which is what its pickers offer. A GGUF file found
-- elsewhere (Ollama, LM Studio, the Hugging Face hub cache,
-- llama.cpp's cache, <data_dir>/models, a `local_model_folder`)
-- is only detected until it has a row here.
--
-- slug: the `<slug>@local` name, and the engine's identity.
-- origin: `managed` is a file in <data_dir>/models (downloaded,
--   or found there), which Delete may remove; `external` is a
--   file elsewhere, which Eidola never writes or removes.
-- source / root / locator: what was added, re-resolved before
--   every check, so a moved Ollama tag or Hugging Face ref is
--   followed to the bytes it names now:
--     download, store      file name in root (<data_dir>/models)
--     ollama               Ollama model name (`name:tag`) in root
--                          (Ollama's models directory)
--     huggingface          `<repo>@<ref>:<file>` in root (the hub
--                          cache)
--     lmstudio, llamacpp_cache, folder
--                          path relative to root
--     file                 the absolute path; root is NULL
-- path / sha256 / size_bytes / mtime_ms: the accepted file (the
--   first part of a split GGUF), the lowercase hex SHA-256 of its
--   bytes (every part's, in order, for a split GGUF), its size and
--   modification time (summed and latest across parts). A check
--   rehashes only when the path, size or mtime moved; it detects a
--   change, not a rewrite that keeps both.
-- seen_*: a check found the locator naming bytes of another hash:
--   the row is changed, offered and loaded by nothing until the
--   reader accepts the new hash (seen_* becomes the accepted
--   state). All NULL otherwise.
-- source_url: where a download came from, its query stripped.
-- ============================================================
CREATE TABLE local_model (
    slug            TEXT PRIMARY KEY CHECK (slug <> '' AND length(slug) <= 128
                        AND slug NOT GLOB '*[^A-Za-z0-9._:/+-]*'),
    display_name    TEXT NOT NULL,
    origin          TEXT NOT NULL CHECK (origin IN ('managed', 'external')),
    source          TEXT NOT NULL CHECK (source IN (
                        'download', 'store', 'ollama', 'lmstudio', 'huggingface',
                        'llamacpp_cache', 'folder', 'file'
                    )),
    root            TEXT,
    locator         TEXT NOT NULL CHECK (locator <> ''),
    path            TEXT NOT NULL,
    sha256          TEXT NOT NULL CHECK (length(sha256) = 64
                        AND sha256 NOT GLOB '*[^0-9a-f]*'),
    size_bytes      INTEGER NOT NULL CHECK (size_bytes >= 0),
    mtime_ms        INTEGER NOT NULL,
    seen_path       TEXT,
    seen_sha256     TEXT CHECK (seen_sha256 IS NULL OR (length(seen_sha256) = 64
                        AND seen_sha256 NOT GLOB '*[^0-9a-f]*')),
    seen_size_bytes INTEGER CHECK (seen_size_bytes IS NULL OR seen_size_bytes >= 0),
    seen_mtime_ms   INTEGER,
    source_url      TEXT,
    added_at        INTEGER NOT NULL,
    updated_at      INTEGER NOT NULL,
    CHECK ((origin = 'managed') = (source IN ('download', 'store'))),
    CHECK ((root IS NULL) = (source = 'file')),
    CHECK ((source_url IS NOT NULL) = (source = 'download')),
    CHECK ((seen_sha256 IS NULL) = (seen_path IS NULL)
        AND (seen_sha256 IS NULL) = (seen_size_bytes IS NULL)
        AND (seen_sha256 IS NULL) = (seen_mtime_ms IS NULL)),
    CHECK (seen_sha256 IS NULL OR seen_sha256 <> sha256)
);

-- A model is added once by what it was added as: one row per spec. A single
-- file has no root, and NULLs never collide in a unique index, so its spec
-- is its locator alone.
CREATE UNIQUE INDEX idx_local_model_spec ON local_model (source, root, locator)
    WHERE root IS NOT NULL;
CREATE UNIQUE INDEX idx_local_model_file ON local_model (locator)
    WHERE root IS NULL;

-- Folders the reader asked detection to look in, beside the
-- well-known places. Removing one forgets no model added from it.
CREATE TABLE local_model_folder (
    path        TEXT PRIMARY KEY CHECK (path <> ''),
    added_at    INTEGER NOT NULL
);

CREATE TABLE provider (
    id          TEXT PRIMARY KEY,              -- UUIDv7
    name        TEXT NOT NULL,
    kind        TEXT NOT NULL CHECK (kind IN (
                    'inference', 'tool', 'retrieval', 'issuance', 'other'
                )),
    created_at  INTEGER NOT NULL
);

CREATE TABLE attestation (
    hash        TEXT PRIMARY KEY,
    doc         BLOB NOT NULL,
    pcr_digest  TEXT,
    created_at  INTEGER NOT NULL
);

-- An attested connection a response arrived on, written by the transport's
-- recorder the first time a response names it: the attestation its
-- handshake passed, which every request it carried links to.
CREATE TABLE connection (
    id                TEXT PRIMARY KEY,        -- UUIDv7
    base_url          TEXT NOT NULL,           -- the origin it was opened to
    transport         TEXT NOT NULL CHECK (transport IN (
                          'tor', 'clearnet', 'ohttp', 'socks5h'
                      )),
    attestation_hash  TEXT REFERENCES attestation(hash),
    opened_at         INTEGER NOT NULL,
    created_at        INTEGER NOT NULL
);

CREATE INDEX idx_connection_attestation
    ON connection (attestation_hash)
    WHERE attestation_hash IS NOT NULL;


-- ############################################################
-- #  LAYER 2 — SEMANTIC / LOGICAL                            #
-- ############################################################

-- Participants are SCOPE-OWNED (Participants v1, spec §0). Every
-- participant row has exactly one scope; the config columns live
-- ONLY on `participant`, so cross-table drift is impossible rather
-- than managed. `space` and `space_template` are defined first
-- because `participant` references both as owner FKs.

-- ============================================================
-- Space: a context namespace
--
-- parent_space_id is navigational: "this space was derived
-- from that space." It does NOT define content boundaries.
-- Content boundaries are handled by context_assembly.
--
-- No fork_point_action_id: the old "everything up to action X"
-- shorthand doesn't translate cleanly to a antecedent DAG where
-- multiple independent causal chains may coexist in one space.
-- ============================================================
CREATE TABLE space (
    id                TEXT PRIMARY KEY,        -- UUIDv7
    parent_space_id   TEXT REFERENCES space(id),
    -- Navigational in exactly the sense parent_space_id is, one level
    -- finer: "this space was derived from that *post*". Written only by
    -- the sub-space spawn door, which is reached from inside a turn and
    -- so knows the post being answered when the delegation was opened.
    -- It is what a delegation's report attaches to, so the answer stays
    -- on the branch the work was asked for on rather than wherever the
    -- owning agent happened to speak last. Fixed at birth and never
    -- updated: it records a fact about the space's origin, not its state.
    parent_action_id  TEXT REFERENCES action(id),
    -- Which *turn* opened this room, recorded as the item that turn will
    -- write its answer under. The anchor above says which post the work was
    -- asked on; it cannot say which of that post's answers the report belongs
    -- beneath, because nothing serializes two turns of one agent against one
    -- post — a second explicit ask, or a regeneration running beside a reply,
    -- answers the same anchor from the same owner. An item does say it:
    -- `prepare_turn` mints it before the turn's first request (a turn that is
    -- capped or budget-stopped writes no inference at all, so there is no
    -- answer id yet to record), and a regeneration reuses the item it revises.
    -- Written here, inside the spawn's own transaction, so the fact commits
    -- with the room and outlives the process that opened it: a delegation runs
    -- for as long as its work takes, and the app being quit in the middle of
    -- one is ordinary rather than exceptional.
    -- No foreign key: at the spawn that answer does not exist, so no row
    -- carries the item yet. Fixed at birth, like the anchor beside it.
    -- NULL for a spawn with no turn behind it (a direct API caller), whose
    -- report falls back to the owner's newest answer on the anchor.
    parent_answer_item_id TEXT,
    title             TEXT,
    linkability       TEXT NOT NULL CHECK (linkability IN (
                          'linked', 'unlinked', 'public'
                      )),
    -- The first real space setting: the cascade guard (wave 2). At this
    -- many auto-notified turns from one triggering post, planning pauses.
    -- Seeded from the template a space is instantiated from (default 4);
    -- the PoC for the future copy-from-template space-settings surface.
    cascade_limit     INTEGER NOT NULL DEFAULT 4,
    -- The may-decline router's model (task 22): a qualified
    -- `<model>@<backend>` reference to the small model that filters the
    -- *mechanical* notify set down to who should actually respond.
    -- NULL (the default) means the feature is OFF — the mechanical
    -- notify policies decide alone and no router call is ever made.
    -- Copied from the template a space is instantiated from, exactly like
    -- cascade_limit. A local (engine-backed) reference is free; a remote
    -- one bills a normal inference per triggering post.
    router_model      TEXT,
    -- Notebook space (task 36): when set, this space IS that global
    -- agent's private notebook — the residence of its core memory
    -- blocks and the stage for self-dialogue. A real space, so
    -- item space-scoping stays load-bearing and versioning,
    -- references, rendering and the Record all work unchanged. One
    -- column rather than a `kind` because both consumers need to
    -- know *whose* it is, not merely that it is one: the default
    -- Library listing hides it, and the agent-management surface
    -- opens it. Created inside the promotion transaction; NULL for
    -- every ordinary space. (Forward reference to `participant`,
    -- which is defined below — FK targets resolve at DML time.)
    notebook_owner_participant_id TEXT,
    notebook_owner_scope TEXT NOT NULL DEFAULT 'global' CHECK (notebook_owner_scope = 'global'),
    notebook_owner_kind TEXT NOT NULL DEFAULT 'agent' CHECK (notebook_owner_kind = 'agent'),
    created_at        INTEGER NOT NULL,
    archived_at       INTEGER,
    -- The pristineness stamp: NULL means nothing has ever changed this space's
    -- own configuration since it was instantiated. Set (first-write-wins, so
    -- the value is the moment it stopped being untouched) by every write that
    -- alters the space's CONFIGURATION FOOTPRINT — the columns above, its
    -- `space_participant` rows, and the `participant` rows it owns. That is
    -- exactly the footprint a pristine space's disposal deletes.
    --
    -- **Actions deliberately do not stamp it.** A post, an inference, a trace,
    -- a memory revision or a branch summary is its own witness: the disposal
    -- predicate refuses on any `action` row in the space, so stamping the hot
    -- write path would buy a second statement per action for a fact the first
    -- leg already knows.
    --
    -- **Instantiation is not a change.** `instantiate_template` writes this
    -- column last, inside its own transaction, resetting whatever its copies
    -- stamped: a fresh instantiation is pristine by definition. The one thing
    -- it can carry that is not is a caller-supplied `title`, which is a user
    -- saying what this conversation is for, so a titled creation is born
    -- stamped.
    touched_at        INTEGER,
    -- The action named above must live in the parent named beside it.
    -- A single-column FK only proves the row exists; this tuple is the
    -- navigational fact the column records. MATCH SIMPLE: an ordinary
    -- space (both NULL) and an anchorless spawn (action NULL) skip it.
    FOREIGN KEY (parent_action_id, parent_space_id)
        REFERENCES action (id, space_id),
    FOREIGN KEY (notebook_owner_participant_id, notebook_owner_scope, notebook_owner_kind)
        REFERENCES participant (id, scope, kind)
);

-- One notebook per agent.
CREATE UNIQUE INDEX idx_space_notebook_owner
    ON space (notebook_owner_participant_id)
    WHERE notebook_owner_participant_id IS NOT NULL;

-- ============================================================
-- Space capabilities: the attenuation snapshot.
--
-- An agent-spawned sub-space (space.parent_space_id) holds the
-- capabilities its spawner held in the parent at the moment of
-- the spawn, and never more. The rows are written inside the
-- spawning transaction and are immutable afterwards: a capability
-- gained in the parent later does not reach a sub-space that
-- already exists, and the remedy for a grant someone regrets is
-- archiving the sub-space rather than editing this table.
--
-- Absence of a row IS absence of the capability, which is what
-- makes "a sub-space holding a grant its spawner lacked" an
-- invalid state checkable once, at mint, against data — rather
-- than a rule every future consumer has to remember. A grant is
-- COPIED from the parent's row, never composed by the requester,
-- so `config` cannot be widened on the way down either.
--
-- The table is empty in practice today: nothing in the harness is
-- gated on it yet (tool availability is fully derived from the
-- registry, the backend probe and the participant's scope). The
-- shape is the point — a future capability arrives as a `name` +
-- `config` row flowing through the spawn-time check instead of as
-- a new security surface.
-- ============================================================
CREATE TABLE space_capability (
    space_id  TEXT NOT NULL REFERENCES space(id),
    name      TEXT NOT NULL,
    -- JSON, capability-specific; `{}` when the capability is a bare
    -- grant with nothing to configure.
    config    TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (space_id, name)
);

-- ============================================================
-- Space template: a reusable blueprint for new spaces. A DB-backed
-- registry (soft-remove, backend-registry style) so a config
-- pointing at a removed template fails honestly and revives
-- cleanly. Distinct from spaces — templates have no actions/posts,
-- no linkability, no archival; they are edited rather than
-- appended to. "Template from space" is a projection between the
-- two types (template_from_space), never a type mutation.
--
-- A template OWNS participant rows exactly like a space does
-- (participant.scope = 'template'); cascade_limit and router_model are
-- copied into a space at instantiation. removed_at is the soft delete.
-- ============================================================
CREATE TABLE space_template (
    id            TEXT PRIMARY KEY,            -- UUIDv7 (well-known for the seeded default)
    title         TEXT NOT NULL,
    cascade_limit INTEGER NOT NULL DEFAULT 4,
    -- The may-decline router model (see space.router_model). NULL = off.
    router_model  TEXT,
    created_at    INTEGER NOT NULL,
    removed_at    INTEGER                      -- soft delete
);

-- ============================================================
-- Participant: an actor that can emit actions into a space.
--
-- SCOPE-OWNED (spec §0). Every row has exactly one `scope`:
--   global    the shared library — today just "User"; later the
--             agent library and other humans. Owns no space/template.
--   space     a per-space instance, born by copying a template's
--             owned rows (owner_space_id = the space).
--   template  a per-template instance — templates own participant
--             rows just like spaces (owner_template_id = the template).
-- The three-way CHECK ties scope to exactly the matching owner
-- column, so an invalid ownership shape is unrepresentable.
--
-- The CONFIG COLUMNS LIVE ONLY HERE (kind, label, model_ref,
-- system_prompt, notify_policy, reasoning_effort) — drift across tables becomes
-- impossible rather than managed. Reference tables
-- (space_participant / space_template_participant) may point only
-- at globals and carry per-membership overrides.
--
--   model_ref     qualified `<model>@<backend-id>` (bare = eidola
--                 sugar, per backends.rs) the agent answers with
--   system_prompt the agent's system prompt
--   notify_policy auto-response policy (wave 2 plan_notifications):
--                 'explicit' (only when asked) / 'human' (when a
--                 human posted) / 'all' (always)
--   reasoning_effort  OpenAI's `reasoning_effort` level the agent's turns
--                 send on a route whose model names its prompt format;
--                 NULL = the model's own default. Not overridden per
--                 membership: a referenced global reasons as its own row
--                 says, and every level renders on every such model
--   seed          the sampler seed the agent's own turns are sent
--                 with (NULL: none, a fresh random one per request);
--                 a sampling setting of the row itself, with no
--                 per-membership override, and not copied into or
--                 out of a template
--   role          membership role of an OWNED participant
--                 (referenced globals carry their role on the
--                 reference row instead)
--   removed_at    global: library soft-remove; owned: left/deactivated
--
-- UNIQUE(id, scope) is the target the pinned composite-FK echoes on
-- space_participant / space_template_participant / action reference.
-- ============================================================
CREATE TABLE participant (
    id                TEXT PRIMARY KEY,        -- UUIDv7
    scope             TEXT NOT NULL CHECK (scope IN ('global', 'space', 'template')),
    owner_space_id    TEXT REFERENCES space(id),
    owner_template_id TEXT REFERENCES space_template(id),
    kind              TEXT NOT NULL CHECK (kind IN (
                          'human', 'agent', 'tool', 'system'
                      )),
    label             TEXT NOT NULL,
    model_ref         TEXT,
    system_prompt     TEXT,
    notify_policy     TEXT NOT NULL DEFAULT 'explicit'
                      CHECK (notify_policy IN ('explicit', 'human', 'all')),
    role              TEXT NOT NULL DEFAULT 'member'
                      CHECK (role IN ('owner', 'member', 'observer')),
    provider_id       TEXT REFERENCES provider(id),
    created_at        INTEGER NOT NULL,
    removed_at        INTEGER,
    reasoning_effort  TEXT CHECK (reasoning_effort IN (
                          'none', 'minimal', 'low', 'medium', 'high', 'xhigh'
                      )),
    seed              INTEGER CHECK (seed IS NULL OR seed BETWEEN 0 AND 4294967294),

    CHECK ((scope = 'global'   AND owner_space_id IS NULL     AND owner_template_id IS NULL)
        OR (scope = 'space'    AND owner_space_id IS NOT NULL AND owner_template_id IS NULL)
        OR (scope = 'template' AND owner_space_id IS NULL     AND owner_template_id IS NOT NULL))
);

-- The composite-FK target for the pinned `(participant_id, participant_scope)`
-- echoes on the reference tables and `action`.
CREATE UNIQUE INDEX idx_participant_id_scope ON participant (id, scope);
-- A notebook can belong only to a global agent, including after owner updates.
CREATE UNIQUE INDEX idx_participant_id_scope_kind ON participant (id, scope, kind);
CREATE INDEX idx_participant_owner_space ON participant (owner_space_id)
    WHERE owner_space_id IS NOT NULL;
CREATE INDEX idx_participant_owner_template ON participant (owner_template_id)
    WHERE owner_template_id IS NOT NULL;

-- ============================================================
-- Space membership: a space's participants = its OWNED rows
-- (participant.owner_space_id = space) ∪ the GLOBALS it references
-- here. This table holds references to globals ONLY, made
-- declarative by the pinned echo + composite FK: `participant_scope`
-- is CHECK-pinned to 'global' and the tuple FK points at
-- participant(id, scope), so an owned participant can never be
-- smuggled into a reference row.
--
-- Overrides mirror the config columns, per-membership: NULL =
-- inherit the global's config; '' = override to empty. Effective
-- config = COALESCE(override, participant config). `role` is the
-- membership role for the referenced global (owned rows carry role
-- on the participant row).
-- ============================================================
CREATE TABLE space_participant (
    space_id               TEXT NOT NULL REFERENCES space(id),
    participant_id         TEXT NOT NULL,
    participant_scope      TEXT NOT NULL CHECK (participant_scope = 'global'),
    override_label         TEXT,               -- NULL = inherit; '' = override to empty
    override_model_ref     TEXT,               -- NULL = inherit; '' = override to empty
    override_system_prompt TEXT,               -- NULL = inherit; '' = override to empty
    override_notify_policy TEXT CHECK (override_notify_policy IS NULL
                               OR override_notify_policy IN ('explicit', 'human', 'all')),
    role                   TEXT NOT NULL DEFAULT 'member'
                           CHECK (role IN ('owner', 'member', 'observer')),
    joined_at              INTEGER NOT NULL,
    left_at                INTEGER,

    PRIMARY KEY (space_id, participant_id),
    FOREIGN KEY (participant_id, participant_scope)
        REFERENCES participant (id, scope)
);

-- ============================================================
-- Space template membership: identical shape keyed on template_id.
-- Templates reference globals here (with overrides) and own their
-- agents via participant.scope = 'template'.
-- ============================================================
CREATE TABLE space_template_participant (
    template_id            TEXT NOT NULL REFERENCES space_template(id),
    participant_id         TEXT NOT NULL,
    participant_scope      TEXT NOT NULL CHECK (participant_scope = 'global'),
    override_label         TEXT,               -- NULL = inherit; '' = override to empty
    override_model_ref     TEXT,               -- NULL = inherit; '' = override to empty
    override_system_prompt TEXT,               -- NULL = inherit; '' = override to empty
    override_notify_policy TEXT CHECK (override_notify_policy IS NULL
                               OR override_notify_policy IN ('explicit', 'human', 'all')),
    role                   TEXT NOT NULL DEFAULT 'member'
                           CHECK (role IN ('owner', 'member', 'observer')),
    joined_at              INTEGER NOT NULL,
    left_at                INTEGER,

    PRIMARY KEY (template_id, participant_id),
    FOREIGN KEY (participant_id, participant_scope)
        REFERENCES participant (id, scope)
);

-- ============================================================
-- Action: the fundamental unit (immutable, append-only)
--
-- item_id: the stable identity shared by every generation of a
-- logical item (a post / code project / image / tool result —
-- anything an action is a version of). An edit or regeneration
-- appends a NEW action with the same (space_id, item_id);
-- nothing is ever mutated in place. item_id is an independent
-- UUIDv7 (NOT the gen-0 action id) so a future item(space_id,
-- id, …) table is a pure additive FK. An item is space-scoped:
-- all of its generations live in one space.
--
-- supersedes_action_id: the prior generation (NULL for gen 0).
-- The chain is linear (idx_one_successor_per_action), so an
-- item's "current" generation is the unique tip — the action no
-- other action supersedes (see the item_current view). The
-- generation *number* is derived, not stored (see the generation
-- expression in action_resolved); the supersedes chain is the
-- source of truth.
--
-- supersedes_item_id: denormalized item of the superseded
-- generation — by invariant this row's own item (CHECKed), NULL
-- exactly when supersedes_action_id is NULL. It exists so the
-- compound FK (supersedes_action_id, space_id, supersedes_item_id) →
-- action(id, space_id, item_id) can enforce declaratively that a
-- generation chain never hops items or spaces. Causality is preserved
-- through action ids (antecedent edges record which concrete
-- generation was replied to / quoted); the *intended* logical
-- flow is described by item ids (rendering and context assembly
-- resolve through the item to its current tip).
--
-- The DAG stays acyclic by construction: actions are immutable,
-- edges only ever point at already-existing (earlier) actions,
-- and UUIDv7 ids are time-ordered — so no edge can point forward
-- and no cycle can form. (Generation re-rooting in the resolved
-- view is the one logical-cycle case; consumers guard it there.)
-- ============================================================
CREATE TABLE action (
    id              TEXT PRIMARY KEY,          -- UUIDv7
    space_id        TEXT NOT NULL REFERENCES space(id),
    -- The acting participant, referenced by the pinned composite echo. An
    -- action can only be authored by a GLOBAL (e.g. the shared "User") or a
    -- SPACE-owned participant — never a template-owned one — enforced by the
    -- CHECK + tuple FK, not convention.
    participant_id     TEXT NOT NULL,
    participant_scope  TEXT NOT NULL CHECK (participant_scope IN ('global', 'space')),

    -- generation identity (generation number is derived, not stored)
    item_id              TEXT NOT NULL,
    supersedes_action_id TEXT,
    supersedes_item_id   TEXT,

    action_type     TEXT NOT NULL CHECK (action_type IN (
                        'user_input',
                        'inference',
                        -- A post an agent wrote directly rather than by
                        -- inferring it: today the brief that opens an
                        -- agent-spawned sub-space, written by the owning
                        -- agent inside the spawning transaction. It is a
                        -- POST (it renders, it is replied to, it notifies,
                        -- it may be quoted) and it is neither of the two
                        -- above: `user_input` would attribute it to a human
                        -- on every surface that maps that type to the human
                        -- role, and `inference` would claim a model call and
                        -- a spend that never happened.
                        'brief',
                        'tool_call',
                        'tool_result',
                        'retrieval',
                        'request',
                        'checkpoint',
                        'decision',
                        -- One generation of an agent's memory block
                        -- (task 35). Not a post type, so it collapses
                        -- out of every render, tree and context query
                        -- exactly like a tool trace.
                        'memory',
                        'publish',
                        'system',
                        'error'
                    )),

    status          TEXT NOT NULL CHECK (status IN (
                        'draft',
                        'streaming',
                        'complete',
                        'cancelled',
                        'error'
                    )) DEFAULT 'complete',

    -- This generation was cut off, at the completion ceiling
    -- (`finish_reason: "length"`) or where the gateway's stream was
    -- lost, rather than ending because the model was done — the durable
    -- half of "this answer was cut off", so a reader who reopens the
    -- space still sees the mark under an answer that stops mid-thought.
    --
    -- A COLUMN, not a `status` value, and the distinction is load
    -- bearing. `status` is the lifecycle slot: one value at a time,
    -- and the reads that mean "durable and renderable" spell it
    -- `status IN ('complete', 'cancelled')` in a dozen places (the
    -- tree, the transcript, context assembly, search, the record). A
    -- truncated answer IS complete in exactly that sense — it
    -- committed, it renders, it is context for the next turn — so a
    -- 'truncated' status would drop it out of every one of those
    -- reads until each was widened, and the cost of missing one is a
    -- real answer vanishing from a conversation. How generation
    -- stopped is an orthogonal fact about a completed action, so it
    -- gets its own field.
    --
    -- Only an inference is generated, so only an inference may carry
    -- the flag.
    truncated       INTEGER NOT NULL DEFAULT 0 CHECK (truncated IN (0, 1)),

    -- A truncated generation whose text is exactly what the model generated
    -- after its prompt, so it can be continued: sent back as a continued final
    -- message, it renders that very text. The serving engine says so on the
    -- ending (`continuable`), or never said otherwise before its stream was
    -- lost; a parser that dropped an unfinished construct,
    -- a lossy final character, or this app's own header strip makes it 0. Only
    -- a truncated generation can carry it.
    resumable       INTEGER NOT NULL DEFAULT 0 CHECK (resumable IN (0, 1)),

    intent          TEXT,
    model           TEXT,
    -- The weights hash an Eidola model reference resolved to for this
    -- action (docs/model-identity.md): what the answer came from, whichever
    -- way the model was named. NULL for every other backend, and for a
    -- catalog that publishes no hashes. A followed tag's "model updated"
    -- notice compares the latest one with what the tag names now.
    model_sha256    TEXT CHECK (model_sha256 IS NULL OR (length(model_sha256) = 64
                    AND model_sha256 NOT GLOB '*[^0-9a-f]*')),

    -- usage / cost
    input_tokens    INTEGER,
    output_tokens   INTEGER,
    credits_consumed INTEGER,

    created_at      INTEGER NOT NULL,

    -- supersedes is space/item-scoped: both halves present together, the item
    -- is this row's own, and the referenced (action, space, item) tuple must
    -- really exist — so a generation chain cannot hop items or spaces.
    CHECK (truncated = 0 OR action_type = 'inference'),
    CHECK (resumable = 0 OR truncated = 1),
    CHECK ((supersedes_action_id IS NULL) = (supersedes_item_id IS NULL)),
    CHECK (supersedes_item_id IS NULL OR supersedes_item_id = item_id),
    FOREIGN KEY (supersedes_action_id, space_id, supersedes_item_id)
        REFERENCES action (id, space_id, item_id),
    -- ON UPDATE CASCADE carries task 36's in-place promotion: an agent
    -- is promoted to a global identity by flipping scope 'space' →
    -- 'global' on the SAME participant row, and the pinned echo on
    -- every past action follows declaratively rather than by an
    -- app-layer rewrite. This is legitimate, not a forensics edit: the
    -- echo is a constraint device (its job — "authored by a
    -- template-owned participant is unrepresentable" — holds just as
    -- well afterwards), while participant_id, the actual identity in
    -- the trail, never mutates. Proven under this turso build by
    -- `turso_enforcement_smoke` case (e).
    FOREIGN KEY (participant_id, participant_scope)
        REFERENCES participant (id, scope) ON UPDATE CASCADE
);

CREATE INDEX idx_action_space ON action (space_id, created_at);
CREATE INDEX idx_action_participant ON action (participant_id);
CREATE INDEX idx_action_type ON action (action_type);
CREATE INDEX idx_action_item ON action (space_id, item_id);
CREATE INDEX idx_action_status ON action (status)
    WHERE status != 'complete';

-- Linear generation chain: each generation has at most one
-- successor, so an item's tip (current generation) is unique.
CREATE UNIQUE INDEX idx_one_successor_per_action
    ON action (supersedes_action_id)
    WHERE supersedes_action_id IS NOT NULL;

-- One gen-0 per item: together with the one-successor index above,
-- an item's tip is provably unique — item_current can never yield
-- two rows for one item (which would duplicate posts in every
-- resolved view and double edges in the item-tip threading joins).
CREATE UNIQUE INDEX idx_one_root_per_item
    ON action (space_id, item_id)
    WHERE supersedes_action_id IS NULL;

-- Parent key for space-scoped supersedes and memory root FKs.
CREATE UNIQUE INDEX idx_action_id_space_item ON action (id, space_id, item_id);

-- Parent key for space (parent_action_id, parent_space_id) → action.
CREATE UNIQUE INDEX idx_action_id_space ON action (id, space_id);

-- ============================================================
-- Action antecedent: the causal graph (a DAG). Every edge points
-- at a temporally prior, already-existing action (its
-- antecedent) — directed and backward, the dual of consequent_tree.
--
-- relation classifies the edge — deliberately minimal, just the
-- structural distinction:
--   reply       structural thread parent (indentation). At most
--               ONE per action (idx_one_reply_parent); roots have
--               none. This is the tree-render key.
--   reference   any non-structural link: a plain backlink, an
--               inline quote (carries range_start/range_end), or
--               an embed (carries content_block_id). The
--               specializer columns disambiguate the kind, so the
--               schema needs no separate quote/transclude values.
--               (Re-expand the enum if a kind ever gains a
--               ramification outside the referring action's content.)
--
-- PK is (action_id, ordinal) — NOT (action_id, antecedent) — so
-- one action may reference the same antecedent multiple times
-- with different ranges/annotations (multi-passage quote).
-- ordinal is the stable order of an action's outgoing edges.
-- ============================================================
CREATE TABLE action_antecedent (
    action_id               TEXT NOT NULL REFERENCES action(id),
    antecedent_action_id    TEXT NOT NULL REFERENCES action(id),
    ordinal                 INTEGER NOT NULL,

    relation                TEXT NOT NULL DEFAULT 'reply' CHECK (relation IN (
                                'reply', 'reference'
                            )),

    content_block_id        TEXT REFERENCES content_block(id),
    range_start             INTEGER,
    range_end               INTEGER,
    -- What the author wrote about the passage.
    annotation              TEXT,
    -- On a delegation's report: how the delegated conversation stopped
    -- (DelegationEnd's stored form). NULL on every other edge.
    delegation_end          TEXT,

    PRIMARY KEY (action_id, ordinal),

    CHECK (action_id != antecedent_action_id),
    CHECK (
        (range_start IS NULL AND range_end IS NULL)
        OR
        (range_start IS NOT NULL AND range_end IS NOT NULL
         AND range_start >= 0 AND range_end > range_start)
    )
);

CREATE INDEX idx_action_antecedent_reverse
    ON action_antecedent (antecedent_action_id);

-- At most one structural thread parent per action.
CREATE UNIQUE INDEX idx_one_reply_parent
    ON action_antecedent (action_id)
    WHERE relation = 'reply';

-- ============================================================
-- Content block: the typed payload of an action.
-- ============================================================
CREATE TABLE content_block (
    id              TEXT PRIMARY KEY,          -- UUIDv7
    action_id       TEXT NOT NULL REFERENCES action(id),
    ordinal         INTEGER NOT NULL,

    block_type      TEXT NOT NULL CHECK (block_type IN (
                        'text',
                        'thinking',
                        'tool_use',
                        'tool_result',
                        'image',
                        'document',
                        'code',
                        'error'
                    )),

    text_content    TEXT,
    data            TEXT,                      -- JSON
    media_type      TEXT,
    media_data      BLOB,

    tool_name       TEXT,
    tool_call_id    TEXT,

    -- A turn's output item is one block. A message's place in its turn, as
    -- its model gave it; NULL on everything else, and where none was given.
    phase           TEXT CHECK (
                        phase IS NULL OR (block_type = 'text'
                            AND phase IN ('commentary', 'final_answer'))),
    -- The namespace a call names its tool in.
    tool_namespace  TEXT CHECK (
                        tool_namespace IS NULL OR block_type = 'tool_use'),
    -- How the model split this block's text into tokens
    -- (eidola_common::items::TokenLengths), where its text alone does not
    -- say. Of this text only: changing the text forgets them.
    token_lengths   TEXT CHECK (
                        token_lengths IS NULL
                        OR block_type IN ('text', 'thinking', 'tool_use')),

    UNIQUE (action_id, ordinal),

    -- Per-type invariants
    CHECK (
        (block_type IN ('text', 'thinking', 'code', 'error')
            AND text_content IS NOT NULL
            AND media_data IS NULL
            AND tool_name IS NULL
            AND tool_call_id IS NULL)
        OR
        (block_type = 'tool_use'
            AND tool_name IS NOT NULL
            AND tool_call_id IS NOT NULL
            AND media_data IS NULL)
        OR
        (block_type = 'tool_result'
            AND tool_call_id IS NOT NULL
            AND tool_name IS NULL
            AND media_data IS NULL)
        OR
        (block_type IN ('image', 'document')
            AND media_type IS NOT NULL
            AND media_data IS NOT NULL
            AND tool_name IS NULL
            AND tool_call_id IS NULL)
    )
);

CREATE INDEX idx_content_block_tool
    ON content_block (tool_name)
    WHERE tool_name IS NOT NULL;

CREATE INDEX idx_content_block_type
    ON content_block (block_type);

CREATE TRIGGER content_block_forget_token_lengths
AFTER UPDATE OF text_content, data ON content_block
WHEN OLD.text_content IS NOT NEW.text_content OR OLD.data IS NOT NEW.data
BEGIN
    UPDATE content_block SET token_lengths = NULL WHERE id = NEW.id;
END;

-- ============================================================
-- Draft: a reply the person is writing and has not posted.
--
-- Deliberately not an `action`. An action is part of the
-- conversation: it enters the tree, model context, search and the
-- Record's links, and it is what proves a space was used. A draft
-- is none of those until it is posted, and the transaction that
-- writes the post deletes the draft it came from.
--
-- A draft does NOT stamp `space.touched_at`: a space holding
-- nothing but drafts is still pristine, and its disposal deletes
-- them with it.
--
-- `parent_action_id` is the post the draft replies to (NULL in a
-- space with no posts). It names the generation that was current
-- when the draft was saved; readers forward it to its item's tip.
--
-- `edits_action_id` is set instead on an unsaved edit of a post: the
-- generation being revised. The transaction that writes the next
-- generation deletes every edit of the item.
-- ============================================================
CREATE TABLE draft (
    id                TEXT PRIMARY KEY,        -- UUIDv7
    space_id          TEXT NOT NULL REFERENCES space(id),
    parent_action_id  TEXT,
    body              TEXT NOT NULL,
    created_at        INTEGER NOT NULL,
    updated_at        INTEGER NOT NULL,
    edits_action_id   TEXT REFERENCES action(id),
    FOREIGN KEY (parent_action_id, space_id)
        REFERENCES action (id, space_id)
);

CREATE INDEX idx_draft_space ON draft (space_id);

-- A draft's quoted passages, in the shape the post will write them
-- to `action_antecedent`. `ordinal` is what the body's
-- `{{ embed N }}` marker names; removing a quote leaves a gap, which
-- posting compacts. The quoted text and its author are not stored:
-- both are read from the post quoted.
CREATE TABLE draft_reference (
    draft_id              TEXT NOT NULL REFERENCES draft(id),
    ordinal               INTEGER NOT NULL CHECK (ordinal >= 1),
    antecedent_action_id  TEXT NOT NULL REFERENCES action(id),
    content_block_id      TEXT REFERENCES content_block(id),
    range_start           INTEGER,
    range_end             INTEGER,
    annotation            TEXT,
    PRIMARY KEY (draft_id, ordinal),
    CHECK (
        (range_start IS NULL AND range_end IS NULL)
        OR
        (range_start IS NOT NULL AND range_end IS NOT NULL
         AND range_start >= 0 AND range_end > range_start)
    )
);

-- The quotes an unsaved edit takes off its post, by the ordinal they
-- have in `action_antecedent`.
CREATE TABLE draft_removal (
    draft_id  TEXT NOT NULL REFERENCES draft(id),
    ordinal   INTEGER NOT NULL CHECK (ordinal >= 1),
    PRIMARY KEY (draft_id, ordinal)
);

-- ============================================================
-- Open window: the desktop windows to reopen at the next launch.
--
-- Written whole whenever it changes, frontmost first. A window the
-- person closes leaves the list; one the app quit (or crashed)
-- underneath stays on it.
--
-- A space listed here is kept by the launch sweep of untouched
-- spaces. It does not otherwise hold its space: closing the last
-- window on an untouched space deletes the row with it.
--
-- The frame is in logical pixels from the top left of `display`
-- (the platform's lasting identifier for it), and is the frame a
-- maximized or fullscreen window returns to. `active_draft_id` is a
-- hint and not a foreign key: the draft may be posted or emptied
-- without the list being rewritten.
-- ============================================================
CREATE TABLE open_window (
    id               TEXT PRIMARY KEY,        -- UUIDv7
    position         INTEGER NOT NULL,
    kind             TEXT NOT NULL
                     CHECK (kind IN ('space', 'library', 'settings', 'record')),
    space_id         TEXT REFERENCES space(id),
    display          TEXT,
    x                REAL NOT NULL,
    y                REAL NOT NULL,
    width            REAL NOT NULL CHECK (width > 0),
    height           REAL NOT NULL CHECK (height > 0),
    state            TEXT NOT NULL
                     CHECK (state IN ('windowed', 'maximized', 'fullscreen')),
    active_draft_id  TEXT,
    inspector_open   INTEGER NOT NULL DEFAULT 0 CHECK (inspector_open IN (0, 1)),
    CHECK ((kind = 'space') = (space_id IS NOT NULL))
);

CREATE INDEX idx_open_window_space ON open_window (space_id);

-- ============================================================
-- Memory block: an agent's own notes (task 35).
--
-- A block IS an item: its text and its authorship live on the
-- item's action generations (action_type = 'memory'), so a
-- revision supersedes exactly like an edited post, the whole
-- history stays readable, and every revision records WHO wrote
-- it — which is what distinguishes a self-revision from a human
-- correction structurally rather than by convention.
--
-- This row carries what the generations cannot: the block's
-- identity. Ownership and scope are deliberately separate:
--
--   owner_participant_id  the agent whose memory this is — ONE
--                         owner, always, pinned by the same
--                         (id, scope) composite echo `action`
--                         uses. Blocks are never co-owned by a
--                         space, which is what makes promoting
--                         an agent to global (task 36) a no-op
--                         for its memory.
--   scope                 'core'  = load wherever the agent goes
--                         'space' = load only in `space_id`
--                         Scope is ADDRESSING, not ownership.
--   space_id              residence: the space the block is
--                         about, and where its actions live. For
--                         a space-owned agent that is always its
--                         owner space, so v1 needs no separate
--                         residence concept (task 36 adds the
--                         notebook space for a global's core
--                         blocks).
--
-- Names are unique per OWNER, not per (owner, space): the
-- `remember` tool addresses a block by name, so one namespace
-- per agent is what makes "write the name again" unambiguously
-- a revision of the same block, wherever the agent is standing.
-- ============================================================
CREATE TABLE memory_block (
    item_id              TEXT PRIMARY KEY,
    -- Generation 0 of that item. The composite FK proves the root
    -- really is an action of this item in its resident space.
    root_action_id       TEXT NOT NULL,

    owner_participant_id TEXT NOT NULL,
    owner_scope          TEXT NOT NULL CHECK (owner_scope IN ('global', 'space')),

    name                 TEXT NOT NULL,
    scope                TEXT NOT NULL CHECK (scope IN ('core', 'space')) DEFAULT 'space',
    space_id             TEXT NOT NULL REFERENCES space(id),

    created_at           INTEGER NOT NULL,
    updated_at           INTEGER NOT NULL,

    UNIQUE (owner_participant_id, name),
    FOREIGN KEY (root_action_id, space_id, item_id) REFERENCES action (id, space_id, item_id),
    -- Same cascade as `action`, and for the same reason: promoting an
    -- agent that already holds memory must not fail the FK or strand a
    -- stale echo. Memory is agent-owned, so promotion is a no-op for
    -- it — the blocks keep their owner, their names, their scope
    -- labels and their residence; only the echo moves.
    FOREIGN KEY (owner_participant_id, owner_scope)
        REFERENCES participant (id, scope) ON UPDATE CASCADE
);

CREATE INDEX idx_memory_block_owner
    ON memory_block (owner_participant_id);

CREATE INDEX idx_memory_block_space
    ON memory_block (space_id);

-- ============================================================
-- System prompt: deduplicated by hash
-- ============================================================
CREATE TABLE system_prompt (
    hash    TEXT PRIMARY KEY,
    text    TEXT NOT NULL
);

-- ============================================================
-- Context assembly: what was composed into an inference prompt
-- ============================================================
CREATE TABLE context_assembly (
    id                 TEXT PRIMARY KEY,       -- UUIDv7
    action_id          TEXT NOT NULL UNIQUE REFERENCES action(id),

    system_prompt_hash TEXT REFERENCES system_prompt(hash),

    retrieval_refs     TEXT,                   -- JSON

    total_tokens       INTEGER,
    truncation_applied INTEGER NOT NULL DEFAULT 0,

    created_at         INTEGER NOT NULL
);

-- ============================================================
-- Context assembly <-> action junction
--
-- May reference actions from ANY space. This is the mechanism
-- for cross-space context (dreaming, sub-agent results, etc.).
-- ============================================================
CREATE TABLE context_assembly_action (
    context_assembly_id TEXT NOT NULL
                        REFERENCES context_assembly(id),
    action_id           TEXT NOT NULL
                        REFERENCES action(id),
    position            INTEGER NOT NULL,

    PRIMARY KEY (context_assembly_id, action_id),
    UNIQUE (context_assembly_id, position)
);

-- ============================================================
-- Request: raw HTTP request/response pairs — every request this app
-- sends, written by the transport (`transport::record`) before it
-- leaves and finished when its exchange ends; and a proxied completion
-- refused before anything was sent (no origin, no transport).
-- ============================================================
CREATE TABLE request (
    id                TEXT PRIMARY KEY,        -- UUIDv7
    connection_id     TEXT REFERENCES connection(id),
    action_id         TEXT REFERENCES action(id),

    method            TEXT NOT NULL,
    path              TEXT NOT NULL,           -- with its query
    request_headers   TEXT,
    request_body      BLOB,

    response_status   INTEGER,
    response_headers  TEXT,
    response_body     BLOB,

    request_at        INTEGER NOT NULL,
    response_at       INTEGER,
    duration_ms       INTEGER,

    error             TEXT,

    retry_of_id       TEXT REFERENCES request(id),
    attempt_number    INTEGER NOT NULL DEFAULT 1,

    credential_nonce  TEXT REFERENCES credential(nonce),

    created_at        INTEGER NOT NULL,

    -- The configured backend this request was routed through, when the
    -- request belongs to one (chat turns; NULL for traffic that isn't
    -- addressed to a configured backend). A request that spent a credential
    -- spent one of this backend's.
    backend_id        TEXT REFERENCES backend(id),

    -- Where it went: `scheme://host[:port]` and the route it took (as
    -- `connection.transport`). NULL for a refusal nothing was sent for.
    origin            TEXT,
    transport         TEXT,

    FOREIGN KEY (backend_id, credential_nonce) REFERENCES credential(backend_id, nonce)
);

CREATE INDEX idx_request_action
    ON request (action_id)
    WHERE action_id IS NOT NULL;

CREATE INDEX idx_request_connection
    ON request (connection_id);

CREATE INDEX idx_request_credential
    ON request (credential_nonce)
    WHERE credential_nonce IS NOT NULL;

-- ============================================================
-- Prefix-cache keys: one secret per conversation lineage.
--
-- A lineage is one participant answering in one space: every
-- turn that participant takes there — on any branch, and every
-- regeneration — reads a context that shares the space's trunk,
-- so its requests share a prompt prefix. An Eidola-hosted
-- engine reuses cached computation only between requests that
-- carry the same key, so the key is what makes reuse possible
-- and also exactly what links those requests to one another.
--
-- `key_bytes` is 32 bytes from the OS CSPRNG, sent as
-- unpadded base64url (`eidola_common::engine_protocol`). It is
-- secret: it is never logged, never shown, never recorded in a
-- request row (the Record withholds it) and no control-protocol
-- verb reads it. Minted and rotated only by
-- `db::claim_prefix_cache_key`, which replaces it with a fresh
-- value when the catalog's retention says the engine can no
-- longer hold the lineage's cache — idle past `idle_ttl_secs`,
-- older than `max_age_secs` — or when it would cross a boundary:
-- a different `model` (the weights hash the turn resolved to,
-- `sha256:<hex>`, or the selection where the catalog publishes
-- none), a different `trust_domain` (the digest of the Eidola
-- backend, its endpoint and trust bundle it was minted under), or
-- a clock that ran backwards. So no key outlives the cache it
-- unlocks, and none reaches two trust domains. `backend_id` names
-- the backend whose trust domain it is, so a write to one backend
-- forgets only that backend's keys.
--
-- A key is overwritten in place before it is replaced or
-- deleted, and deleted as soon as its lineage can no longer send
-- (`db::forget_unsendable_cache_keys`).
--
-- Both timestamps are this client's clock: `created_at` is the
-- key's birth, `last_used_at` the latest instant a request's
-- body was written with it (the claim, `db::claim_prefix_cache_key`).
-- `generation` counts the lineage's keys, so a reuse stamps the
-- key it judged and never a successor that replaced it.
--
-- The `resume_*` columns are the key's **resume point**: the
-- lineage's most recent answered request under this key that asked
-- for a new assistant turn (its anchor), which is what lets its next
-- requests declare a cached prefix (`prefix_cache::ResumePoint`):
-- the SHA-256 of that request's `tools` and `messages` as sent, how
-- many messages it sent, and the prompt tokens the engine reported.
-- A request that continued an answer is never an anchor and leaves
-- it as it is. Written only against the key
-- that carried that request (`generation` and `created_at` both
-- match), all NULL until then, and cleared by every write that
-- replaces the key, so a rotated or re-minted key has nothing to
-- declare; deleted with the row. Emits nothing: no surface reads it.
--
-- No cascade. A row exists only after a turn ran in the space,
-- and a turn needs a post there, so a space the pristine reaper
-- may delete never has one; the reaper deletes any anyway
-- (see `db::discard_space_if_pristine`).
-- ============================================================
-- A user's acknowledgement of a "model updated" notice: the participant
-- `participant_id`, answering in `space_id` under the followed selection
-- `model` (canonical), was told its tag now names the weights `sha256`, and
-- dismissed it. The notice stays dismissed while the tag names those
-- weights; the next move of the tag shows it again. One row per lineage
-- and selection, overwritten by the next dismissal.
CREATE TABLE model_update_ack (
    space_id        TEXT NOT NULL REFERENCES space(id),
    participant_id  TEXT NOT NULL REFERENCES participant(id),
    model           TEXT NOT NULL,
    sha256          TEXT NOT NULL CHECK (length(sha256) = 64
                    AND sha256 NOT GLOB '*[^0-9a-f]*'),
    acknowledged_at INTEGER NOT NULL,

    PRIMARY KEY (space_id, participant_id, model)
);

CREATE TABLE prefix_cache_key (
    space_id        TEXT NOT NULL REFERENCES space(id),
    participant_id  TEXT NOT NULL REFERENCES participant(id),
    backend_id      TEXT NOT NULL REFERENCES backend(id),
    model           TEXT NOT NULL,
    trust_domain    TEXT NOT NULL,
    generation      INTEGER NOT NULL,
    key_bytes       BLOB NOT NULL CHECK (length(key_bytes) = 32),
    created_at      INTEGER NOT NULL,
    last_used_at    INTEGER NOT NULL,
    resume_prompt_digest     BLOB CHECK (resume_prompt_digest IS NULL
                             OR length(resume_prompt_digest) = 32),
    resume_message_count     INTEGER,
    resume_prompt_tokens     INTEGER,
    resume_answer_digest     BLOB CHECK (resume_answer_digest IS NULL
                             OR length(resume_answer_digest) = 32),
    resume_answer_items      INTEGER,
    resume_answer_tokens     INTEGER,

    PRIMARY KEY (space_id, participant_id),
    CHECK ((resume_prompt_digest IS NULL) = (resume_message_count IS NULL)
       AND (resume_prompt_digest IS NULL) = (resume_prompt_tokens IS NULL))
);

-- **A model change forgets the lineage's key at the write.** A
-- key belongs to the model it was minted for; checking only at
-- the next keyed claim would miss a change made through a model
-- that sends no key (A, then an unkeyed B, then A again would
-- find A's key still standing). So the write that changes a
-- participant's model, or its per-space override, deletes the
-- affected keys in the same statement — a trigger, so no door
-- can change a model and keep the key — each overwritten in
-- place first, like every other forgotten key. A participant's
-- own model change forgets its keys in every space, including
-- spaces whose override shadows it: a spurious rotation costs a
-- cache miss, a missed one a key past its model.
CREATE TRIGGER prefix_cache_key_forget_on_model
AFTER UPDATE OF model_ref ON participant
WHEN OLD.model_ref IS NOT NEW.model_ref
BEGIN
    UPDATE prefix_cache_key SET key_bytes = zeroblob(32)
     WHERE participant_id = NEW.id;
    DELETE FROM prefix_cache_key WHERE participant_id = NEW.id;
END;

CREATE TRIGGER prefix_cache_key_forget_on_model_override
AFTER UPDATE OF override_model_ref ON space_participant
WHEN OLD.override_model_ref IS NOT NEW.override_model_ref
BEGIN
    UPDATE prefix_cache_key SET key_bytes = zeroblob(32)
     WHERE space_id = NEW.space_id AND participant_id = NEW.participant_id;
    DELETE FROM prefix_cache_key
     WHERE space_id = NEW.space_id AND participant_id = NEW.participant_id;
END;


-- ############################################################
-- #  LAYER 4 — THE LOCAL INFERENCE PROXY                     #
-- ############################################################

-- ============================================================
-- Proxy settings: the singleton row describing the local
-- OpenAI-compatible surface other tools on this machine reach
-- Eidola through.
--
-- It lives here rather than in config.toml because it is
-- configuration *about destinations* — which backends may be
-- reached, whether an on-device model may be started on demand
-- — and because `proxy_backend` below needs a foreign key into
-- `backend`. config.toml is the client's preference file and
-- must resolve without the database; nothing about the proxy
-- can, since the proxy exists to serve the backend registry.
--
-- bind_address is a textual IP (an `IpAddr` at the reading end).
-- Loopback is the default and the only shape this iteration is
-- safe for: there is no TLS yet, so a non-loopback address puts
-- prompts on the wire in the clear. The surface that sets it
-- says so; nothing here refuses it.
--
-- local_exposure decides what an engine-backed backend offers:
--   loaded      only models with an engine already running
--   downloaded  every downloaded model, starting its engine on
--               the first request that names it
-- ============================================================
CREATE TABLE proxy_settings (
    id             INTEGER PRIMARY KEY CHECK (id = 1),  -- singleton
    enabled        INTEGER NOT NULL DEFAULT 0,
    bind_address   TEXT NOT NULL DEFAULT '127.0.0.1',
    bind_port      INTEGER NOT NULL DEFAULT 11437,
    local_exposure TEXT NOT NULL DEFAULT 'loaded' CHECK (
                       local_exposure IN ('loaded', 'downloaded')
                   ),
    created_at     INTEGER NOT NULL,
    updated_at     INTEGER NOT NULL
);

-- ============================================================
-- Which backends the proxy makes available. Opt-in, one row per
-- exposed backend: an empty table exposes nothing, which is the
-- honest default for a surface that can spend money.
--
-- The FK is to the soft-removable `backend` row, but the
-- exposure does not outlive a removal: `db::remove_backend`
-- deletes it in the same transaction. Removal is soft and
-- re-adding the same id *revives* the row with a whole new
-- configuration, so an exposure that survived would grant a
-- destination the reader never ticked — and while the backend
-- was gone the listing hid it, so the standing permission was
-- unseeable too. The `removed_at IS NULL` join remains, which
-- is what covers a backend merely disabled.
-- ============================================================
CREATE TABLE proxy_backend (
    backend_id  TEXT PRIMARY KEY REFERENCES backend(id),
    created_at  INTEGER NOT NULL
);

-- ============================================================
-- The API keys downstream tools authenticate to the proxy with.
--
-- **The key itself is never stored.** `key_hash` is a
-- domain-separated SHA-256 of the generated secret — the same
-- one-way shape `config::account_fingerprint` uses, and for the
-- same reason: the value is server-generated and high-entropy,
-- so a password KDF would buy nothing a hash does not already
-- give and would put its cost on every proxied request. The
-- consequence is that a key is displayed exactly once, when it
-- is generated; there is nothing on disk to show afterwards.
--
-- `prefix` is the leading characters of the key, kept so a row
-- is identifiable in a list without holding the secret.
--
-- Revocation is a soft delete: `revoked_at` keeps the row (and
-- its label) legible after the key stops working.
--
-- `auto_prompt_cache` lets the tool's requests that name no
-- `prompt_cache_key` be sent under a prefix-cache key anyway,
-- scoped by how their prompt begins (`proxy_cache`). Off by
-- default: a request that names a cache key is keyed whatever
-- this says, and one that names none is unkeyed unless the
-- reader turns this on for that tool.
--
-- `strict_fields` says what the proxy does with a member of a
-- request that Eidola's request type does not name: drop it (0,
-- the default) or refuse the request, naming the member (1).
-- ============================================================
CREATE TABLE proxy_key (
    id                 TEXT PRIMARY KEY,        -- UUIDv7
    label              TEXT NOT NULL,
    prefix             TEXT NOT NULL,
    key_hash           TEXT NOT NULL UNIQUE,
    created_at         INTEGER NOT NULL,
    last_used_at       INTEGER,
    revoked_at         INTEGER,
    auto_prompt_cache  INTEGER NOT NULL DEFAULT 0 CHECK (
                           auto_prompt_cache IN (0, 1)
                       ),
    strict_fields      INTEGER NOT NULL DEFAULT 0 CHECK (
                           strict_fields IN (0, 1)
                       )
);

CREATE INDEX idx_proxy_key_live
    ON proxy_key (key_hash)
    WHERE revoked_at IS NULL;


-- ############################################################
-- #  CONVENIENCE VIEWS                                       #
-- ############################################################

-- ============================================================
-- Credential lifecycle
-- ============================================================
CREATE VIEW credential_lifecycle AS
SELECT
    c.nonce,
    c.credits,
    c.generation,
    c.created_at,
    c.issuer_key_id,
    c.backend_id,
    -- `expired` is reached two ways. A credential with no spend begun lapses
    -- at its key's `spend_until`: no new spend may start under it. One with a
    -- spend in flight (or settled) lapses only at `accept_until`, so recovery
    -- of an interrupted spend is still attempted while the server would honour
    -- it.
    CASE
        WHEN ik.accept_until <= (strftime('%s', 'now') * 1000)
                                                    THEN 'expired'
        WHEN pc_spend.id IS NULL
             AND ik.spend_until <= (strftime('%s', 'now') * 1000)
                                                    THEN 'expired'
        WHEN pc_spend.id IS NULL                    THEN 'active'
        WHEN c_next.nonce IS NULL                   THEN 'spending'
        ELSE                                             'spent'
    END AS state,
    pc_spend.id             AS pending_spend_id,
    pc_spend.spend_amount   AS spend_amount,
    c_next.nonce            AS successor_nonce
FROM credential c
JOIN issuer_key ik
    ON  ik.backend_id = c.backend_id
    AND ik.id = c.issuer_key_id
LEFT JOIN pre_credential pc_spend
    ON  pc_spend.credential_nonce = c.nonce
    AND pc_spend.type = 'refund'
LEFT JOIN credential c_next
    ON  c_next.pre_credential_id = pc_spend.id;

-- ============================================================
-- Item current: the tip (current generation) of each item —
-- the action no other action supersedes.
-- ============================================================
CREATE VIEW item_current AS
SELECT
    a.space_id,
    a.item_id,
    a.id          AS current_action_id
FROM action a
WHERE NOT EXISTS (
    SELECT 1 FROM action s WHERE s.space_id = a.space_id AND s.supersedes_action_id = a.id
);

-- ============================================================
-- Action resolved: annotates each action with its generation
-- state. (Origin-dereferencing is gone — content and cost now
-- always live on the action itself.) is_current = 1 iff this
-- action is its item's tip generation. generation is *derived*
-- (depth in the same space's supersedes chain), not stored;
-- the supersedes chain is the source of truth.
-- ============================================================
CREATE VIEW action_resolved AS
SELECT
    a.id                AS action_id,
    a.space_id,
    a.participant_id,
    a.action_type,
    a.status,
    a.intent,
    a.item_id,
    a.supersedes_action_id,
    a.model,
    a.input_tokens,
    a.output_tokens,
    a.credits_consumed,
    a.truncated,
    a.created_at,
    -- Walk only this action's predecessors, so reading one space need not
    -- enumerate the generation chains of every other space in the profile.
    (WITH RECURSIVE predecessors (action_id, supersedes_action_id, depth) AS (
        SELECT a.id, a.supersedes_action_id, 0
        UNION ALL
        SELECT p.id, p.supersedes_action_id, chain.depth + 1
        FROM action p
        JOIN predecessors chain ON p.id = chain.supersedes_action_id
        WHERE p.space_id = a.space_id AND p.item_id = a.item_id
    )
    SELECT MAX(depth) FROM predecessors) AS generation,
    CASE WHEN NOT EXISTS (
        SELECT 1 FROM action s WHERE s.space_id = a.space_id AND s.supersedes_action_id = a.id
    ) THEN 1 ELSE 0 END AS is_current
FROM action a;

-- ============================================================
-- Action detail: resolved action + content blocks, flattened
-- ============================================================
CREATE VIEW action_detail AS
SELECT
    ar.action_id,
    ar.space_id,
    ar.participant_id,
    p.kind              AS participant_kind,
    p.label             AS participant_label,
    ar.action_type,
    ar.status,
    ar.intent,
    ar.model,
    ar.credits_consumed,
    ar.item_id,
    ar.generation,
    ar.is_current,
    ar.created_at,
    cb.ordinal          AS block_ordinal,
    cb.block_type,
    cb.text_content,
    cb.data             AS block_data,
    cb.tool_name,
    cb.tool_call_id
FROM action_resolved ar
JOIN participant p ON p.id = ar.participant_id
LEFT JOIN content_block cb ON cb.action_id = ar.action_id
ORDER BY ar.created_at, cb.ordinal;

-- ============================================================
-- Space history: actions in a space, with drafts filtered out.
-- No lineage walking — spaces are self-contained. Includes all
-- generations; consumers resolve to the current tip per item
-- (item_current) for the default view, and join action_resolved
-- if they need the derived generation number.
-- ============================================================
CREATE VIEW space_history AS
SELECT
    a.id                AS action_id,
    a.space_id,
    a.participant_id,
    a.action_type,
    a.status,
    a.intent,
    a.item_id,
    a.created_at
FROM action a
WHERE a.status IN ('complete', 'cancelled')
ORDER BY a.created_at ASC;

-- ============================================================
-- Consequent tree: transitive closure of the antecedent graph
-- ============================================================
CREATE VIEW consequent_tree AS
WITH RECURSIVE descendants (root_action_id, action_id, depth) AS (
    SELECT id, id, 0 FROM action
    UNION ALL
    SELECT d.root_action_id, ap.action_id, d.depth + 1
    FROM descendants d
    JOIN action_antecedent ap ON ap.antecedent_action_id = d.action_id
    WHERE d.depth < 50
)
SELECT
    d.root_action_id,
    d.action_id,
    d.depth,
    a.space_id,
    a.participant_id,
    a.action_type,
    a.status,
    a.intent,
    a.credits_consumed,
    a.created_at
FROM descendants d
JOIN action a ON a.id = d.action_id
WHERE d.depth > 0;

-- ============================================================
-- Spend trail: credential -> request -> action -> space
--
-- A request row names its first input's credential; a request
-- with two inputs reaches the second through their shared
-- `spend_group`, so every input of a request shows its request.
-- ============================================================
CREATE VIEW spend_trail AS
SELECT
    cl.nonce            AS credential_nonce,
    cl.spend_amount,
    cl.state            AS credential_state,
    r.id                AS request_id,
    r.method,
    r.path,
    r.request_at,
    r.duration_ms,
    r.attempt_number,
    a.id                AS action_id,
    a.action_type,
    a.model,
    a.credits_consumed,
    a.intent,
    s.id                AS space_id,
    s.title             AS space_title,
    s.linkability
FROM credential_lifecycle cl
JOIN pre_credential pc_input ON pc_input.id = cl.pending_spend_id
JOIN pre_credential pc_group ON pc_group.spend_group = pc_input.spend_group
                            AND pc_group.type = 'refund'
JOIN request r        ON r.credential_nonce = pc_group.credential_nonce
LEFT JOIN action a    ON a.id = r.action_id
LEFT JOIN space s     ON s.id = a.space_id
WHERE cl.state IN ('spending', 'spent');
