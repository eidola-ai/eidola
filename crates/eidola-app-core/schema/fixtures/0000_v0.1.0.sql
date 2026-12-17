-- A profile as v0.1.0 and v0.1.1 wrote it: at least one row in every table of
-- `migrations/0000_v0.1.0.sql`, for the migration tests to carry forward.

INSERT INTO backend (id, kind, display_name, enabled, base_url, api_key, transport, role, created_at, updated_at) VALUES
    ('eidola', 'eidola', 'Eidola', 1, 'https://gateway.example', NULL, 'default', 'gateway', 1, 1),
    ('node', 'eidola', 'My node', 1, 'https://node.example', NULL, 'direct', 'engine', 2, 2),
    ('local', 'local', 'Local', 1, NULL, NULL, 'direct', NULL, 1, 1),
    ('other', 'openai', 'Another server', 0, 'https://other.example/v1', 'sk-x', 'tor', NULL, 3, 4);
INSERT INTO backend_account (backend_id, account_id, account_secret, domain_separator, updated_at)
    VALUES ('eidola', 'acct-1', 's3cret', 'domain', 5);
INSERT INTO backend_engine_token (backend_id, token, updated_at) VALUES ('node', 'node-token', 5);
INSERT INTO network_settings (id, transport, socks_preset, socks_preset_countries, socks_refreshed_at, updated_at)
    VALUES (1, 'socks5h', 'mullvad', '["se"]', 6, 6);
INSERT INTO socks_proxy (host, port, username, password, provider, created_at) VALUES
    ('proxy.example', 1080, 'user', 'it''s a password', NULL, 6),
    ('se.mullvad.example', 1080, NULL, NULL, 'mullvad', 6);

INSERT INTO issuer_key (backend_id, id, params_hash, public_key_data, params_data, spend_until, accept_until, created_at)
    VALUES ('eidola', 'key-1', 'params', x'01', x'02', 100, 200, 10);
INSERT INTO issuer_key_epoch (backend_id, scope, epoch, issuer_key_id, first_seen)
    VALUES ('eidola', 'https://gateway.example', 7, 'key-1', 10);
INSERT INTO spend_group (id, backend_id, created_at) VALUES ('group-1', 'eidola', 12);
INSERT INTO pre_credential (id, backend_id, type, issuer_key_id, data, credits, idempotency_key, issuance_request, account_id, created_at) VALUES
    ('issued', 'eidola', 'issuance', 'key-1', x'03', 500, zeroblob(32), x'04', 'acct-1', 11),
    ('pending', 'eidola', 'issuance', 'key-1', x'05', 250, randomblob(32), x'06', 'acct-1', 13);
INSERT INTO credential (nonce, backend_id, pre_credential_id, issuer_key_id, data, credits, generation, created_at)
    VALUES ('spent', 'eidola', 'issued', 'key-1', x'07', 500, 0, 11);
INSERT INTO pre_credential (id, backend_id, type, credential_nonce, issuer_key_id, data, spend_amount, spend_proof_data, spend_group, created_at)
    VALUES ('refund', 'eidola', 'refund', 'spent', 'key-1', x'08', 40, x'09', 'group-1', 12);
INSERT INTO credential (nonce, backend_id, pre_credential_id, issuer_key_id, data, credits, generation, created_at)
    VALUES ('unspent', 'eidola', 'refund', 'key-1', x'0a', 460, 1, 12);

INSERT INTO local_model (slug, display_name, origin, source, root, locator, path, sha256, size_bytes, mtime_ms, source_url, added_at, updated_at) VALUES
    ('small', 'Small', 'managed', 'download', '/models', 'small.gguf', '/models/small.gguf',
     'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 10, 1, 'https://models.example/small.gguf', 1, 1),
    ('mine', 'Mine', 'external', 'file', NULL, '/home/me/mine.gguf', '/home/me/mine.gguf',
     'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb', 20, 2, NULL, 2, 2);
INSERT INTO local_model_folder (path, added_at) VALUES ('/home/me/models', 2);

INSERT INTO space (id, title, linkability, created_at, touched_at) VALUES ('home', 'Home', 'unlinked', 20, 30);
INSERT INTO space_capability (space_id, name, config) VALUES ('home', 'spawn', '{"depth":1}');
INSERT INTO space_template (id, title, cascade_limit, router_model, created_at) VALUES ('template', 'Mine', 4, 'small', 20);
INSERT INTO participant (id, scope, owner_space_id, owner_template_id, kind, label, model_ref, system_prompt, notify_policy, role, created_at) VALUES
    ('user', 'global', NULL, NULL, 'human', 'User', NULL, NULL, 'explicit', 'owner', 20),
    ('helper', 'global', NULL, NULL, 'agent', 'Helper', 'model-a', 'Help.', 'all', 'member', 20),
    ('guest', 'space', 'home', NULL, 'agent', 'Guest', 'model-b', NULL, 'human', 'member', 20),
    ('seat', 'template', NULL, 'template', 'agent', 'Seat', 'model-a', NULL, 'human', 'member', 20);
INSERT INTO space_participant (space_id, participant_id, participant_scope, override_label, role, joined_at) VALUES
    ('home', 'user', 'global', NULL, 'owner', 20),
    ('home', 'helper', 'global', 'Helper here', 'member', 20);
INSERT INTO space_template_participant (template_id, participant_id, participant_scope, joined_at)
    VALUES ('template', 'helper', 'global', 20);
INSERT INTO space (id, title, linkability, notebook_owner_participant_id, created_at)
    VALUES ('notebook', NULL, 'unlinked', 'helper', 21);

INSERT INTO action (id, space_id, participant_id, participant_scope, item_id, action_type, created_at) VALUES
    ('ask', 'home', 'user', 'global', 'ask', 'user_input', 22),
    ('note', 'notebook', 'helper', 'global', 'note', 'memory', 24);
INSERT INTO action (id, space_id, participant_id, participant_scope, item_id, action_type, status, truncated, resumable, model, model_sha256, input_tokens, output_tokens, credits_consumed, created_at)
    VALUES ('answer', 'home', 'guest', 'space', 'answer', 'inference', 'complete', 1, 1, 'model-b',
            'cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc', 5, 6, 40, 23);
INSERT INTO action (id, space_id, participant_id, participant_scope, item_id, supersedes_action_id, supersedes_item_id, action_type, created_at)
    VALUES ('answer-2', 'home', 'guest', 'space', 'answer', 'answer', 'answer', 'inference', 25);
INSERT INTO content_block (id, action_id, ordinal, block_type, text_content, media_type, media_data, tool_name, tool_call_id) VALUES
    ('ask-text', 'ask', 0, 'text', 'What''s new? -- nothing;', NULL, NULL, NULL, NULL),
    ('ask-image', 'ask', 1, 'image', NULL, 'image/png', x'89504e47', NULL, NULL),
    ('answer-text', 'answer', 0, 'text', 'Not much.', NULL, NULL, NULL, NULL),
    ('answer-tool', 'answer', 1, 'tool_use', NULL, NULL, NULL, 'search', 'call-1'),
    ('note-text', 'note', 0, 'text', 'Remember this.', NULL, NULL, NULL, NULL);
INSERT INTO action_antecedent (action_id, antecedent_action_id, ordinal, relation, content_block_id, range_start, range_end) VALUES
    ('answer', 'ask', 0, 'reply', NULL, NULL, NULL),
    ('answer', 'note', 1, 'reference', 'note-text', 0, 8);
INSERT INTO memory_block (item_id, root_action_id, owner_participant_id, owner_scope, name, scope, space_id, created_at, updated_at)
    VALUES ('note', 'note', 'helper', 'global', 'plan', 'core', 'notebook', 24, 24);
INSERT INTO space (id, parent_space_id, parent_action_id, parent_answer_item_id, title, linkability, created_at, archived_at)
    VALUES ('branch', 'home', 'ask', 'answer', 'A branch', 'linked', 26, 27);
INSERT INTO system_prompt (hash, text) VALUES ('prompt', 'Help.');
INSERT INTO context_assembly (id, action_id, system_prompt_hash, total_tokens, created_at)
    VALUES ('assembly', 'answer', 'prompt', 5, 23);
INSERT INTO context_assembly_action (context_assembly_id, action_id, position) VALUES ('assembly', 'ask', 0);
INSERT INTO model_update_ack (space_id, participant_id, model, sha256, acknowledged_at)
    VALUES ('home', 'guest', 'model-b', 'cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc', 23);
INSERT INTO prefix_cache_key (space_id, participant_id, backend_id, model, trust_domain, generation, key_bytes, created_at, last_used_at)
    VALUES ('home', 'guest', 'eidola', 'model-b', 'domain', 1, randomblob(32), 23, 23);

INSERT INTO provider (id, name, kind, created_at) VALUES ('provider', 'Eidola', 'inference', 1);
INSERT INTO attestation (hash, doc, created_at) VALUES ('attestation', x'0b', 1);
INSERT INTO connection (id, provider_id, base_url, transport, attestation_hash, opened_at, closed_at, created_at) VALUES
    ('attested', 'provider', 'https://gateway.example', 'tor', 'attestation', 1, 2, 1),
    ('plain', 'provider', 'https://accounts.example', 'clearnet', NULL, 1, NULL, 1);
INSERT INTO request (id, connection_id, action_id, method, path, request_headers, request_body, response_status, response_body, request_at, response_at, credential_nonce, created_at, backend_id) VALUES
    ('r-attested', 'attested', 'answer', 'POST', '/v1/chat/completions', '[]', x'7b7d', 200, x'7b7d', 22, 23, 'spent', 22, 'eidola'),
    ('r-plain', 'plain', NULL, 'GET', '/v1/models', NULL, NULL, 200, x'5b5d', 22, 23, NULL, 22, 'eidola');
INSERT INTO request (id, method, path, error, retry_of_id, attempt_number, request_at, created_at)
    VALUES ('r-none', 'POST', '/v1/chat/completions', 'no route', 'r-plain', 2, 24, 24);

INSERT INTO proxy_settings (id, enabled, created_at, updated_at) VALUES (1, 1, 1, 1);
INSERT INTO proxy_backend (backend_id, created_at) VALUES ('eidola', 1);
INSERT INTO proxy_key (id, label, prefix, key_hash, created_at, last_used_at, revoked_at, auto_prompt_cache) VALUES
    ('live', 'editor', 'eid_a', 'h-live', 1, 5, NULL, 1),
    ('gone', 'old', 'eid_b', 'h-gone', 2, NULL, 9, 0);
