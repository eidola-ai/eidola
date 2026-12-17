-- A database as v0.1.0 and v0.1.1 wrote it: at least one row in every table of
-- `migrations/0000_v0.1.0.sql`, for the migration tests to carry forward.
-- (`billing_protocol`'s only row is the anchor's own.)
BEGIN;

INSERT INTO account (id, secret_hash, stripe_customer_id, billing_state, billing_close_requested_at) VALUES
    ('00000000-0000-0000-0000-00000000000a', repeat('a', 64), 'cus_a', 'open', NULL),
    ('00000000-0000-0000-0000-00000000000b', repeat('b', 64), NULL, 'closing', '2026-11-02T00:00:00Z');
INSERT INTO required_document_version (document, version, sha256, url) VALUES
    ('terms_of_service', 1, repeat('1', 64), 'https://example.test/terms'),
    ('privacy_policy', 1, repeat('2', 64), 'https://example.test/privacy');
INSERT INTO account_acceptance (account_id, document, version, sha256) VALUES
    ('00000000-0000-0000-0000-00000000000a', 'terms_of_service', 1, repeat('1', 64));

INSERT INTO issuer_key (id, private_key_enc, public_key, domain_separator, issue_from, issue_until, accept_until)
SELECT encode(sha256(k), 'hex'), '\x01', k, 'domain', f, f + interval '30 days', f + interval '60 days'
FROM (VALUES ('\x0a'::BYTEA, '2026-11-01T00:00:00Z'::TIMESTAMPTZ),
             ('\x0b'::BYTEA, '2026-12-01T00:00:00Z'::TIMESTAMPTZ)) AS keys(k, f);
INSERT INTO nullifier (issuer_key_id, value, refund_token) VALUES
    (encode(sha256('\x0a'), 'hex'), '\x01', '\x02'),
    (encode(sha256('\x0a'), 'hex'), '\x03', NULL);
INSERT INTO engine_placement (model_id, deployment, base_url) VALUES
    ('model', repeat('c', 64), 'https://engine.example.test');

INSERT INTO billing_operation (id, account_id, kind, actor, reason) VALUES
    ('00000000-0000-0000-0000-000000000001', '00000000-0000-0000-0000-00000000000a', 'purchase', 'accounts', 'bought'),
    ('00000000-0000-0000-0000-000000000002', '00000000-0000-0000-0000-00000000000a', 'refund', 'support', 'asked'),
    ('00000000-0000-0000-0000-000000000003', '00000000-0000-0000-0000-00000000000a', 'dispute', 'worker', 'disputed');
INSERT INTO billing_purchase (id, account_id, operation_id, charge_id, payment_intent, currency, paid_minor, credits, expires_at, purchased_at, kind) VALUES
    ('purchase', '00000000-0000-0000-0000-00000000000a', '00000000-0000-0000-0000-000000000001',
     'ch_1', 'pi_1', 'usd', 1000, 1000, '2027-11-01T00:00:00Z', '2026-11-01T00:00:00Z', 'purchase');
INSERT INTO credit_ledger (id, account_id, delta, reason, stripe_event_id, stripe_payment_intent, expires_at, purchase_id, billing_operation_id, credential_key_id, credential_credits, created_at) VALUES
    ('00000000-0000-0000-0000-000000000011', '00000000-0000-0000-0000-00000000000a', 1000, 'purchase',
     'evt_1', 'pi_1', '2027-11-01T00:00:00Z', 'purchase', '00000000-0000-0000-0000-000000000001', NULL, NULL, '2026-11-01T00:00:01Z'),
    ('00000000-0000-0000-0000-000000000012', '00000000-0000-0000-0000-00000000000a', -300, 'credential_issuance',
     NULL, NULL, '2027-11-01T00:00:00Z', 'purchase', NULL, encode(sha256('\x0a'), 'hex'), 300, '2026-11-01T00:00:02Z'),
    ('00000000-0000-0000-0000-000000000013', '00000000-0000-0000-0000-00000000000a', -100, 'dispute_clawback',
     NULL, NULL, '2027-11-01T00:00:00Z', 'purchase', '00000000-0000-0000-0000-000000000003', NULL, NULL, '2026-11-01T00:00:03Z');
INSERT INTO credential_issuance (account_id, idempotency_key, request_digest, issuer_key_id, credits, issuance_id) VALUES
    ('00000000-0000-0000-0000-00000000000a', sha256('\x01'), sha256('\x02'), encode(sha256('\x0a'), 'hex'), 300,
     '00000000-0000-0000-0000-000000000021');
INSERT INTO credential_issuance_allocation (issuance_id, account_id, issuer_key_id, ledger_entry_id) VALUES
    ('00000000-0000-0000-0000-000000000021', '00000000-0000-0000-0000-00000000000a',
     encode(sha256('\x0a'), 'hex'), '00000000-0000-0000-0000-000000000012');

INSERT INTO billing_refund_operation (id, purchase_id, credits, amount_minor, state, refund_id, submitted_at) VALUES
    ('00000000-0000-0000-0000-000000000002', 'purchase', 50, 50, 'succeeded', 're_1', '2026-11-03T00:00:00Z');
INSERT INTO billing_external_refund (operation_id, reference, actor) VALUES
    ('00000000-0000-0000-0000-000000000002', 'wire-1', 'support');
INSERT INTO billing_refund_observation (id, account_id, charge_id, amount_minor, currency, status, operation_id) VALUES
    ('re_1', '00000000-0000-0000-0000-00000000000a', 'ch_1', 50, 'usd', 'succeeded', '00000000-0000-0000-0000-000000000002');
INSERT INTO billing_unmatched_observation (account_id, kind, id, charge_id, amount_minor, currency, status, reason) VALUES
    ('00000000-0000-0000-0000-00000000000a', 'refund', 're_2', 'ch_2', 10, 'usd', 'succeeded', 'no purchase');
INSERT INTO billing_dispute (id, purchase_id, operation_id, amount_minor, status, target_minor) VALUES
    ('dp_1', 'purchase', '00000000-0000-0000-0000-000000000003', 100, 'needs_response', 100);
INSERT INTO billing_dispute_effect (ledger_id, dispute_id, purchase_id, credits, cash_minor) VALUES
    ('00000000-0000-0000-0000-000000000013', 'dp_1', 'purchase', 100, 100);
INSERT INTO billing_event (id, kind, object_id, completed_generation, completed_at) VALUES
    ('evt_1', 'charge.succeeded', 'ch_1', 1, '2026-11-01T00:00:02Z'),
    ('evt_2', 'charge.refunded', 'ch_1', 0, NULL);

COMMIT;
