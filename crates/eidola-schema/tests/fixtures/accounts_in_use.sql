-- Accounts in use, at the schema of `migrations/0000_v0.1.0.sql`, with times
-- relative to when it is loaded: purchases spent across lots, one expired;
-- issuances under a key retired past its retention and under the key issuing
-- now, and spends under both; a lost dispute that clawed back credits at the
-- lot's price and left a fractional debt; and a closing account with refunds
-- in and outside Stripe. Loaded after `0000_v0.1.0.sql` in this directory,
-- whose rows it leaves alone.
BEGIN;

-- Retired a week ago, issuing now, and issuing next.
INSERT INTO issuer_key (id, private_key_enc, public_key, domain_separator, issue_from, issue_until, accept_until)
SELECT encode(sha256(k), 'hex'), '\x01', k, 'domain', now() + f, now() + u, now() + a
FROM (VALUES ('\x1a'::BYTEA, interval '-15 days', interval '-8 days', interval '-7 days'),
             ('\x1b'::BYTEA, interval '-1 day', interval '6 days', interval '7 days'),
             ('\x1c'::BYTEA, interval '6 days', interval '13 days', interval '14 days')) AS keys(k, f, u, a);
INSERT INTO nullifier (issuer_key_id, value, refund_token)
SELECT encode(sha256(k), 'hex'), sha256(k || int4send(n)), CASE WHEN n % 2 = 0 THEN '\x02'::BYTEA END
FROM (VALUES ('\x1a'::BYTEA), ('\x1b'::BYTEA)) AS keys(k), generate_series(1, 20) AS n;

INSERT INTO account (id, secret_hash, stripe_customer_id, billing_state, billing_close_requested_at, created_at) VALUES
    ('00000000-0000-0000-0000-0000000000a1', repeat('1', 64), 'cus_a1', 'open', NULL, now() - interval '40 days'),
    ('00000000-0000-0000-0000-0000000000b1', repeat('2', 64), 'cus_b1', 'open', NULL, now() - interval '10 days'),
    ('00000000-0000-0000-0000-0000000000c1', repeat('3', 64), 'cus_c1', 'closing', now() - interval '1 day', now() - interval '30 days');
INSERT INTO account_acceptance (account_id, document, version, sha256) VALUES
    ('00000000-0000-0000-0000-0000000000a1', 'terms_of_service', 1, repeat('1', 64)),
    ('00000000-0000-0000-0000-0000000000a1', 'privacy_policy', 1, repeat('2', 64));

INSERT INTO billing_operation (id, account_id, kind, actor, reason) VALUES
    ('00000000-0000-0000-0000-0000000001a0', '00000000-0000-0000-0000-0000000000a1', 'purchase', 'worker', 'checkout'),
    ('00000000-0000-0000-0000-0000000001a1', '00000000-0000-0000-0000-0000000000a1', 'purchase', 'worker', 'checkout'),
    ('00000000-0000-0000-0000-0000000001a2', '00000000-0000-0000-0000-0000000000a1', 'purchase', 'worker', 'checkout'),
    ('00000000-0000-0000-0000-0000000001b1', '00000000-0000-0000-0000-0000000000b1', 'purchase', 'worker', 'checkout'),
    ('00000000-0000-0000-0000-0000000002b1', '00000000-0000-0000-0000-0000000000b1', 'dispute', 'worker', 'verified payment dispute'),
    ('00000000-0000-0000-0000-0000000001c1', '00000000-0000-0000-0000-0000000000c1', 'purchase', 'worker', 'checkout'),
    ('00000000-0000-0000-0000-0000000003c1', '00000000-0000-0000-0000-0000000000c1', 'refund', 'support', 'unused credits'),
    ('00000000-0000-0000-0000-0000000003c2', '00000000-0000-0000-0000-0000000000c1', 'refund', 'support', 'paid by wire');
INSERT INTO billing_purchase (id, account_id, operation_id, charge_id, payment_intent, currency, paid_minor, credits, expires_at, purchased_at, kind) VALUES
    ('cs_a0', '00000000-0000-0000-0000-0000000000a1', '00000000-0000-0000-0000-0000000001a0', 'ch_a0', 'pi_a0', 'usd', 300, 300, now() - interval '10 days', now() - interval '40 days', 'purchase'),
    ('cs_a1', '00000000-0000-0000-0000-0000000000a1', '00000000-0000-0000-0000-0000000001a1', 'ch_a1', 'pi_a1', 'usd', 1000, 1000, now() + interval '10 days', now() - interval '20 days', 'purchase'),
    ('in_a2', '00000000-0000-0000-0000-0000000000a1', '00000000-0000-0000-0000-0000000001a2', 'ch_a2', 'pi_a2', 'usd', 500, 2000, now() + interval '25 days', now() - interval '5 days', 'subscription_renewal'),
    ('cs_b1', '00000000-0000-0000-0000-0000000000b1', '00000000-0000-0000-0000-0000000001b1', 'ch_b1', 'pi_b1', 'usd', 999, 1000, now() + interval '20 days', now() - interval '10 days', 'purchase'),
    ('cs_c1', '00000000-0000-0000-0000-0000000000c1', '00000000-0000-0000-0000-0000000001c1', 'ch_c1', 'pi_c1', 'eur', 2000, 2000, now() + interval '30 days', now() - interval '30 days', 'purchase');

-- Lots, debits and adjustments, each at a time of its own.
INSERT INTO credit_ledger (id, account_id, delta, reason, stripe_event_id, expires_at, purchase_id, billing_operation_id, credential_key_id, credential_credits, memo, created_at) VALUES
    ('00000000-0000-0000-0000-0000000010a0', '00000000-0000-0000-0000-0000000000a1', 300, 'purchase', 'evt_a0', now() - interval '10 days', 'cs_a0', '00000000-0000-0000-0000-0000000001a0', NULL, NULL, NULL, now() - interval '40 days'),
    ('00000000-0000-0000-0000-0000000010a1', '00000000-0000-0000-0000-0000000000a1', 1000, 'purchase', 'evt_a1', now() + interval '10 days', 'cs_a1', '00000000-0000-0000-0000-0000000001a1', NULL, NULL, NULL, now() - interval '20 days'),
    ('00000000-0000-0000-0000-0000000010a2', '00000000-0000-0000-0000-0000000000a1', 250, 'manual_adjustment', NULL, NULL, NULL, NULL, NULL, NULL, 'welcome credit', now() - interval '19 days'),
    ('00000000-0000-0000-0000-0000000011a0', '00000000-0000-0000-0000-0000000000a1', -100, 'credential_issuance', NULL, now() - interval '10 days', 'cs_a0', NULL, encode(sha256('\x1a'), 'hex'), 100, NULL, now() - interval '12 days'),
    ('00000000-0000-0000-0000-0000000011a1', '00000000-0000-0000-0000-0000000000a1', -500, 'credential_issuance', NULL, now() + interval '10 days', 'cs_a1', NULL, encode(sha256('\x1a'), 'hex'), 500, NULL, now() - interval '12 days' + interval '1 second'),
    ('00000000-0000-0000-0000-0000000010a3', '00000000-0000-0000-0000-0000000000a1', 2000, 'subscription_renewal', 'evt_a2', now() + interval '25 days', 'in_a2', '00000000-0000-0000-0000-0000000001a2', NULL, NULL, NULL, now() - interval '5 days'),
    ('00000000-0000-0000-0000-0000000012a1', '00000000-0000-0000-0000-0000000000a1', -500, 'credential_issuance', NULL, now() + interval '10 days', 'cs_a1', NULL, encode(sha256('\x1b'), 'hex'), 500, NULL, now() - interval '12 hours'),
    ('00000000-0000-0000-0000-0000000012a2', '00000000-0000-0000-0000-0000000000a1', -200, 'credential_issuance', NULL, now() + interval '25 days', 'in_a2', NULL, encode(sha256('\x1b'), 'hex'), 200, NULL, now() - interval '12 hours' + interval '1 second'),
    ('00000000-0000-0000-0000-0000000010b1', '00000000-0000-0000-0000-0000000000b1', 1000, 'purchase', 'evt_b1', now() + interval '20 days', 'cs_b1', '00000000-0000-0000-0000-0000000001b1', NULL, NULL, NULL, now() - interval '10 days'),
    ('00000000-0000-0000-0000-0000000011b1', '00000000-0000-0000-0000-0000000000b1', -900, 'credential_issuance', NULL, now() + interval '20 days', 'cs_b1', NULL, encode(sha256('\x1b'), 'hex'), 900, NULL, now() - interval '9 days'),
    ('00000000-0000-0000-0000-0000000013b1', '00000000-0000-0000-0000-0000000000b1', -100, 'dispute_clawback', NULL, now() + interval '20 days', 'cs_b1', '00000000-0000-0000-0000-0000000002b1', NULL, NULL, NULL, now() - interval '2 days'),
    ('00000000-0000-0000-0000-0000000010c1', '00000000-0000-0000-0000-0000000000c1', 2000, 'purchase', 'evt_c1', now() + interval '30 days', 'cs_c1', '00000000-0000-0000-0000-0000000001c1', NULL, NULL, NULL, now() - interval '30 days'),
    ('00000000-0000-0000-0000-0000000014c1', '00000000-0000-0000-0000-0000000000c1', -500, 'refund', NULL, now() + interval '30 days', 'cs_c1', '00000000-0000-0000-0000-0000000003c1', NULL, NULL, NULL, now() - interval '1 day');

INSERT INTO credential_issuance (account_id, idempotency_key, request_digest, issuer_key_id, credits, issuance_id) VALUES
    ('00000000-0000-0000-0000-0000000000a1', sha256('\xa1'), sha256('\xa101'), encode(sha256('\x1a'), 'hex'), 600, '00000000-0000-0000-0000-0000000020a1'),
    ('00000000-0000-0000-0000-0000000000a1', sha256('\xa2'), sha256('\xa201'), encode(sha256('\x1b'), 'hex'), 700, '00000000-0000-0000-0000-0000000020a2'),
    ('00000000-0000-0000-0000-0000000000b1', sha256('\xb1'), sha256('\xb101'), encode(sha256('\x1b'), 'hex'), 900, '00000000-0000-0000-0000-0000000020b1');
INSERT INTO credential_issuance_allocation (issuance_id, account_id, issuer_key_id, ledger_entry_id) VALUES
    ('00000000-0000-0000-0000-0000000020a1', '00000000-0000-0000-0000-0000000000a1', encode(sha256('\x1a'), 'hex'), '00000000-0000-0000-0000-0000000011a0'),
    ('00000000-0000-0000-0000-0000000020a1', '00000000-0000-0000-0000-0000000000a1', encode(sha256('\x1a'), 'hex'), '00000000-0000-0000-0000-0000000011a1'),
    ('00000000-0000-0000-0000-0000000020a2', '00000000-0000-0000-0000-0000000000a1', encode(sha256('\x1b'), 'hex'), '00000000-0000-0000-0000-0000000012a1'),
    ('00000000-0000-0000-0000-0000000020a2', '00000000-0000-0000-0000-0000000000a1', encode(sha256('\x1b'), 'hex'), '00000000-0000-0000-0000-0000000012a2'),
    ('00000000-0000-0000-0000-0000000020b1', '00000000-0000-0000-0000-0000000000b1', encode(sha256('\x1b'), 'hex'), '00000000-0000-0000-0000-0000000011b1');

-- A lost dispute of the whole charge: 100 credits clawed back at 999/1000
-- each, and the rest owed in cash.
INSERT INTO billing_dispute (id, purchase_id, operation_id, amount_minor, status, target_minor, debt_minor) VALUES
    ('dp_b1', 'cs_b1', '00000000-0000-0000-0000-0000000002b1', 999, 'lost', 999, 899.1);
INSERT INTO billing_dispute_effect (ledger_id, dispute_id, purchase_id, credits, restored_credits, cash_minor) VALUES
    ('00000000-0000-0000-0000-0000000013b1', 'dp_b1', 'cs_b1', 100, 0, 99.9);

-- Refunds of the closing account: 500 credits through Stripe, and 100 paid
-- by wire after Stripe refused.
INSERT INTO billing_refund_operation (id, purchase_id, credits, amount_minor, state, refund_id, submitted_at) VALUES
    ('00000000-0000-0000-0000-0000000003c1', 'cs_c1', 500, 500, 'succeeded', 're_c1', now() - interval '1 day'),
    ('00000000-0000-0000-0000-0000000003c2', 'cs_c1', 0, 100, 'succeeded', NULL, NULL);
INSERT INTO billing_external_refund (operation_id, reference, actor, recorded_at) VALUES
    ('00000000-0000-0000-0000-0000000003c2', 'wire-c1', 'support', now() - interval '12 hours');
INSERT INTO billing_refund_observation (id, account_id, charge_id, amount_minor, currency, status, operation_id, observed_at) VALUES
    ('re_c1', '00000000-0000-0000-0000-0000000000c1', 'ch_c1', 500, 'eur', 'succeeded', '00000000-0000-0000-0000-0000000003c1', now() - interval '1 day');
INSERT INTO billing_event (id, kind, object_id, generation, completed_generation, report, completed_at, received_at) VALUES
    ('billing.reconcile:00000000-0000-0000-0000-0000000000a1', 'billing.account.reconcile', '00000000-0000-0000-0000-0000000000a1',
     1, 1, '{"purchases": 3, "refunds": 0, "disputes": 0, "review": []}', now() - interval '1 hour', now() - interval '2 hours'),
    ('local:close:00000000-0000-0000-0000-0000000000c1', 'billing.close.resume', '00000000-0000-0000-0000-0000000000c1',
     1, 0, NULL, NULL, now() - interval '1 day');

COMMIT;
