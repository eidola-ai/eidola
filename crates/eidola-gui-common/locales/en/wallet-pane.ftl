# Settings ▸ Wallet (src/wallet.rs in the desktop app): the anonymous spend
# credentials this device holds on one Eidola gateway, and what became of each.
#
# $credits is a number already grouped for reading ("5,000,000"); $count is the
# same number unformatted, and is here only so nouns and verbs agree with it.
#
# English is the source locale: every message must exist here.

# The page's name to a screen reader.
wallet-pane-name = Wallet
wallet-pane-heading = Credentials
# TRANSLATORS: a privacy claim. Say exactly this much.
wallet-pane-note = Anonymous spend credentials provision themselves from your balance — the server cannot link them back to your account.

# Tries to settle spends that were interrupted, so their change comes back.
wallet-pane-recover = Recover in-flight
wallet-pane-refresh = Refresh
wallet-pane-refresh-name = Refresh credentials
# What a recovery came to. $count is how many credentials it recovered.
wallet-pane-recovered =
    { $count ->
        [0] No credentials could be recovered.
        [one] Recovered { $count } credential.
       *[other] Recovered { $count } credentials.
    }
# The recovery itself failed. $reason is what went wrong, a sentence of its own.
wallet-pane-recover-failed = Couldn't recover the credentials in flight. { $reason }

wallet-pane-loading = Loading…
wallet-pane-empty = No credentials yet — they appear when you start chatting.

# One credential, named to a screen reader by the start of its identifier.
wallet-pane-credential = Credential { $nonce }
wallet-pane-credits =
    { $count ->
        [one] { $credits } credit
       *[other] { $credits } credits
    }
# What became of a credential. "Generation" counts how many spends its value has
# been through.
wallet-pane-active = active · generation { $generation }
# A spend was sent and not settled: at most this much is held for it.
wallet-pane-spending =
    { $count ->
        [one] in flight — { $credits } credit held
       *[other] in flight — { $credits } credits held
    }
wallet-pane-spent =
    { $count ->
        [one] spent — { $credits } credit charged
       *[other] spent — { $credits } credits charged
    }
wallet-pane-expired = expired
# Its credits and what became of it, read together. $credits is
# wallet-pane-credits here, and $state is one of the four above.
wallet-pane-row-value = { $credits } · { $state }
