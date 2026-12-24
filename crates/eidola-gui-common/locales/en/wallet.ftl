# Settings ▸ Wallet: when the wallet's value must be spent by, and what has
# already expired unspent. Every amount is a count of credits read from this
# device alone.
#
# English is the source locale: every message must exist here, and the build
# script generates one typed accessor per message from this file.
#
# $credits is already grouped for reading ("1,000,000"); $count is the same
# number unformatted, and is here only so the noun and its verb agree with it.

wallet-expiry-heading = Expiry
wallet-expiry-explainer = Each credential can be spent until a deadline set by the key it was issued under, and change from a spend keeps that deadline. Credit still unspent at its deadline is lost.

# A meaningful amount reaches its deadline soon. $days is how far ahead this
# looks; $when is a deadline as a date and time.
wallet-expiry-notice =
    { $count ->
        [one] { $credits } credit expires within { $days } days, the first at { $when }. Credit unspent at its deadline is lost.
       *[other] { $credits } credits expire within { $days } days, the first at { $when }. Credit unspent at its deadline is lost.
    }

# One deadline and what the wallet holds for it. $when is the deadline as a
# date and time; $left is one of the wallet-expiry-in-* messages.
wallet-expiry-row =
    { $count ->
        [one] { $credits } credit · spend by { $when } ({ $left })
       *[other] { $credits } credits · spend by { $when } ({ $left })
    }
wallet-expiry-in-days =
    { $count ->
        [one] in { $count } day
       *[other] in { $count } days
    }
wallet-expiry-in-hours =
    { $count ->
        [one] in { $count } hour
       *[other] in { $count } hours
    }
wallet-expiry-in-minutes =
    { $count ->
        [one] in { $count } minute
       *[other] in { $count } minutes
    }
# Part of a row's amount is change from a spend not yet settled: at least this
# much comes back under the same deadline.
wallet-expiry-settling =
    { $count ->
        [one] including at least { $credits } credit still settling
       *[other] including at least { $credits } credits still settling
    }
# A conversion was sent but its answer never arrived: if it went through, this
# much more is held under the deadline; if not, nothing was charged.
wallet-expiry-converting =
    { $count ->
        [one] plus { $credits } credit if a conversion awaiting its answer went through
       *[other] plus { $credits } credits if a conversion awaiting its answer went through
    }
wallet-expiry-nothing-held = No credit is waiting to be spent.

# What was lost: everything left unspent under keys whose deadline has passed.
wallet-expired-total =
    { $count ->
        [one] { $credits } credit expired unspent, most recently at { $when }.
       *[other] { $credits } credits expired unspent, most recently at { $when }.
    }
wallet-expired-converting =
    { $count ->
        [one] Up to { $credits } more credit was in a conversion still unanswered at its deadline.
       *[other] Up to { $credits } more credits were in conversions still unanswered at their deadline.
    }
wallet-expired-none = Nothing has expired unspent.
