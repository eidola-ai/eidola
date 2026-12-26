# Settings ▸ Account (src/account.rs in the desktop app): the account on one
# Eidola gateway, its balance, its subscription and what can be bought.
#
# TRANSLATORS: this page is about money. Say exactly what the English says about
# what is kept, lost, charged or expired; never soften or strengthen it.
#
# $credits is a number already grouped for reading ("5,000,000"); $count is the
# same number unformatted, and is here only so nouns and verbs agree with it.
#
# English is the source locale: every message must exist here.

# The page's name to a screen reader, and its first section's heading.
account-heading = Account

# -- The account's credentials -----------------------------------------------

account-id-label = Account ID
account-secret-label = Account Secret
# The copy buttons are icons, so these are their names and tooltips.
account-id-copy = Copy Account ID
account-secret-copy = Copy Account Secret
# Stands beside the field for a moment, and is spoken, once it was copied.
account-id-copied = Account ID copied
account-secret-copied = Account Secret copied
account-secret-show = Show account secret
account-secret-hide = Hide account secret

# -- Forgetting the account --------------------------------------------------

# Opens the confirmation below.
account-reset = Reset account…
# What confirming does. "The Record" is the window that lists every request.
account-reset-warning = This forgets the account keys on this device. Remaining balance becomes unreachable; the local record of what was spent stays in the Record.
account-reset-confirm = Reset account
account-reset-keep = Keep account

# -- No account --------------------------------------------------------------

# $chord is the keyboard shortcut for a new space ("⌘N"); leave it as it is.
account-none = No account yet — a new space ({ $chord }) walks you through it.
# Opens Get Started, which shows the documents creating an account accepts.
account-set-up = Set up an account…

# -- Balance -----------------------------------------------------------------

account-balance-heading = Balance
# The whole balance in one phrase, for a screen reader.
account-balance-amount =
    { $count ->
        [one] { $credits } credit available
       *[other] { $credits } credits available
    }
# What follows the figure on screen, where the figure is set in larger type.
account-balance-unit =
    { $count ->
        [one] credit available
       *[other] credits available
    }
# One part of the balance: where it came from and how much of it is left.
# $source selects only; the third variant is for a source with no name of its
# own.
account-pool =
    { $source ->
        [purchase] { $count ->
            [one] purchase — { $credits } credit
           *[other] purchase — { $credits } credits
        }
        [subscription] { $count ->
            [one] subscription — { $credits } credit
           *[other] subscription — { $credits } credits
        }
       *[other] { $count ->
            [one] other — { $credits } credit
           *[other] other — { $credits } credits
        }
    }
# The same part with its expiry: $pool is account-pool, $expiry account-expiry.
account-pool-expiring = { $pool } · { $expiry }
# When that part expires, after a separator. $amount is a whole number of the
# unit $when names, 1 or more; compact, as the relative times are.
account-expiry =
    { $when ->
        [today] expires today
        [tomorrow] expires tomorrow
        [days] expires in { $amount }d
        [weeks] expires in { $amount }w
        [months] expires in { $amount }mo
        [years] expires in { $amount }y
       *[past] expired
    }
# Tells the parts of the balance apart to a screen reader. $number is 1, 2, ….
account-pool-name = Credit pool { $number }
account-loading = Loading…
account-not-loaded = Not loaded.
account-refresh = Refresh
account-refresh-name = Refresh balances

# -- Subscription ------------------------------------------------------------

account-subscription-heading = Subscription
account-subscription-checking = Checking your subscription…
account-subscription-failed = Couldn't check your subscription
# A failed re-check over an answer that stays on screen.
account-subscription-stale = Couldn't re-check your subscription — showing the last answer.
account-subscription-retry = Retry
account-subscription-check-again = Check again
# A subscription in force. $status is the payment processor's own word for it:
# the first three are the ones this app knows, and any other is quoted.
account-subscription-status =
    { $status ->
        [active] Your subscription is active.
        [trialing] Your subscription is in its trial period.
        [past_due] Your subscription is active, but a payment did not go through. Update your payment method to keep it.
       *[other] Your subscription is in force, reported as “{ $status }”.
    }
# In force, with no status reported.
account-subscription-in-force = Your subscription is in force.
# When the period already paid for ends. $amount is a whole number of the unit
# $when names, 1 or more.
account-subscription-period =
    { $when ->
        [today] The current billing period ends today.
        [tomorrow] The current billing period ends tomorrow.
        [days] The current billing period ends in { $amount }d.
        [weeks] The current billing period ends in { $amount }w.
        [months] The current billing period ends in { $amount }mo.
        [years] The current billing period ends in { $amount }y.
       *[past] The current billing period has ended.
    }
# The two sentences above, one after the other.
account-subscription-summary = { $standing } { $period }
account-subscription-inactive = You don't have a subscription right now.
account-subscription-none = You don't have a subscription on this account.
# The way to the payment processor's website: with a subscription, then without
# one. Each has a note under it.
account-manage = Manage subscription
account-manage-note = Opens our payment processor's billing portal in your browser.
account-billing = Billing and receipts
account-billing-note = Opens our payment processor's billing portal in your browser, where your payment methods, invoices and past receipts live.
# Replaces either button's label while its link is being prepared.
account-opening = Opening…

# -- Plans -------------------------------------------------------------------

account-plans-loading = Loading plans…
account-plans-none = No plans loaded.
# With a subscription in force only one-time purchases are offered.
account-plans-none-topups = No one-time top-ups are available right now.

# -- Terms -------------------------------------------------------------------

# The notice under the balance when the account has not accepted the current
# version of a required document, announced as an alert. The account service
# then refuses to convert or sell credits; credits already held keep working.
account-terms-outstanding = The { -fixed-terms-of-service } or { -fixed-privacy-policy } changed. Credits you already hold keep working, but no more can be converted or bought until you review and accept the current version.
# The documents are being read so they can be shown before anything is agreed.
account-terms-loading = Checking the current documents…
# Replaces the agreement control's label (onboarding-consent-agree, the same
# sentence affirmed at account creation) while the acceptance is recorded.
account-terms-accepting = Recording your acceptance…

# Shown instead of (or beside) the alert when a newer version is published but
# not required of this account yet: a quiet note, because nothing is refused
# before the date. One account-terms-upcoming-document line per document
# follows it, then the documents and the same agreement control.
account-terms-upcoming = A new version of a document you accepted is published. Nothing changes for your account before its date, and you can review and accept it now.
# TRANSLATORS: $name is the document's published title and does not
# translate; $date is a date already written in the reader's language.
account-terms-upcoming-document = { $name } (version { $version }): acceptance required from { $date }
