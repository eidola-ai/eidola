# The account and the wallet (src/ui/account_view.rs).

# No account on this device: the screen offers the first run's account steps.
account-none = There’s no account on this device. An account holds the credit you buy; conversations are paid for with anonymous credits drawn from it.
account-section-credentials = Credentials
account-show-secret = Show the account secret
account-hide-secret = Hide the account secret
account-secret-note = Keep these somewhere safe. If the secret is lost it cannot be recovered, and the credit on the account cannot be used.
account-balance = Available
# One pool of credit within the balance, and when it expires ($when).
account-pool =
    { $count ->
        [one] { $credits } credit
       *[other] { $credits } credits
    }
account-pool-expiring =
    { $count ->
        [one] { $credits } credit, { $when }
       *[other] { $credits } credits, { $when }
    }
account-expired = expired
account-expires-today = expires today
account-expires-tomorrow = expires tomorrow
account-expires-days =
    { $count ->
        [one] expires in { $count } day
       *[other] expires in { $count } days
    }
account-expires-weeks =
    { $count ->
        [one] expires in { $count } week
       *[other] expires in { $count } weeks
    }
account-expires-months =
    { $count ->
        [one] expires in { $count } month
       *[other] expires in { $count } months
    }
account-expires-years =
    { $count ->
        [one] expires in { $count } year
       *[other] expires in { $count } years
    }
# $reason is why, one or two sentences in the reader's language.
account-balance-failed = Couldn’t read the balance. { $reason }
account-balance-stale = Couldn’t re-read the balance — showing the last one. { $reason }
account-retry = Try again
account-add-credit = Add credit
account-subscription-failed = Couldn’t check your subscription.
account-subscription-active = Your subscription is active.
account-subscription-trialing = Your subscription is in its trial period.
account-subscription-past-due = Your subscription is active, but a payment did not go through. Update your payment method to keep it.
# $status is the payment processor's own word for it.
account-subscription-other = Your subscription is in force, reported as “{ $status }”.
# $reason is why, one or two sentences in the reader's language.
account-door-failed = Couldn’t open that. { $reason }
account-section-reset = Reset
# The armed warning of the two-step reset.
account-reset-warning = This forgets the account keys on this device. Remaining balance becomes unreachable; the local record of what was spent stays on this device.
account-op-failed = Couldn’t change the account. { $reason }

wallet-failed = Couldn’t read the wallet. { $reason }

# Read out in place of the masked secret.
account-secret-hidden = hidden

# A state this app has no words for. $state is the core's own word for it.
wallet-other = reported as “{ $state }”

account-terms-upcoming = A new version of the documents below is published. Nothing changes for your account before the date shown, and you can review and accept it now.
