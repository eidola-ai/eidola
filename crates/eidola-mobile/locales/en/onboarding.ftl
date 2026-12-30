# The first run on a phone (src/ui/onboarding.rs): what only the phone says.
# The rest is in the shared catalogue (crates/eidola-gui-common/locales/).
#
# TRANSLATORS: the page bodies are **Markdown** (`##` a heading, `*word*`
# emphasis, `**word**` strong, `- ` a bullet, a blank line between paragraphs).
# Translate the words; keep the markers.

# The two legal documents are named by their **published titles**, which stay
# English in every locale: the `-fixed-` prefix makes a locale that defines its
# own a build error.
-fixed-terms-of-service = Terms of Service
-fixed-privacy-policy = Privacy Policy

# The screen's title.
onboarding-title = Welcome

# The branch point. The desktop's words, with its link moved out of the
# sentence into a row of its own (onboarding-link-unlinkability).
onboarding-get-started-body =
    ## Get started

    You'll need some credits to run models.

    Your account is just a random id — buying credit is the only step that touches a payment method, and even then we are structurally unable to link your requests back to it.

# Opens the documentation of that claim in the browser.
onboarding-link-unlinkability = How your requests stay unlinked from your payment
# The quiet third way. On a phone there are no on-device models, so it says
# only what it does; an account can be set up later from Settings.
onboarding-cta-skip-account = Continue without an account.
# On the add-credit page: opens the plans.
onboarding-cta-plans = Choose a plan…
# A refused creation or check, other than the ones with words of their own;
# $reason is why, one or two sentences in the reader's language.
onboarding-create-failed = Couldn’t create the account. { $reason }
onboarding-verify-failed = Couldn’t check that account. { $reason }

# Agreeing to the terms again, for an account whose agreement the server does not
# show as recorded (after a creation, or a checkout refused for it), or that has
# a new version to accept by a date. It says nothing of a refusal, since there
# may be none yet.
onboarding-accept-terms-body =
    ## Agree to the terms

    Please read the current { -fixed-terms-of-service } and { -fixed-privacy-policy }. Your agreement is recorded for this account.
onboarding-cta-review-terms = Review and agree to the terms…
onboarding-cta-record-agreement = Record my agreement.
onboarding-cta-record-agreement-pending = Recording your agreement…
onboarding-terms-recorded = Your agreement is recorded.
onboarding-cta-continue = Continue.
onboarding-accept-failed = Couldn’t record the agreement. { $reason }
onboarding-terms-outstanding = The account’s agreement to { $documents } isn’t recorded, so purchases on it will be refused until it is.
onboarding-terms-unknown = Whether the account’s agreement to the terms was recorded couldn’t be confirmed, so a purchase may be refused. { $reason }
