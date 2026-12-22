# Settings ▸ Account (src/account.rs in the desktop app): the notice shown
# under the balance when the account has not accepted the current version of a
# required document. The account service then refuses to convert or sell
# credits; credits already held keep working.
#
# The pane is still English around these until its own extraction, so it pins
# them to the source locale; every locale defines them for that day.
#
# English is the source locale: every message must exist here.

# The notice itself, announced as an alert.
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
# translate; $date is an ISO date (2027-01-15) and stays as written.
account-terms-upcoming-document = { $name } (version { $version }): acceptance required from { $date }
