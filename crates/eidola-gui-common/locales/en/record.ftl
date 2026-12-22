# The Record (src/record.rs in the desktop app): the window that lists every
# attestation, request and spend this device recorded, and shows each as it was.
#
# TRANSLATORS: this window is evidence. Hashes, identifiers, addresses, times
# (always UTC, in one fixed format), a server's own error text and the words the
# database records are shown exactly as they are; only what is said about them
# is translated here. Keep these short: most stand in a dense line of facts.
#
# English is the source locale: every message must exist here.

# The name of the window. Use the same word everywhere the app names it.
record-title = The Record
# Names the row of sections to a screen reader.
record-sections = Record sections
record-section-attestations = Attestations
record-section-requests = Requests
record-section-spending = Spending

record-refresh = Refresh
# In its place once something new was recorded since the list was read.
record-refresh-new = New entries — refresh

record-loading = Loading…
record-load-more = Load more…
record-loading-more = Loading more…
record-empty-attestations = No attestations recorded yet.
record-empty-requests = No requests recorded yet.
record-empty-spending = Nothing spent yet.

# An entry that was asked for is not in the database.
record-no-attestation = The Record has no attestation { $hash }.
record-no-request = The Record has no request { $id }.

# -- Rows --------------------------------------------------------------------

# An attestation's name to a screen reader. $hash is its first few characters.
record-attestation-name = Attestation { $hash }
# PCR: the hardware's measurement of what it runs. Leave the abbreviation.
record-pcr = pcr { $digest }
record-no-pcr = no pcr digest
# How many connections this document vouched for. $number is $count written out.
record-connections =
    { $count ->
        [one] { $number } connection
       *[other] { $number } connections
    }

# A request's name to a screen reader: what was asked, then what came of it (an
# HTTP status, one of the two below, or credits).
record-request-name = { $request } — { $outcome }
record-failed = failed
record-no-response = no response
# How long it took, in milliseconds.
record-duration = { $ms } ms
# Which try this was, for a request that was sent again.
record-attempt = attempt { $number }
record-credential = credential { $nonce }
# The request went over a connection whose attestation was checked.
record-attested = attested

# The heading over one credential's requests, and what became of it. $state
# selects only, except that a state this app does not know is shown.
record-credential-state =
    { $state ->
        [active] credential { $nonce } · active
        [spending] credential { $nonce } · spending
        [spent] credential { $nonce } · spent
        [expired] credential { $nonce } · expired
       *[other] credential { $nonce } · { $state }
    }
# $credits is grouped for reading; $count is the same number, for agreement.
record-credits =
    { $count ->
        [one] { $credits } credit
       *[other] { $credits } credits
    }
record-credits-held =
    { $count ->
        [one] { $credits } credit held
       *[other] { $credits } credits held
    }
record-credits-charged =
    { $count ->
        [one] { $credits } credit charged
       *[other] { $credits } credits charged
    }
# The conversation a request was made in.
record-in-space = in “{ $title }”
record-in-untitled-space = in untitled space

# -- One entry ---------------------------------------------------------------

# Names the open entry's page to a screen reader, and the page while it loads.
record-detail = Entry detail
record-detail-loading = Loading entry
# Goes back to the list. $section is one of the three sections above; the arrow
# is drawn, and the second message is what is read.
record-back = ‹ { $section }
record-back-name = Back to { $section }

record-field-hash = Hash
record-field-pcr = PCR digest
record-field-recorded = Recorded
record-field-size = Size
record-field-request = Request
record-field-endpoint = Endpoint
record-field-transport = Transport
record-field-status = Status
record-field-sent = Sent
record-field-attestation = Attestation
record-field-credential = Credential
record-field-retry = Retry
record-field-space = Space

# A status with the error recorded beside it, and the two outcomes with none.
record-status-error = { $status } — { $error }
record-status-no-response-error = no response — { $error }
record-status-no-response = no response recorded
record-attempt-retry = attempt { $number } — retry of { $id }
record-open-attestation = Open attestation { $hash }
record-open-space = Open space { $title }

# -- Raw data ----------------------------------------------------------------

# The raw parts of an entry, each with a button that copies the whole of it.
record-payload =
    { $kind ->
        [request-headers] Request headers
        [request-body] Request body
        [response-headers] Response headers
        [response-body] Response body
       *[document] Document
    }
record-payload-copy = Copy
record-payload-copy-name =
    { $kind ->
        [request-headers] Copy Request headers
        [request-body] Copy Request body
        [response-headers] Copy Response headers
        [response-body] Copy Response body
       *[document] Copy Document
    }
# Stands beside the button for a moment, and is spoken.
record-payload-copied =
    { $kind ->
        [request-headers] Request headers copied
        [request-body] Request body copied
        [response-headers] Response headers copied
        [response-body] Response body copied
       *[document] Document copied
    }
record-payload-none = (none recorded)
record-payload-empty = (empty)
# Under a part too long to show whole. $size is the whole of it.
record-payload-capped = Showing the first 64 KiB of { $size } — Copy carries the full data.
