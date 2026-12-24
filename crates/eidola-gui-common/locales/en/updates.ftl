
# Every verified intermediate release is listed, oldest first.
updates-skipped-versions = Verified versions skipped: { $versions }
updates-checkpoint = Install this version before continuing to newer releases.

# The Updates window (src/updates.rs).
#
# These messages are security claims. Say exactly what the English says: a
# release "verified", "could not be verified", "needs review" and "is blocked"
# are different findings, and none of them is a judgement that software is safe.
#
# $version is a version number without its "v".

# The button that checks for updates, and the same button while it does.
updates-check = Check Now
updates-check-running = Checking…

# Names the version this app is, for screen readers.
updates-this-build = This build
updates-checking = Checking for updates…
updates-checking-note = Contacting the release feed.
updates-none-yet = No update check has completed yet.
updates-up-to-date = Eidola is up to date.
updates-latest-release = Latest release: v{ $version }

# The release feed names no release as the latest.
updates-latest-none = No release is marked latest yet.

# When the last check finished. $count is a whole number, 1 or more, of $unit.
updates-last-checked = { $unit ->
   *[now] Last checked just now
    [minutes] Last checked { $count }m ago
    [hours] Last checked { $count }h ago
    [days] Last checked { $count }d ago
}
updates-check-failed = Couldn't check for updates (offline?).

# When the last check, which failed, was made. $count is a whole number, 1 or
# more, of $unit.
updates-last-attempt = { $unit ->
   *[now] Last attempt just now
    [minutes] Last attempt { $count }m ago
    [hours] Last attempt { $count }h ago
    [days] Last attempt { $count }d ago
}

# What the system, the server or the verifier reported, in its own words.
updates-reported = “{ $detail }”

# A verified release, and installing it.

updates-available = Eidola v{ $version } is available

# The reader chose "Treat as Update" for this release, below.
updates-accepted = You accepted this release’s changes after reviewing the warning.
updates-install = Install and Restart
updates-downloading = Downloading…

# The update is downloaded and checked; installing it restarts the app.
updates-restart = Restart to Update
updates-installing = Installing…
updates-restarting = Restarting…
updates-try-again = Try Again

# Opens the release's page in the browser.
updates-view-release = View Release…

# $summary is updates-summary, below.
updates-verified = Verified · { $summary }

# Why an install stopped. What the system or the verifier reported may follow
# in quotation marks.

updates-failed-nothing-offered = The update was not installed: the last check offers no verified update. Check for updates again.
updates-failed-offer-changed = The update was not installed: the release found now ({ $found }) is not the one the last check offered ({ $offered }). Check for updates again.
updates-failed-unreachable = The update was not installed: the release could not be fetched.
updates-failed-rejected = The update was not installed: the release could not be verified.
updates-failed-download = The update was not installed: it could not be downloaded.

# The bytes that arrived differ from the ones the signed release names, or do not
# make up the signed app.
updates-failed-unsound = The update was not installed: what was downloaded did not pass its checks.
updates-failed-storage = The update was not installed: it could not be written to this computer.
updates-failed-declined = The update was not installed: installing it needs an administrator's password, and none was given.

# `pkexec` is the name of a Linux program.
updates-failed-no-authorizer = The update was not installed: installing a package needs an administrator, and `pkexec` is not available to ask for one.

# Stands on its own line after one of the messages above. $command is a command
# to run.
updates-failed-command = To install it yourself, run: { $command }

# $directory is a folder, $url the file to download.
updates-failed-not-writable = The update was not installed: this user cannot write to { $directory }. Download { $url } and replace the file by hand.
updates-failed-not-replaced = The update was not installed: it could not be put in place of this version.

# What carries the app's requests could not be made ready, so the update was
# never fetched. "Settings ▸ Network" names a page of the app.
updates-failed-tor-setup = The update was not installed: Tor could not be set up on this computer.
updates-failed-no-proxies = The update was not installed: the SOCKS pool has no proxies. Add one in Settings ▸ Network.
updates-failed-setup = The update was not installed: Eidola could not get ready to fetch it.

# $path is where the app was installed.
updates-failed-missing = The update was not installed: Eidola is no longer at { $path }.
updates-failed-wrong-platform = The update was not installed: it is for macOS only.

updates-failed-interrupted = The update was interrupted before it reported a result. Check for updates again.

# The new version is in place but the running app is still the old one.
updates-failed-restart = The update is installed, but Eidola could not restart to run it.
updates-failed-other = The update was not installed.

# Why this install cannot update itself.

updates-refused-translocated = macOS is running Eidola from a temporary location because it was opened where it was downloaded. Move it to Applications and open it again to update it.
updates-refused-nix = This Eidola was installed with Nix. Update it through the Nix profile that installed it.
updates-refused-mobile = The mobile app updates through its own shell, not this installer.
updates-refused-unmanaged = This Eidola is a development build or an unpacked archive, which the updater does not replace. Download the release and install it.

# $arch is a processor architecture's name, such as riscv64.
updates-refused-architecture = No release is published for this architecture ({ $arch }).
updates-refused-unpublished = Release { $version } publishes nothing for this kind of install. Install it by hand from the release page.
updates-refused-other = This install cannot update itself.

# A release that does not verify, or that needs the reader's review.

updates-warning = Security warning
updates-unverifiable = The release marked latest (v{ $version }) could not be verified.
updates-unverifiable-consequence = Eidola has blocked this update. The release could be unsafe. Check the verification details before taking further action.

# Everything the release carries verified, but too few people attested to it.
# $summary is updates-summary, below.
updates-insufficient = Self-update blocked for Eidola v{ $version }. { $summary }
updates-insufficient-consequence = The signatures verified. Too few people affirmed all required claims. Eidola cannot install this release.

# A section that opens to what the verifier reported.
updates-diagnostic = Verification failure

# The heading of a warning.
updates-review-version = Review required for Eidola v{ $version }
updates-review-note = The signatures verified. Review the differences before allowing this update. Installation requires a separate action.

# One difference is shown under its technical name, as two aligned lines: what
# this build expects, and what the release attests. $value is a signed value, or
# updates-difference-absent. Pad the two labels to one width.
updates-difference-expected = Expected    { $value }
updates-difference-attested = Attested    { $value }

# Stands for a value that one side does not have.
updates-difference-absent = absent

# The reader's decision to allow this release. It does not install it.
updates-treat-as-update = Treat as Update

# The evidence (src/updates/details.rs).
#
# An attestation is a signed statement by a named person, an attestant, that
# they reviewed a release; each lists claims, which the person affirms or not.
# Names, claims, notes, keys and hashes are shown as they were signed.

# How many attestations affirm every claim, and how many are needed.
updates-summary = { $count ->
    [one] { $count } complete attestation · { $required } required
   *[other] { $count } complete attestations · { $required } required
}

# A warning: a person who signed left a claim out.
updates-omissions = An attestant did not affirm a claim

# $name is the person, $claim the claim's technical name.
updates-omission = { $name } did not affirm { $claim }

# Heads the note the person signed, on the next line.
updates-signed-note = Signed note
updates-no-note = No note provided.

# The heading of a section that opens.
updates-attestations = Attestation details

# Heads a key's hash, on the next line. So do the other messages here that name a
# hash, a commit or a person.
updates-signing-key = Signing key SHA-256

# $name is the claim's technical name.
updates-claim-affirmed = ✓ { $name } · Attested
updates-claim-unaffirmed = ✕ { $name } · Not affirmed

# A person this build trusts signed nothing for this release.
updates-no-attestation = No attestation in this release for { $name }

# The same, for a key this build has no name for. The key follows on the next
# line.
updates-no-attestation-key = No attestation in this release for key
updates-notes = Release notes
updates-authorization = Release authorization
updates-statement-sha256 = Signed release statement SHA-256
updates-authorizing-key = Authorizing key SHA-256

# GitHub Actions is the service that builds releases.
updates-ci = GitHub Actions signature

# The manifest lists what a release contains.
updates-manifest-signer = Manifest signed by

# Who vouched for the signer's certificate.
updates-issuer = Issuer

# A commit is one recorded state of the source code.
updates-source-commit = Certified source commit

# The kind of machine that signed.
updates-runner = Signing runner
updates-manifest-sha256 = Artifact manifest SHA-256

# A link to the record of the run that signed the release.
updates-run = Signing run
updates-code = Code changes
updates-installed-commit = Installed commit
updates-offered-commit = Offered commit

# Links that open in the browser.
updates-compare = Compare commits
updates-source = View source

# The privacy guarantees document, as of each commit.
updates-installed-guarantees = Installed guarantees
updates-offered-guarantees = Offered guarantees

# The privacy guarantees document: a heading, alone or with whether this
# release changes the document's text. It says nothing about what changed.
updates-privacy = Privacy guarantees
updates-privacy-changed = Privacy guarantees · Text changed
updates-privacy-unchanged = Privacy guarantees · Unchanged
updates-installed-document = Installed document SHA-256
updates-offered-document = Offered document SHA-256

# Names one piece of evidence, for screen readers; the evidence itself follows.
updates-detail = Details

# Where the install is, said once as each step begins.

updates-progress-downloading = Eidola v{ $version } is downloading.
updates-progress-ready = Eidola v{ $version } is downloaded. Restart to install it.
updates-progress-installing = Eidola v{ $version } is being installed.
updates-progress-installed = Eidola v{ $version } is installed. Eidola is restarting.
