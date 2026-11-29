# Settings ▸ Network (src/network_settings.rs), each backend's own transport in
# Settings ▸ Backends, and the words every surface uses when a request could
# not be carried the way it was set to go (src/network_copy.rs).
#
# English is the source locale: every message must exist here. The pane's nav
# label is not here: it is an English literal beside the others, and the nav
# row's probe name derives from it.
#
# Several messages select on a token rather than taking a translated word:
# `$route` and `$transport` are `direct`, `tor` or `socks5h`; `$kind`,
# `$reason`, `$refusal` and `$unit` are named where they are used. A token is
# never shown.
#
# TRANSLATORS: this is security wording. "It wasn't sent any other way" is a
# promise the app keeps (a request meant for Tor or a proxy never falls back to
# a direct connection); keep it as plain and as definite as it is here. Never
# describe the SOCKS proxies as protecting against someone on the local
# network: they protect against forgetting the VPN, and the pane says so.

network-title = Network
network-lead = How Eidola's requests reach the internet. The default applies to the Eidola service unless you give it a transport of its own in Backends, and to checking for and downloading updates. A server you added yourself is reached directly unless you set it to follow the default. On-device models and model downloads always connect directly.

# The three transports, as a reader chooses them.
network-default = Default
network-default-name = Default transport: { $via }
network-name = { $transport ->
    [tor] Tor
    [socks5h] SOCKS proxies
   *[direct] Direct
}
# How a request travels, as a phrase inside a sentence.
network-route = { $route ->
    [tor] over Tor
    [socks5h] through your SOCKS proxies
   *[direct] directly
}
network-note-direct = Requests leave from this computer's own address.
network-note-tor = Requests travel over Tor, which hides your address from Eidola and from the servers you reach. Requests share a circuit only when they already belong together, like the turns of one conversation. Tor hides where you are, not when you send requests or how large they are. If Tor can't carry a request, it fails; it is never sent another way.
network-note-socks = Requests go through one of the SOCKS5 proxies below, usually your VPN provider's. If a proxy can't carry a request, it fails; it is never retried through another proxy or sent directly.

# What follows the default, and what each backend resolves to now.
network-follows = What uses it
network-follows-default = { $backend } follows the default, so its requests go { $how }.
network-follows-own = { $backend } has its own setting: its requests go { $how }.
network-follows-updates = Checking for and downloading updates follow the default, so they go { $how }.
network-follows-note = Give a backend its own transport in Settings ▸ Backends.

# Tor's status, live.
network-tor = Tor
network-tor-status = { $kind ->
    [off] Nothing uses Tor right now.
    [not-started] Tor isn't running yet. It starts with the first request that needs it.
    [starting] Tor is starting ({ $progress }%).
    [ready] Tor is connected.
    [failed] Tor couldn't start. The next request that needs it tries again.
    [update-required] The Tor network no longer supports this version of Eidola. Update Eidola to use Tor.
   *[loading] Checking Tor…
}
network-tor-blocked = { $reason ->
    [offline] Tor isn't making progress ({ $progress }%): no connection to the internet seems to work. It keeps trying.
    [filtered] Tor isn't making progress ({ $progress }%): connections to Tor seem to be blocked on this network. It keeps trying.
    [cant-reach] Tor isn't making progress ({ $progress }%): the Tor network can't be reached. It keeps trying.
    [clock] Tor isn't making progress ({ $progress }%): this computer's clock seems to be wrong, and Tor needs it to be right. It keeps trying.
    [directory] Tor isn't making progress ({ $progress }%): it can't fetch the Tor network's directory. It keeps trying.
    [cache-in-use] Tor isn't making progress ({ $progress }%): another copy of Eidola using this profile is holding Tor's directory. It keeps trying.
   *[other] Tor isn't making progress ({ $progress }%). It keeps trying.
}
network-tor-start = Start now
network-tor-start-name = Start Tor now
network-tor-try-again = Try again
network-tor-try-again-name = Try starting Tor again

# Why a request that was set to go over Tor or through the SOCKS pool, or to an
# external server over either, could not be carried. `$why` is one of the
# reasons below, already worded.
network-error-tor = Tor couldn't carry this request: { $why }. It wasn't sent, over Tor or any other way.
network-tor-why = { $kind ->
    [update-required] the Tor network no longer supports this version of Eidola, so update Eidola to use Tor
    [not-started] Tor couldn't start
    [starting] Tor was still starting ({ $progress }%) — try again in a moment
    [blocked] Tor isn't making progress on this network
    [timed-out] the connection over Tor took too long
    [refused] the connection was refused at the end of the Tor circuit
    [host-not-found] the end of the Tor circuit couldn't find the server
    [invalid-target] Tor won't connect to that address
    [setup] Tor couldn't be set up on this computer
   *[network] the connection over Tor failed
}
network-error-socks = The SOCKS proxy couldn't carry this request: { $why }. It wasn't sent, through another proxy or any other way.
network-socks-why = { $kind ->
    [empty] there are no proxies in the pool — add one in Settings ▸ Network
    [unreachable] { $proxy } couldn't be reached; if it is your VPN's, check that the VPN is connected
    [auth] { $proxy } refused the username and password
    [refused] { $proxy } refused the connection (reply { $code })
    [timed-out] the connection through the proxy took too long
    [protocol] { $proxy } didn't answer as a SOCKS5 proxy
   *[invalid-target] the server's name is too long for a SOCKS proxy
}
network-error-unsupported = This build of Eidola can't send requests { $how }.
network-error-target = { $refusal ->
    [not-https] Requests can go { $how } only to a server whose address starts with https://. Otherwise whoever carries them could read your prompts and the server's key.
    [local-host] Requests can't go { $how } to this server: it is on this computer or your local network, which is reached only directly.
   *[no-url] Requests can't go { $how } to this server: it has no valid address.
}
network-error-setup = Tor couldn't be set up on this computer — { $reason }

# The SOCKS pool.
network-socks = SOCKS proxies
network-socks-note = A pool of SOCKS5 proxies, usually your VPN provider's: Mullvad and IVPN run one on each of their servers, reachable only while you're connected. Each kind of request is given one proxy of the pool, and requests spread across their exits. Mullvad's list can fill the pool for you. IVPN publishes no list of its proxies, so enter its servers' proxies by hand (socks5.<server>.wg.ivpn.net:1080).
network-socks-vpn-note = With the VPN off, its proxies can't be reached, so requests fail rather than leave from your own address. That guards against forgetting to connect the VPN. It doesn't check who answers at a proxy's address: something on your local network posing as a proxy would carry your requests and see where they go.
network-socks-empty = No proxies entered by hand.
network-socks-empty-warning = SOCKS proxies are chosen, but the pool is empty: every request that uses them fails until you add a proxy.
network-socks-row = { $proxy } · { $credentials ->
    [set] username { $username }
   *[none] no username
}
network-socks-remove = Remove
network-socks-remove-name = Remove the proxy { $proxy }
network-socks-add-heading = Add a proxy
network-socks-add-address = host:port
network-socks-add-address-name = The proxy's address, as host:port
network-socks-add-username = Username (optional)
network-socks-add-password = Password (optional)
network-socks-add = Add
network-socks-add-name = Add this proxy to the pool

# Mullvad's list.
network-mullvad = Mullvad's list
network-mullvad-use-name = Fill the pool from Mullvad's server list
network-mullvad-note = Eidola fetches Mullvad's server list directly from Mullvad, whatever the default, and adds each server's proxy except the one you're connected to. It fetches the list again about once a day while the pool is in use.
network-mullvad-count = { $count ->
    [one] 1 proxy from Mullvad's list.
   *[other] { $count } proxies from Mullvad's list.
}
network-mullvad-countries = Countries
network-mullvad-countries-name = Countries to take Mullvad's proxies from, as two-letter codes
network-mullvad-countries-placeholder = e.g. se, nl — empty for every country
network-mullvad-countries-apply = Apply
network-mullvad-countries-apply-name = Use Mullvad's proxies in these countries
network-mullvad-fetched = { $unit ->
    [never] Not fetched yet.
    [now] Fetched just now.
    [minutes] { $count ->
        [one] Fetched a minute ago.
       *[other] Fetched { $count } minutes ago.
    }
    [hours] { $count ->
        [one] Fetched an hour ago.
       *[other] Fetched { $count } hours ago.
    }
   *[days] { $count ->
        [one] Fetched a day ago.
       *[other] Fetched { $count } days ago.
    }
}
network-mullvad-refresh = Fetch again
network-mullvad-refresh-name = Fetch Mullvad's server list again
network-mullvad-refreshing = Fetching…

# Refusals of what was typed, before anything was sent.
network-error-not-an-address = { $value } isn't a proxy address. Write it as host:port.
network-error-half-credentials = Give both a username and a password, or neither.
network-error-credential-too-long = A username or password can be at most 255 bytes.
network-error-not-a-country = { $value } isn't a two-letter country code.

# Each backend's own transport (Settings ▸ Backends).
network-backend-row = Network
network-backend-follow = Use the default ({ $via })
network-backend-follow-name = Use the default transport, now { $via }, for { $backend }
network-backend-choice-name = Reach { $backend } { $how }
network-backend-resolves = Requests to { $backend } go { $how }.

# The pane's own failure surfaces.
network-loading = Loading…
network-failed = Couldn't read the network settings.
network-pool-failed = Couldn't read the SOCKS pool.
network-follows-failed = Couldn't read which backends use it.
network-tor-failed = Couldn't read Tor's status.
network-retry = Retry
network-stale = Couldn't refresh — showing the last answer.

# A refusal stands under the control it was about; its accessible name carries
# the control's name, since a screen reader meets the alert without the row.
network-error-about = { $subject }: { $message }
network-error-dismiss-name = Dismiss the message about { $subject }
