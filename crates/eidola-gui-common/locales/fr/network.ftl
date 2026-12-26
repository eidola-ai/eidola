# Réglages ▸ Réseau (src/network_settings.rs) et les mots pour la façon dont
# les requêtes atteignent le réseau (src/network_copy.rs), en français.

network-title = Réseau
network-lead = Comment les requêtes d’Eidola atteignent internet. Le réglage par défaut s’applique au service Eidola, sauf si vous lui donnez son propre transport dans Backends, ainsi qu’à la recherche et au téléchargement des mises à jour. Un serveur que vous avez ajouté vous-même est joint directement, sauf si vous lui faites suivre le réglage par défaut. Les modèles sur l’appareil et leurs téléchargements se connectent toujours directement.

network-default = Par défaut
network-default-name = Transport par défaut : { $via }
network-name = { $transport ->
    [tor] Tor
    [socks5h] Proxys SOCKS
   *[direct] Direct
}
network-route = { $route ->
    [tor] par Tor
    [socks5h] par vos proxys SOCKS
   *[direct] directement
}
network-note-direct = Les requêtes partent de l’adresse de cet ordinateur.
network-note-tor = Les requêtes passent par Tor, qui cache votre adresse à Eidola et aux serveurs que vous joignez. Des requêtes ne partagent un circuit que si elles vont déjà ensemble, comme les tours d’une conversation. Tor cache où vous êtes, pas quand vous envoyez des requêtes ni leur taille. Si Tor ne peut pas acheminer une requête, elle échoue ; elle n’est jamais envoyée autrement.
network-note-socks = Les requêtes passent par l’un des proxys SOCKS5 ci-dessous, en général ceux de votre fournisseur de VPN. Si un proxy ne peut pas acheminer une requête, elle échoue ; elle n’est jamais réessayée par un autre proxy ni envoyée directement.

network-follows = Ce qui l’utilise
network-follows-default = { $backend } suit le réglage par défaut : ses requêtes passent { $how }.
network-follows-own = { $backend } a son propre réglage : ses requêtes passent { $how }.
network-follows-updates = La recherche et le téléchargement des mises à jour suivent le réglage par défaut : ils passent { $how }.
network-follows-note = Donnez à un backend son propre transport dans Réglages ▸ Backends.

network-tor = Tor
network-tor-status = { $kind ->
    [off] Rien n’utilise Tor pour l’instant.
    [not-started] Tor n’est pas encore lancé. Il démarre avec la première requête qui en a besoin.
    [starting] Tor démarre ({ $progress } %).
    [ready] Tor est connecté.
    [failed] Tor n’a pas pu démarrer. La prochaine requête qui en a besoin réessaiera.
    [update-required] Le réseau Tor ne prend plus en charge cette version d’Eidola. Mettez Eidola à jour pour utiliser Tor.
   *[loading] Vérification de Tor…
}
network-tor-blocked = { $reason ->
    [offline] Tor n’avance pas ({ $progress } %) : aucune connexion à internet ne semble fonctionner. Il continue d’essayer.
    [filtered] Tor n’avance pas ({ $progress } %) : les connexions à Tor semblent bloquées sur ce réseau. Il continue d’essayer.
    [cant-reach] Tor n’avance pas ({ $progress } %) : le réseau Tor est injoignable. Il continue d’essayer.
    [clock] Tor n’avance pas ({ $progress } %) : l’horloge de cet ordinateur semble fausse, et Tor a besoin qu’elle soit juste. Il continue d’essayer.
    [directory] Tor n’avance pas ({ $progress } %) : il ne parvient pas à récupérer l’annuaire du réseau Tor. Il continue d’essayer.
    [cache-in-use] Tor n’avance pas ({ $progress } %) : une autre copie d’Eidola utilisant ce profil détient l’annuaire de Tor. Il continue d’essayer.
   *[other] Tor n’avance pas ({ $progress } %). Il continue d’essayer.
}
network-tor-start = Démarrer maintenant
network-tor-start-name = Démarrer Tor maintenant
network-tor-try-again = Réessayer
network-tor-try-again-name = Réessayer de démarrer Tor

network-error-tor = Tor n’a pas pu acheminer cette requête : { $why }. Elle n’a pas été envoyée, ni par Tor ni autrement.
network-tor-why = { $kind ->
    [update-required] le réseau Tor ne prend plus en charge cette version d’Eidola ; mettez Eidola à jour pour utiliser Tor
    [not-started] Tor n’a pas pu démarrer
    [starting] Tor démarrait encore ({ $progress } %) ; réessayez dans un instant
    [blocked] Tor n’avance pas sur ce réseau
    [timed-out] la connexion par Tor a pris trop de temps
    [refused] la connexion a été refusée au bout du circuit Tor
    [host-not-found] le bout du circuit Tor n’a pas trouvé le serveur
    [invalid-target] Tor ne se connecte pas à cette adresse
    [setup] Tor n’a pas pu être configuré sur cet ordinateur
   *[network] la connexion par Tor a échoué
}
network-error-socks = Le proxy SOCKS n’a pas pu acheminer cette requête : { $why }. Elle n’a pas été envoyée, ni par un autre proxy ni autrement.
network-socks-why = { $kind ->
    [empty] le groupe ne contient aucun proxy ; ajoutez-en un dans Réglages ▸ Réseau
    [unreachable] { $proxy } est injoignable ; si c’est celui de votre VPN, vérifiez que le VPN est connecté
    [auth] { $proxy } a refusé le nom d’utilisateur et le mot de passe
    [refused] { $proxy } a refusé la connexion (réponse { $code })
    [timed-out] la connexion par le proxy a pris trop de temps
    [protocol] { $proxy } n’a pas répondu comme un proxy SOCKS5
   *[invalid-target] le nom du serveur est trop long pour un proxy SOCKS
}
network-error-unsupported = Cette version d’Eidola ne peut pas envoyer de requêtes { $how }.
network-error-target = { $refusal ->
    [not-https] Les requêtes ne peuvent passer { $how } que vers un serveur dont l’adresse commence par https://. Sinon, celui qui les achemine pourrait lire vos prompts et la clé du serveur.
    [local-host] Les requêtes ne peuvent pas passer { $how } vers ce serveur : il est sur cet ordinateur ou sur votre réseau local, qu’on ne joint que directement.
   *[no-url] Les requêtes ne peuvent pas passer { $how } vers ce serveur : il n’a pas d’adresse valide.
}
network-error-setup = Tor n’a pas pu être configuré sur cet ordinateur — { $reason }

network-socks = Proxys SOCKS
network-socks-note = Un groupe de proxys SOCKS5, en général ceux de votre fournisseur de VPN : Mullvad et IVPN en font tourner un sur chacun de leurs serveurs, joignable seulement pendant que vous êtes connecté. Chaque type de requête reçoit un proxy du groupe, et les requêtes se répartissent entre leurs sorties. La liste de Mullvad peut remplir le groupe pour vous. IVPN ne publie pas la liste de ses proxys : saisissez à la main ceux de ses serveurs (socks5.<serveur>.wg.ivpn.net:1080).
network-socks-vpn-note = Le VPN coupé, ses proxys sont injoignables : les requêtes échouent au lieu de partir de votre propre adresse. Cela vous protège si vous oubliez de connecter le VPN. Rien ne vérifie qui répond à l’adresse d’un proxy : un appareil de votre réseau local qui se ferait passer pour un proxy acheminerait vos requêtes et verrait où elles vont.
network-socks-empty = Aucun proxy saisi à la main.
network-socks-empty-warning = Les proxys SOCKS sont choisis, mais le groupe est vide : toute requête qui les utilise échoue tant que vous n’ajoutez pas de proxy.
network-socks-row = { $proxy } · { $credentials ->
    [set] utilisateur { $username }
   *[none] sans utilisateur
}
network-socks-remove = Retirer
network-socks-remove-name = Retirer le proxy { $proxy }
network-socks-add-heading = Ajouter un proxy
network-socks-add-address = hôte:port
network-socks-add-address-name = L’adresse du proxy, sous la forme hôte:port
network-socks-add-username = Utilisateur (facultatif)
network-socks-add-password = Mot de passe (facultatif)
network-socks-add = Ajouter
network-socks-add-name = Ajouter ce proxy au groupe

network-mullvad = Liste de Mullvad
network-mullvad-use-name = Remplir le groupe avec la liste des serveurs de Mullvad
network-mullvad-note = Eidola récupère la liste des serveurs de Mullvad directement chez Mullvad, quel que soit le réglage par défaut, et ajoute le proxy de chaque serveur sauf celui auquel vous êtes connecté. Il la récupère à nouveau environ une fois par jour tant que le groupe est utilisé.
network-mullvad-count = { $count ->
    [one] { $count } proxy de la liste de Mullvad.
   *[other] { $count } proxys de la liste de Mullvad.
}
network-mullvad-countries = Pays
network-mullvad-countries-name = Pays dont prendre les proxys de Mullvad, en codes à deux lettres
network-mullvad-countries-placeholder = p. ex. se, nl — vide pour tous les pays
network-mullvad-countries-apply = Appliquer
network-mullvad-countries-apply-name = Utiliser les proxys de Mullvad dans ces pays
network-mullvad-fetched = { $unit ->
    [never] Pas encore récupérée.
    [now] Récupérée à l’instant.
    [minutes] { $count ->
        [one] Récupérée il y a { $count } minute.
       *[other] Récupérée il y a { $count } minutes.
    }
    [hours] { $count ->
        [one] Récupérée il y a { $count } heure.
       *[other] Récupérée il y a { $count } heures.
    }
   *[days] { $count ->
        [one] Récupérée il y a { $count } jour.
       *[other] Récupérée il y a { $count } jours.
    }
}
network-mullvad-refresh = Récupérer à nouveau
network-mullvad-refresh-name = Récupérer à nouveau la liste des serveurs de Mullvad
network-mullvad-refreshing = Récupération…

network-error-not-an-address = { $value } n’est pas l’adresse d’un proxy. Écrivez-la sous la forme hôte:port.
network-error-half-credentials = Indiquez un nom d’utilisateur et un mot de passe, ou aucun des deux.
network-error-credential-too-long = Un nom d’utilisateur ou un mot de passe ne peut dépasser 255 octets.
network-error-not-a-country = { $value } n’est pas un code de pays à deux lettres.

network-backend-row = Réseau
network-backend-follow = Utiliser le réglage par défaut ({ $via })
network-backend-follow-name = Utiliser le transport par défaut, actuellement { $via }, pour { $backend }
network-backend-choice-name = Joindre { $backend } { $how }
network-backend-resolves = Les requêtes vers { $backend } passent { $how }.

network-loading = Chargement…
network-failed = Impossible de lire les réglages réseau.
network-pool-failed = Impossible de lire le groupe de proxys SOCKS.
network-follows-failed = Impossible de lire quels backends l’utilisent.
network-tor-failed = Impossible de lire l’état de Tor.
network-retry = Réessayer
network-stale = Actualisation impossible — la dernière réponse est affichée.

network-error-about = { $subject } : { $message }
network-error-dismiss-name = Ignorer le message concernant { $subject }
