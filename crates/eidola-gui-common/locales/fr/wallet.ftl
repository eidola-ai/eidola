# Settings ▸ Wallet: expiry of the wallet's value, French.

wallet-expiry-heading = Expiration
wallet-expiry-explainer = Chaque identifiant de dépense peut être utilisé jusqu’à une échéance fixée par la clé qui l’a émis, et la monnaie rendue sur une dépense conserve cette échéance. Le crédit encore non dépensé à son échéance est perdu.
wallet-expiry-notice =
    { $count ->
        [one] { $credits } crédit expire dans les { $days } prochains jours, le premier le { $when }. Le crédit non dépensé à son échéance est perdu.
       *[other] { $credits } crédits expirent dans les { $days } prochains jours, le premier le { $when }. Le crédit non dépensé à son échéance est perdu.
    }
wallet-expiry-row =
    { $count ->
        [one] { $credits } crédit · à dépenser avant le { $when } ({ $left })
       *[other] { $credits } crédits · à dépenser avant le { $when } ({ $left })
    }
wallet-expiry-in-days =
    { $count ->
        [one] dans { $count } jour
       *[other] dans { $count } jours
    }
wallet-expiry-in-hours =
    { $count ->
        [one] dans { $count } heure
       *[other] dans { $count } heures
    }
wallet-expiry-in-minutes =
    { $count ->
        [one] dans { $count } minute
       *[other] dans { $count } minutes
    }
wallet-expiry-settling =
    { $count ->
        [one] dont au moins { $credits } crédit en cours de règlement
       *[other] dont au moins { $credits } crédits en cours de règlement
    }
wallet-expiry-converting =
    { $count ->
        [one] plus { $credits } crédit si une conversion en attente de réponse a abouti
       *[other] plus { $credits } crédits si une conversion en attente de réponse a abouti
    }
wallet-expiry-nothing-held = Aucun crédit n’attend d’être dépensé.
wallet-expired-total =
    { $count ->
        [one] { $credits } crédit a expiré sans être dépensé, le plus récent le { $when }.
       *[other] { $credits } crédits ont expiré sans être dépensés, le plus récent le { $when }.
    }
wallet-expired-converting =
    { $count ->
        [one] Jusqu’à { $credits } crédit de plus était dans une conversion encore sans réponse à son échéance.
       *[other] Jusqu’à { $credits } crédits de plus étaient dans des conversions encore sans réponse à leur échéance.
    }
wallet-expired-none = Rien n’a expiré sans être dépensé.
