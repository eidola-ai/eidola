# Settings ▸ Wallet (src/wallet.rs), French.

wallet-pane-name = Portefeuille
wallet-pane-heading = Identifiants de dépense
wallet-pane-note = Les identifiants de dépense anonymes se constituent d’eux-mêmes à partir de votre solde — le serveur ne peut pas les relier à votre compte.

wallet-pane-recover = Récupérer les dépenses en cours
wallet-pane-refresh = Actualiser
wallet-pane-refresh-name = Actualiser les identifiants
wallet-pane-recovered =
    { $count ->
        [0] Aucun identifiant n’a pu être récupéré.
        [one] { $count } identifiant récupéré.
       *[other] { $count } identifiants récupérés.
    }
wallet-pane-recover-failed = Impossible de récupérer les identifiants en cours. { $reason }

wallet-pane-loading = Chargement…
wallet-pane-empty = Aucun identifiant pour l’instant — ils apparaissent quand vous commencez à discuter.

wallet-pane-credential = Identifiant de dépense { $nonce }
wallet-pane-credits =
    { $count ->
        [one] { $credits } crédit
       *[other] { $credits } crédits
    }
wallet-pane-active = actif · génération { $generation }
wallet-pane-spending =
    { $count ->
        [one] en cours — { $credits } crédit retenu
       *[other] en cours — { $credits } crédits retenus
    }
wallet-pane-spent =
    { $count ->
        [one] dépensé — { $credits } crédit facturé
       *[other] dépensé — { $credits } crédits facturés
    }
wallet-pane-expired = expiré
wallet-pane-row-value = { $credits } · { $state }
