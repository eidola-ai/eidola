# Account (French). See the English source for what each message is.
account-title = Compte
account-none = Il n’y a aucun compte sur cet appareil. Un compte contient le crédit que vous achetez ; les conversations sont payées avec des crédits anonymes qui en sont tirés.
account-set-up = Configurer un compte…
account-section-credentials = Identifiants
account-show-secret = Afficher le secret du compte
account-hide-secret = Masquer le secret du compte
account-secret-note = Conservez-les en lieu sûr. Si le secret est perdu, il ne peut pas être récupéré, et le crédit du compte ne pourra pas être utilisé.
account-section-balance = Solde
account-balance = Disponible
account-credits =
    { $count ->
        [one] { $credits } crédit
       *[other] { $credits } crédits
    }
account-pool =
    { $count ->
        [one] { $credits } crédit
       *[other] { $credits } crédits
    }
account-pool-expiring =
    { $count ->
        [one] { $credits } crédit, { $when }
       *[other] { $credits } crédits, { $when }
    }
account-expired = expiré
account-expires-today = expire aujourd’hui
account-expires-tomorrow = expire demain
account-expires-days =
    { $count ->
        [one] expire dans { $count } jour
       *[other] expire dans { $count } jours
    }
account-expires-weeks =
    { $count ->
        [one] expire dans { $count } semaine
       *[other] expire dans { $count } semaines
    }
account-expires-months =
    { $count ->
        [one] expire dans { $count } mois
       *[other] expire dans { $count } mois
    }
account-expires-years =
    { $count ->
        [one] expire dans { $count } an
       *[other] expire dans { $count } ans
    }
account-balance-loading = Chargement…
account-balance-failed = Impossible de lire le solde. { $reason }
account-balance-stale = Impossible de relire le solde — le dernier est affiché. { $reason }
account-refresh = Actualiser
account-retry = Réessayer
account-add-credit = Ajouter du crédit
account-section-subscription = Abonnement
account-subscription-checking = Vérification de votre abonnement…
account-subscription-failed = Impossible de vérifier votre abonnement.
account-subscription-stale = Impossible de revérifier votre abonnement — la dernière réponse est affichée.
account-subscription-active = Votre abonnement est actif.
account-subscription-trialing = Votre abonnement est en période d’essai.
account-subscription-past-due = Votre abonnement est actif, mais un paiement n’a pas abouti. Mettez à jour votre moyen de paiement pour le conserver.
account-subscription-other = Votre abonnement est en vigueur, avec l’état « { $status } ».
account-subscription-in-force = Votre abonnement est en vigueur.
account-subscription-inactive = Vous n’avez pas d’abonnement en ce moment.
account-subscription-none = Vous n’avez pas d’abonnement sur ce compte.
account-manage = Gérer l’abonnement
account-billing = Facturation et reçus
account-check-again = Vérifier à nouveau
account-opening = Ouverture…
account-stale-mint = Le compte a changé pendant la préparation, rien n’a donc été ouvert. Réessayez.
account-door-failed = Impossible d’ouvrir. { $reason }
account-section-reset = Réinitialiser
account-reset = Réinitialiser le compte…
account-reset-warning = Cet appareil oubliera les clés du compte. Le solde restant deviendra inaccessible ; l’historique local de ce qui a été dépensé restera sur cet appareil.
account-reset-confirm = Réinitialiser le compte
account-reset-keep = Garder le compte
account-op-failed = Impossible de modifier le compte. { $reason }
wallet-title = Portefeuille
wallet-note = Les identifiants de dépense anonymes se constituent d’eux-mêmes à partir de votre solde — le serveur ne peut pas les relier à votre compte.
wallet-empty = Aucun identifiant pour l’instant — ils apparaissent quand vous commencez à discuter.
wallet-active = actif · génération { $generation }
wallet-spending =
    { $count ->
        [one] en cours — { $credits } crédit retenu
       *[other] en cours — { $credits } crédits retenus
    }
wallet-spent =
    { $count ->
        [one] dépensé — { $credits } crédit facturé
       *[other] dépensé — { $credits } crédits facturés
    }
wallet-expired = expiré
wallet-failed = Impossible de lire le portefeuille. { $reason }
wallet-expiry-heading = Expiration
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
account-id = Identifiant du compte
account-secret = Secret du compte
account-secret-hidden = masqué
wallet-other = signalé comme « { $state } »

account-terms-outstanding = Les documents { -fixed-terms-of-service } ou { -fixed-privacy-policy } ont changé. Les crédits que vous détenez déjà restent utilisables, mais plus aucun ne peut être converti ni acheté tant que vous n’avez pas consulté et accepté la version en vigueur.
account-terms-upcoming = Une nouvelle version des documents ci-dessous est publiée. Rien ne change pour votre compte avant la date indiquée, et vous pouvez dès maintenant la consulter et l’accepter.
account-terms-upcoming-document = { $document } (version { $version }) : acceptation requise à partir du { $date }
