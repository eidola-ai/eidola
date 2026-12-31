account-none = Il n’y a aucun compte sur cet appareil. Un compte contient le crédit que vous achetez ; les conversations sont payées avec des crédits anonymes qui en sont tirés.
account-section-credentials = Identifiants
account-show-secret = Afficher le secret du compte
account-hide-secret = Masquer le secret du compte
account-secret-note = Conservez-les en lieu sûr. Si le secret est perdu, il ne peut pas être récupéré, et le crédit du compte ne pourra pas être utilisé.
account-balance = Disponible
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
account-balance-failed = Impossible de lire le solde. { $reason }
account-balance-stale = Impossible de relire le solde — le dernier est affiché. { $reason }
account-retry = Réessayer
account-add-credit = Ajouter du crédit
account-subscription-failed = Impossible de vérifier votre abonnement.
account-subscription-active = Votre abonnement est actif.
account-subscription-trialing = Votre abonnement est en période d’essai.
account-subscription-past-due = Votre abonnement est actif, mais un paiement n’a pas abouti. Mettez à jour votre moyen de paiement pour le conserver.
account-subscription-other = Votre abonnement est en vigueur, avec l’état « { $status } ».
account-door-failed = Impossible d’ouvrir. { $reason }
account-section-reset = Réinitialiser
account-reset-warning = Cet appareil oubliera les clés du compte. Le solde restant deviendra inaccessible ; l’historique local de ce qui a été dépensé restera sur cet appareil.
account-op-failed = Impossible de modifier le compte. { $reason }
wallet-failed = Impossible de lire le portefeuille. { $reason }
account-secret-hidden = masqué
wallet-other = signalé comme « { $state } »

account-terms-upcoming = Une nouvelle version des documents ci-dessous est publiée. Rien ne change pour votre compte avant la date indiquée, et vous pouvez dès maintenant la consulter et l’accepter.
