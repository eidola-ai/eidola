# Settings ▸ Account (src/account.rs), French.

account-heading = Compte

account-id-label = Identifiant du compte
account-secret-label = Secret du compte
account-id-copy = Copier l’identifiant du compte
account-secret-copy = Copier le secret du compte
account-id-copied = Identifiant du compte copié
account-secret-copied = Secret du compte copié
account-secret-show = Afficher le secret du compte
account-secret-hide = Masquer le secret du compte

account-reset = Réinitialiser le compte…
account-reset-warning = Cet appareil oubliera les clés du compte. Le solde restant deviendra inaccessible ; l’historique local de ce qui a été dépensé restera dans le Registre.
account-reset-confirm = Réinitialiser le compte
account-reset-keep = Garder le compte

account-none = Pas encore de compte — un nouvel espace ({ $chord }) vous guide pour en créer un.
account-set-up = Configurer un compte…

account-balance-heading = Solde
account-balance-amount =
    { $count ->
        [one] { $credits } crédit disponible
       *[other] { $credits } crédits disponibles
    }
account-balance-unit =
    { $count ->
        [one] crédit disponible
       *[other] crédits disponibles
    }
account-pool =
    { $source ->
        [purchase] { $count ->
            [one] achat — { $credits } crédit
           *[other] achat — { $credits } crédits
        }
        [subscription] { $count ->
            [one] abonnement — { $credits } crédit
           *[other] abonnement — { $credits } crédits
        }
       *[other] { $count ->
            [one] autre origine — { $credits } crédit
           *[other] autre origine — { $credits } crédits
        }
    }
account-pool-expiring = { $pool } · { $expiry }
account-expiry =
    { $when ->
        [today] expire aujourd’hui
        [tomorrow] expire demain
        [days] { $amount ->
            [one] expire dans { $amount } jour
           *[other] expire dans { $amount } jours
        }
        [weeks] { $amount ->
            [one] expire dans { $amount } semaine
           *[other] expire dans { $amount } semaines
        }
        [months] expire dans { $amount } mois
        [years] { $amount ->
            [one] expire dans { $amount } an
           *[other] expire dans { $amount } ans
        }
       *[past] expiré
    }
account-pool-name = Lot de crédits { $number }
account-loading = Chargement…
account-not-loaded = Non chargé.
account-refresh = Actualiser
account-refresh-name = Actualiser les soldes

account-subscription-heading = Abonnement
account-subscription-checking = Vérification de votre abonnement…
account-subscription-failed = Impossible de vérifier votre abonnement
account-subscription-stale = Impossible de revérifier votre abonnement — la dernière réponse est affichée.
account-subscription-retry = Réessayer
account-subscription-check-again = Vérifier à nouveau
account-subscription-status =
    { $status ->
        [active] Votre abonnement est actif.
        [trialing] Votre abonnement est en période d’essai.
        [past_due] Votre abonnement est actif, mais un paiement n’a pas abouti. Mettez à jour votre moyen de paiement pour le conserver.
       *[other] Votre abonnement est en vigueur, avec l’état « { $status } ».
    }
account-subscription-in-force = Votre abonnement est en vigueur.
account-subscription-period =
    { $when ->
        [today] La période de facturation en cours se termine aujourd’hui.
        [tomorrow] La période de facturation en cours se termine demain.
        [days] { $amount ->
            [one] La période de facturation en cours se termine dans { $amount } jour.
           *[other] La période de facturation en cours se termine dans { $amount } jours.
        }
        [weeks] { $amount ->
            [one] La période de facturation en cours se termine dans { $amount } semaine.
           *[other] La période de facturation en cours se termine dans { $amount } semaines.
        }
        [months] La période de facturation en cours se termine dans { $amount } mois.
        [years] { $amount ->
            [one] La période de facturation en cours se termine dans { $amount } an.
           *[other] La période de facturation en cours se termine dans { $amount } ans.
        }
       *[past] La période de facturation en cours est terminée.
    }
account-subscription-summary = { $standing } { $period }
account-subscription-inactive = Vous n’avez pas d’abonnement en ce moment.
account-subscription-none = Vous n’avez pas d’abonnement sur ce compte.
account-manage = Gérer l’abonnement
account-manage-note = Ouvre dans votre navigateur le portail de facturation de notre prestataire de paiement.
account-billing = Facturation et reçus
account-billing-note = Ouvre dans votre navigateur le portail de facturation de notre prestataire de paiement, où se trouvent vos moyens de paiement, vos factures et vos anciens reçus.
account-opening = Ouverture…

account-plans-loading = Chargement des formules…
account-plans-none = Aucune formule chargée.
account-plans-none-topups = Aucun achat ponctuel n’est disponible pour le moment.

account-terms-outstanding = Le document { -fixed-terms-of-service } ou { -fixed-privacy-policy } a changé. Les crédits que vous détenez déjà restent utilisables, mais plus aucun ne peut être converti ni acheté tant que vous n’avez pas consulté et accepté la version en vigueur.
account-terms-loading = Vérification des documents en vigueur…
account-terms-accepting = Enregistrement de votre acceptation…
account-terms-upcoming = Une nouvelle version d’un document que vous avez accepté est publiée. Rien ne change pour votre compte avant sa date, et vous pouvez dès maintenant la consulter et l’accepter.
account-terms-upcoming-document = { $name } (version { $version }) : acceptation requise à partir du { $date }
