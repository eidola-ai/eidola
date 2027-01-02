# The conversation window (src/space_view/mod.rs), French.

space-error-archived = Cette conversation est archivée : elle ne peut plus recevoir de réponses.
space-error-not-joined = Vos agents ont ouvert cette conversation entre eux. Vous pouvez la lire en entier ; pour modifier ou redemander quelque chose ici, participez d’abord en publiant un message.

space-footnote-delegation-concluded = est arrivée à son terme
space-footnote-delegation-concluded-truncated = est arrivée à son terme, sur une réponse coupée à sa limite de longueur
space-footnote-delegation-paused = a atteint sa limite de réponses ({ $depth } sur { $limit })
space-footnote-delegation-paused-truncated = a atteint sa limite de réponses ({ $depth } sur { $limit }), sur une réponse coupée à sa limite de longueur
space-footnote-delegation-budget = a épuisé ses { $limit } tours
space-footnote-delegation-budget-truncated = a épuisé ses { $limit } tours, sur une réponse coupée à sa limite de longueur
space-footnote-delegation-failed = s’est arrêtée : { $reason ->
        [upstream] le modèle était injoignable
        [funding] le tour n’a pas pu être payé
        [configuration] quelque chose dans sa configuration
       *[other] un tour n’a pas pu aboutir
    }

space-regenerating = Régénération…
space-error-model-unavailable = { $model } n’est plus proposé par son backend, et aucun autre modèle ne répondra à sa place. Rien n’a été envoyé ni facturé : choisissez un autre modèle, puis réessayez.
space-error-model-not-serving = { $model } est indisponible pour le moment : aucun moteur ne l’exécute, et aucun autre modèle ne répondra à sa place. Rien n’a été envoyé ni facturé : réessayez dans un moment, ou choisissez un autre modèle.
space-error-local-model-not-added = { $model } fonctionne sur cet ordinateur mais ne fait pas partie des modèles qui y sont ajoutés : rien n’a été envoyé. Ajoutez ou téléchargez un modèle dans Réglages ▸ Backends ▸ Local, ou choisissez-en un autre, puis réessayez.
space-error-local-model-missing = Le fichier de { $model } n’est plus là ({ $path }) : rien n’a été envoyé. Remettez-le en place, ou oubliez le modèle dans Réglages ▸ Backends ▸ Local et choisissez-en un autre.
space-error-local-model-changed = Le fichier de { $model } a changé depuis son ajout : rien n’a été envoyé. Si vous vouliez le changer, acceptez le nouveau fichier dans Réglages ▸ Backends ▸ Local ; sinon, remettez l’ancien.
space-error-hold-exceeds-denomination = Cette réponse pourrait coûter plus qu’une seule requête n’est autorisée à retenir : la requête n’a donc pas été envoyée et rien n’a été facturé pour elle. Ajouter du crédit n’y changera peut-être rien — essayez une conversation plus courte ou un autre modèle.
space-regenerating-elsewhere = Cette réponse est déjà en cours de régénération.
space-answer-cut-off = Cette réponse s’est arrêtée à sa limite de longueur.
space-continue-answer = Continuer
space-continue-answer-label = Poursuivre cette réponse là où elle s’est arrêtée
space-continuing = Poursuite de la réponse…

space-highlight-picker-group = Messages citant ce passage
space-highlight-picker-group-post = Messages citant des passages de ce message
space-highlight-picker-heading = Cité par
space-highlight-picker-here = { $byline } : { $snippet }
space-highlight-picker-elsewhere = { $byline }, dans { $space }
space-highlight-picker-elsewhere-untitled = { $byline }, dans un autre espace
space-highlight-picker-unnamed = Un message dans { $space }
space-highlight-picker-unnamed-untitled = Un message dans un autre espace
space-highlight-picker-nth = { $label } ({ $n })
space-highlight-picker-ordinal = ({ $n })

space-error-issuer-key-off-calendar = Le serveur d’Eidola a proposé une clé de paiement qui ne suit pas le calendrier public des clés ; cette application ne l’a donc pas utilisée. Rien n’a été envoyé ni facturé, et les crédits que vous détenez déjà fonctionnent toujours.
space-error-issuer-key-second-for-epoch = Le serveur d’Eidola a proposé une clé de paiement différente de celle que cette application connaît déjà pour la même période. Un serveur honnête n’utilise qu’une clé par période : cette application n’acceptera donc pas de nouveaux crédits tant que les clés du serveur ne concorderont pas de nouveau. Rien n’a été envoyé ni facturé, et les crédits que vous détenez déjà fonctionnent toujours.
space-error-issuer-key-reused = Le serveur d’Eidola a proposé la même clé de paiement pour deux périodes différentes, ce qu’un serveur honnête ne fait jamais ; cette application ne l’a donc pas utilisée. Rien n’a été envoyé ni facturé, et les crédits que vous détenez déjà fonctionnent toujours.
space-error-uncached-retry-unfunded = Le moteur d’Eidola n’avait plus le contexte précédent de cette conversation, et les crédits que détient cette application ne suffisent pas à la renvoyer en entier. Rien de plus n’a été converti depuis votre compte. Réessayez pour l’envoyer comme une nouvelle requête.

space-error-terms-required = Le document { -fixed-terms-of-service } ou { -fixed-privacy-policy } a changé, et aucun crédit ne peut plus être converti tant que vous n’avez pas accepté la version en vigueur : cette requête n’a donc pas été envoyée. Consultez-la et acceptez-la dans Réglages ▸ Compte.
