# Réglages ▸ Backends — un moteur direct : votre propre nœud d'inférence
# Eidola, que cette app joint directement avec son jeton.

engines-kind = Moteur Eidola
engines-add-lead = Votre propre nœud d’inférence Eidola, joint directement : sans passerelle, sans compte, sans facturation.
engines-add-url-hint = Obligatoire : l’adresse à laquelle votre nœud répond.
engines-add-token = Jeton
engines-add-token-hint = Le jeton avec lequel votre nœud a été démarré. Vous pouvez le laisser pour plus tard et le définir dans les réglages du moteur. Il n’est plus jamais affiché.
engines-add-note = Tout le reste (les mesures par rapport auxquelles il est vérifié, les certificats matériels) suit cette version de l’application jusqu’à ce que vous le changiez dans les réglages du moteur.
engines-token-refused-shape = Ce n’est pas un jeton avec lequel un nœud Eidola démarre : un tel jeton compte de 16 à 1024 caractères ASCII visibles. Rien n’a été enregistré.
engines-attention-no-token = Aucun jeton
engines-named = { $name } (votre moteur)

engines-subtitle = Votre propre nœud d’inférence Eidola, joint directement : sans passerelle, sans compte, sans facturation. Son modèle se désigne par <model>@{ $backend }.
engines-disabled = Ce moteur est désactivé : rien ne lui est envoyé.
engines-loading = Chargement des réglages de ce moteur…
engines-url = Adresse
engines-url-status = L’adresse de votre nœud. Chaque connexion vérifie d’abord son attestation.
engines-url-change-name = Modifier l’adresse du moteur

engines-token = Jeton
engines-token-set = Défini. Il n’est jamais affiché, et retirer le moteur l’oublie.
engines-token-unset = Non défini : rien n’est envoyé au moteur tant qu’il ne l’est pas.
engines-token-set-verb = Définir…
engines-token-replace = Remplacer…
engines-token-set-name = Définir le jeton du moteur
engines-token-replace-name = Remplacer le jeton du moteur
engines-token-clear = Effacer
engines-token-clear-name = Oublier le jeton du moteur
engines-token-field = Le jeton du moteur
engines-token-save-name = Enregistrer le jeton
engines-token-cancel-name = Annuler la définition du jeton

engines-model = Modèle
engines-model-unchecked = Pas encore vérifié. « Vérifier » demande au moteur quel modèle il sert ; rien ne lui est demandé tant que vous ne le faites pas.
engines-model-checking = Question posée au moteur…
engines-model-found = { $name } · poids { $hash }
engines-model-check = Vérifier
engines-model-check-again = Vérifier à nouveau
engines-model-try-again = Réessayer
engines-model-check-name = Demander à { $backend } quel modèle il sert

engines-refused = { $refusal ->
        [disabled] Le moteur est désactivé, donc rien n’a été demandé. Activez-le, puis vérifiez à nouveau.
        [no-token] Aucun jeton n’est défini, donc rien n’a été demandé. Définissez le jeton, puis vérifiez à nouveau.
        [info-unreadable] Le moteur n’a pas dit quel modèle il sert.
        [unknown-weights] Le moteur sert des poids ({ $hash }) que cette version de l’application ne connaît pas, donc rien ne lui sera envoyé.
        [unverified] Le moteur ne sert pas son modèle comme le fait un déploiement vérifié, donc rien ne lui sera envoyé.
        [unbound-pin] L’attestation du moteur correspond à des mesures qui ne sont pas celles des poids qu’il sert ({ $hash }), donc rien ne lui sera envoyé.
        [wrong-token] Le moteur n’a pas accepté le jeton. Remplacez-le, puis vérifiez à nouveau.
        [weights-mismatch] Le moteur sert d’autres poids que ceux qu’il a décrits. Si une nouvelle vérification donne la même réponse, le nœud est mal configuré.
        [no-model] Le moteur ne sert pas le modèle qu’il a décrit.
        [overloaded] Le moteur est occupé par d’autres requêtes.
        [failed] La réponse du moteur a échoué en cours de route (« { $error } »).
        [unresponsive] Le moteur a mis trop de temps à répondre.
        [unreachable] Impossible de joindre le moteur : « { $error } »
        [attestation] L’attestation du moteur ne correspond pas aux mesures par rapport auxquelles il est vérifié, donc rien n’a été envoyé : « { $error } »
       *[other] « { $error } »
    }

engines-pins = Mesures de confiance
engines-pins-build = { $count ->
        [one] 1 mesure, intégrée à cette version de l’application.
       *[other] { $count } mesures, intégrées à cette version de l’application.
    }
engines-pins-override = { $count ->
        [one] 1 mesure que vous avez ajoutée, à la place de celles de cette version.
       *[other] { $count } mesures que vous avez ajoutées, à la place de celles de cette version.
    }
engines-pin-for = pour { $name } ({ $hash })
engines-pin-any = pour tout modèle que cette version connaît
engines-pin-gpus = { $gpus ->
        [0] aucun GPU
        [one] 1 GPU
       *[other] { $gpus } GPU
    }
engines-pin-not-trusted = de cette version — confiance non accordée
engines-pin-copy-name = Copier la valeur épinglée complète de { $summary }
engines-pin-untrust-name = Retirer la confiance accordée à la mesure { $summary }
engines-pin-trust-name = Faire confiance à la mesure { $summary } de cette version
engines-pins-revert = Revenir à celles de cette version
engines-pins-revert-name = Remettre le moteur sur les mesures de cette version
engines-pins-trust-new = Faire confiance à une mesure…
engines-pins-trust-new-name = Faire confiance à une mesure de votre choix pour ce moteur
engines-pins-add-name = Une mesure à laquelle faire confiance, sous forme de valeur épinglée complète
engines-pins-add-hint = Collez la valeur épinglée complète en JSON : son identité de lancement, la politique de la machine et les GPU qu’elle atteste. Le modèle que sert le moteur doit rester un modèle que cette version de l’application connaît.
engines-pins-add-submit-name = Faire confiance à cette mesure
engines-pins-add-cancel-name = Annuler l’ajout d’une mesure de confiance
engines-pins-refused = Cette valeur épinglée a été refusée : « { $error } »
engines-warning-name = { $summary } Ce moteur n’est plus vérifié par rapport aux mesures intégrées à cette version de l’application.
engines-warning-body = Ce moteur n’est plus vérifié par rapport aux mesures intégrées à cette version de l’application : c’est vous qui vous portez garant du déploiement, et tout modèle que cette version connaît est accepté de sa part. Revenez aux mesures de cette version, sauf si vous savez exactement pourquoi celles-ci sont définies.

space-error-engine = { $refusal ->
        [disabled] { $backend } est désactivé, donc rien ne lui a été envoyé. Activez-le dans Réglages ▸ Backends ▸ { $backend }.
        [no-token] { $backend } n’a pas de jeton, donc rien n’a été envoyé. Définissez-le dans Réglages ▸ Backends ▸ { $backend }.
        [info-unreadable] { $backend } n’a pas dit quel modèle il sert, donc rien n’a été envoyé. Vérifiez-le dans Réglages ▸ Backends ▸ { $backend }.
        [unknown-weights] { $backend } sert des poids ({ $hash }) que cette version de l’application ne connaît pas, donc rien n’a été envoyé.
        [unverified] { $backend } ne sert pas son modèle comme le fait un déploiement vérifié, donc rien n’a été envoyé.
        [unbound-pin] L’attestation de { $backend } correspond à des mesures qui ne sont pas celles des poids qu’il sert ({ $hash }), donc rien n’a été envoyé.
        [wrong-token] { $backend } n’a pas accepté son jeton, donc aucune réponse n’a été donnée. Remplacez-le dans Réglages ▸ Backends ▸ { $backend }.
        [weights-mismatch] { $backend } sert d’autres poids que ceux qu’il a décrits, donc aucune réponse n’a été donnée. Vérifiez-le à nouveau dans Réglages ▸ Backends ▸ { $backend }.
        [no-model] { $backend } ne sert pas le modèle demandé, donc aucune réponse n’a été donnée. Vérifiez-le à nouveau dans Réglages ▸ Backends ▸ { $backend }.
        [overloaded] { $backend } est occupé par d’autres requêtes, donc aucune réponse n’a été donnée. Réessayez dans un instant.
        [failed] La réponse de { $backend } a échoué en cours de route (« { $error } »), donc elle n’a pas été conservée. Réessayez.
        [unresponsive] { $backend } a mis trop de temps à répondre, donc sa réponse n’a pas été conservée. Réessayez, ou vérifiez qu’il est en marche.
       *[other] { $backend } a refusé la requête : « { $error } »
    }
