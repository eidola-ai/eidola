# Réglages ▸ Backends — un moteur direct : ton propre nœud d'inférence
# Eidola, que cette app joint directement avec son jeton.

engines-kind = Moteur Eidola
engines-add-lead = Ton propre nœud d'inférence Eidola, joint directement : sans passerelle, sans compte, sans facturation.
engines-add-url-hint = Obligatoire : l'adresse à laquelle ton nœud répond.
engines-add-token = Jeton
engines-add-token-hint = Le jeton avec lequel ton nœud a été démarré. Tu peux le laisser pour plus tard et le définir dans les réglages du moteur. Il n'est plus jamais affiché.
engines-add-note = Tout le reste (les mesures auxquelles il est comparé, les certificats matériels) suit cette version de l'app jusqu'à ce que tu le changes dans les réglages du moteur.
engines-token-refused-shape = Ce n'est pas un jeton avec lequel un nœud Eidola démarre : il compte de 16 à 1024 caractères ASCII visibles. Rien n'a été enregistré.
engines-attention-no-token = Aucun jeton
engines-named = { $name } (ton moteur)

engines-subtitle = Ton propre nœud d'inférence Eidola, joint directement : sans passerelle, sans compte, sans facturation. Son modèle se désigne par <model>@{ $backend }.
engines-disabled = Ce moteur est désactivé : rien ne lui est envoyé.
engines-loading = Chargement des réglages de ce moteur…
engines-url = Adresse
engines-url-status = L'adresse de ton nœud. Chaque connexion vérifie d'abord son attestation.
engines-url-change-name = Changer l'adresse du moteur

engines-token = Jeton
engines-token-set = Défini. Il n'est jamais affiché, et retirer le moteur l'oublie.
engines-token-unset = Non défini : rien n'est envoyé au moteur tant qu'il ne l'est pas.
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
engines-model-unchecked = Pas encore vérifié. Vérifier demande au moteur quel modèle il sert ; rien ne lui est demandé tant que tu ne le fais pas.
engines-model-checking = Question posée au moteur…
engines-model-found = { $name } · poids { $hash }
engines-model-check = Vérifier
engines-model-check-again = Vérifier à nouveau
engines-model-try-again = Réessayer
engines-model-check-name = Demander à { $backend } quel modèle il sert

engines-refused = { $refusal ->
        [disabled] Le moteur est désactivé, donc rien n'a été demandé. Active-le, puis vérifie à nouveau.
        [no-token] Aucun jeton n'est défini, donc rien n'a été demandé. Définis le jeton, puis vérifie à nouveau.
        [info-unreadable] Le moteur n'a pas dit quel modèle il sert.
        [unknown-weights] Le moteur sert des poids ({ $hash }) que cette version de l'app ne connaît pas, donc rien ne lui sera envoyé.
        [unverified] Le moteur ne sert pas son modèle comme le fait un déploiement vérifié, donc rien ne lui sera envoyé.
        [unbound-pin] L'attestation du moteur correspond à des mesures qui ne sont pas celles des poids qu'il sert ({ $hash }), donc rien ne lui sera envoyé.
        [wrong-token] Le moteur n'a pas accepté le jeton. Remplace-le, puis vérifie à nouveau.
        [weights-mismatch] Le moteur sert d'autres poids que ceux qu'il a décrits. Si une nouvelle vérification donne la même réponse, le nœud est mal configuré.
        [no-model] Le moteur ne sert pas le modèle qu'il a décrit.
        [overloaded] Le moteur est occupé par d'autres requêtes.
        [failed] La réponse du moteur a échoué en cours de route (« { $error } »).
        [unresponsive] Le moteur a cessé de répondre à temps.
        [unreachable] Impossible de joindre le moteur : « { $error } »
        [attestation] L'attestation du moteur ne correspond pas aux mesures auxquelles il est comparé, donc rien n'a été envoyé : « { $error } »
       *[other] « { $error } »
    }

engines-pins = Mesures de confiance
engines-pins-build = { $count ->
        [one] 1 mesure, intégrée à cette version de l'app.
       *[other] { $count } mesures, intégrées à cette version de l'app.
    }
engines-pins-override = { $count ->
        [one] 1 mesure à toi, à la place de celles de cette version.
       *[other] { $count } mesures à toi, à la place de celles de cette version.
    }
engines-pin-for = pour { $name } ({ $hash })
engines-pin-any = pour tout modèle que cette version connaît
engines-pin-gpus = { $gpus ->
        [0] aucun GPU
        [one] 1 GPU
       *[other] { $gpus } GPU
    }
engines-pin-not-trusted = de cette version — sans confiance
engines-pin-copy-name = Copier le pin complet de { $summary }
engines-pin-untrust-name = Retirer la confiance dans la mesure { $summary }
engines-pin-trust-name = Faire confiance à la mesure { $summary } de cette version
engines-pins-revert = Revenir à celles de cette version
engines-pins-revert-name = Remettre le moteur sur les mesures de cette version
engines-pins-trust-new = Faire confiance à une mesure…
engines-pins-trust-new-name = Faire confiance à une mesure à toi pour ce moteur
engines-pins-add-name = Une mesure à laquelle faire confiance, sous forme de pin complet
engines-pins-add-hint = Colle le pin complet en JSON : son identité de lancement, la politique de la machine et les GPU qu'il atteste. Le modèle qu'il sert doit rester un modèle que cette version de l'app connaît.
engines-pins-add-submit-name = Faire confiance à cette mesure
engines-pins-add-cancel-name = Annuler la confiance dans une mesure
engines-pins-refused = Ce pin a été refusé : « { $error } »
engines-warning-name = { $summary } Ce moteur n'est plus comparé aux mesures intégrées à cette version de l'app.
engines-warning-body = Ce moteur n'est plus comparé aux mesures intégrées à cette version de l'app : c'est toi qui te portes garant du déploiement, et tout modèle que cette version connaît en est accepté. Reviens en arrière à moins de savoir exactement pourquoi elles sont définies.

space-error-engine = { $refusal ->
        [disabled] { $backend } est désactivé, donc rien ne lui a été envoyé. Active-le dans Réglages ▸ Backends ▸ { $backend }.
        [no-token] { $backend } n'a pas de jeton, donc rien n'a été envoyé. Définis-le dans Réglages ▸ Backends ▸ { $backend }.
        [info-unreadable] { $backend } n'a pas dit quel modèle il sert, donc rien n'a été envoyé. Vérifie-le dans Réglages ▸ Backends ▸ { $backend }.
        [unknown-weights] { $backend } sert des poids ({ $hash }) que cette version de l'app ne connaît pas, donc rien n'a été envoyé.
        [unverified] { $backend } ne sert pas son modèle comme le fait un déploiement vérifié, donc rien n'a été envoyé.
        [unbound-pin] L'attestation de { $backend } correspond à des mesures qui ne sont pas celles des poids qu'il sert ({ $hash }), donc rien n'a été envoyé.
        [wrong-token] { $backend } n'a pas accepté son jeton, donc rien n'a été répondu. Remplace-le dans Réglages ▸ Backends ▸ { $backend }.
        [weights-mismatch] { $backend } sert d'autres poids que ceux qu'il a décrits, donc rien n'a été répondu. Vérifie-le à nouveau dans Réglages ▸ Backends ▸ { $backend }.
        [no-model] { $backend } ne sert pas le modèle demandé, donc rien n'a été répondu. Vérifie-le à nouveau dans Réglages ▸ Backends ▸ { $backend }.
        [overloaded] { $backend } est occupé par d'autres requêtes, donc rien n'a été répondu. Réessaie dans un instant.
        [failed] La réponse de { $backend } a échoué en cours de route (« { $error } »), donc elle n'a pas été gardée. Réessaie.
        [unresponsive] { $backend } a cessé de répondre à temps, donc sa réponse n'a pas été gardée. Réessaie, ou vérifie qu'il tourne.
       *[other] { $backend } a refusé la requête : « { $error } »
    }
