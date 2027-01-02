# Réglages ▸ Proxy — le proxy d'inférence local (src/proxy_settings.rs), français.

proxy-lead = Laissez d’autres outils de cet ordinateur utiliser les modèles auxquels vous accédez via Eidola. Ils utilisent l’API d’OpenAI ou celle d’Anthropic, et chaque réponse qu’ils demandent est inscrite au Registre. Le reste dépend de sa destination : le service hébergé d’Eidola est attesté et payé depuis votre portefeuille ; un modèle sur l’appareil tourne sur cet ordinateur et ne coûte rien ; un serveur que vous avez ajouté vous-même est joint directement, sans attestation, selon ses propres conditions.

proxy-serve = Répondre aux requêtes
proxy-serve-name = Répondre aux requêtes locales via Eidola

proxy-listening = À l’écoute sur { $address }
proxy-stopped = Pas à l’écoute
proxy-listen-failed = Impossible d’écouter sur cette adresse — « { $reason } »

proxy-exposed-warning = Cette adresse est joignable depuis votre réseau, et le proxy ne chiffre encore rien. Tout ce qui y passe — vos prompts et les réponses — circule en clair.

proxy-address = Adresse
proxy-address-name = L’adresse IP sur laquelle le proxy écoute
proxy-port-name = Le port sur lequel le proxy écoute
proxy-binding-change = Modifier…
proxy-binding-save = Enregistrer
proxy-binding-cancel = Annuler

proxy-backends = Backends
proxy-backends-note = Seul ce que vous cochez ici est joignable. Un outil qui nomme autre chose s’entend répondre que le modèle n’existe pas. La demande de la liste des modèles est aussi inscrite au Registre, et pour un serveur que vous avez ajouté, elle lui demande son catalogue, avec la clé de ce serveur.
proxy-backend-name = Proposer { $backend } via le proxy
proxy-backends-empty = Aucun backend n’est encore configuré.

proxy-exposure = Modèles sur l’appareil
proxy-exposure-loaded = Seulement chargés
proxy-exposure-downloaded = Tous les téléchargés
proxy-exposure-note = « Tous les téléchargés » démarre un moteur à la première requête qui nomme un modèle, ce qui prend du temps et occupe de la mémoire. « Seulement chargés » propose ce qui tourne déjà.

proxy-keys = Clés d’API
proxy-keys-note = Un outil envoie sa clé comme jeton porteur (bearer) ou dans x-api-key. Eidola n’en conserve qu’une empreinte : une clé s’affiche une fois et ne peut plus être affichée.
proxy-keys-cache-note = Une requête qui indique son cache (un prompt_cache_key ou la session de Claude Code) est mise en cache sous une clé propre à Eidola, jamais celle de l’outil, et cette clé change selon le calendrier d’Eidola. « Cache automatique » met aussi en cache les autres requêtes de l’outil, regroupées selon le début de chaque prompt. Le serveur qui répond peut savoir que les requêtes sous une même clé vont ensemble.
proxy-keys-empty = Aucune clé pour l’instant — rien ne peut atteindre le proxy tant que vous n’en créez pas une.
proxy-key-label-placeholder = Qu’est-ce qui utilisera cette clé ?
proxy-key-create = Générer une clé
proxy-key-creating = Génération…
proxy-key-show-first = Copiez la clé ci-dessus et appuyez d’abord sur « Terminé ».
proxy-key-revoked = révoquée
proxy-key-unused = jamais utilisée
proxy-key-used = utilisée
proxy-key-revoke = Révoquer
proxy-key-revoke-name = Révoquer la clé nommée { $label }
proxy-key-auto-cache = Cache automatique
proxy-key-auto-cache-name = Mettre en cache les requêtes de { $label } qui n’indiquent aucune clé de cache
proxy-key-strict-fields = Refuser les champs inconnus
proxy-key-strict-fields-name = Refuser les requêtes de { $label } qui envoient un champ qu’Eidola ne prend pas en charge

proxy-key-minted = Copiez-la maintenant. Eidola n’a gardé que son empreinte et ne peut plus l’afficher.
proxy-key-copy = Copier
proxy-key-done = Terminé

proxy-failed = Impossible de lire les réglages du proxy.
proxy-retry = Réessayer
proxy-keys-failed = Impossible de lister les clés d’API.
proxy-backends-failed = Impossible de lire la liste des backends.
proxy-loading = Chargement…
proxy-stale = Actualisation impossible — la dernière réponse est affichée.

proxy-error-not-an-address = { $value } n’est pas une adresse IP. Le proxy écoute sur une adresse, pas sur un nom.
proxy-error-no-port = Le proxy a besoin d’un port. Le port 0 prendrait n’importe lequel de libre, ce qui n’est pas une adresse qu’on peut indiquer à un outil.
proxy-error-not-a-port = { $value } n’est pas un port. Un port est un nombre entier de 1 à 65535.
proxy-error-key-needs-name = Une clé a besoin d’un nom, pour que vous sachiez plus tard quel outil la détient.
proxy-error-cannot-listen = Impossible d’écouter sur { $address } — « { $reason } »
proxy-error-stopped-accepting = Le proxy a cessé d’accepter des connexions — « { $reason } »
proxy-error-about = { $subject } : { $message }
proxy-error-dismiss-name = Ignorer le message concernant { $subject }
