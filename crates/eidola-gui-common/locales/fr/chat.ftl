# The conversation (src/space.rs and src/space_view/), French.

# --- Who wrote a post (src/space.rs) ---

chat-author-you = Vous
chat-author-system = Système
chat-author-error = Erreur
chat-author-elsewhere = un autre espace
chat-backend-local = Local
chat-time-now = maintenant

# --- The window (src/space_view/mod.rs) ---

chat-window-untitled = Nouvel espace
chat-page-untitled = Nouvelle conversation
chat-conversation = Conversation
chat-dismiss = Ignorer
chat-retry = Réessayer
chat-retry-label = Redemander une réponse
chat-copy = Copier
chat-copy-error-label = Copier le message d’erreur
chat-error-name = Échec de la requête
chat-quote-elsewhere-name = La citation mène ailleurs
chat-quote-elsewhere = Ce passage est cité d’une conversation à laquelle vous ne participez pas : il n’y a donc nulle part où aller d’ici.
chat-paused-name = Réponses en pause
chat-paused = Réponses en pause : la conversation a atteint sa limite de réponses en chaîne ({ $limit }). Demandez une réponse pour continuer.
chat-ask = Demander à { $name }
chat-ask-continue-label = Demander à { $name } de continuer

# --- Spoken when a reply ends (src/space_view/mod.rs). Never shown on screen ---

chat-announce-replied = { $name } a répondu.
chat-announce-cut-off = La réponse de { $name } a été coupée.
chat-announce-no-reply = Aucune réponse n’a été écrite.

# --- A post and its buttons (src/space_view/post.rs) ---

chat-post-save = Enregistrer
chat-post-save-label = Enregistrer la modification
chat-post-cancel = Annuler
chat-post-cancel-label = Annuler la modification
chat-post-edit = Modifier
chat-post-edit-label = Modifier ce message
chat-post-regenerate = Régénérer
chat-post-regenerate-label = Régénérer cette réponse
chat-draft-open = Brouillon : ouvrir pour modifier
chat-loading-model = Chargement du modèle…
chat-reconnecting = Connexion perdue. Reconnexion…
chat-thinking = Raisonnement…
chat-thinking-show = Afficher le raisonnement
chat-thinking-hide = Masquer le raisonnement

# --- The strip between a post and its replies (src/space_view/post.rs) ---

chat-branches = Branches
chat-branch = Branche { $n } sur { $total }
chat-branch-replying = Branche { $n } sur { $total }, réponse en cours
chat-branch-draft = Branche { $n } sur { $total }, avec un brouillon
chat-band-menu = Répondre ou demander à un participant
chat-band-reply = Répondre
chat-band-reply-label = Répondre ici
chat-band-ask-label = Demander à { $name } de répondre ici
chat-band-add = Répondre ou demander
chat-band-add-ask = Demander

# --- Writing a post (src/space_view/composer.rs) ---

chat-composer = Zone de rédaction
chat-composer-resize = Redimensionner la zone de rédaction
chat-composer-post = Publier
chat-composer-post-quiet = Publier en silence
chat-composer-post-quiet-label = Publier en silence : n’avertir personne
chat-composer-home = Voir en contexte

# --- The menu a right-click opens (src/space_view/context_menu.rs) ---

chat-menu-edit = Menu d’édition
chat-menu-post = Menu du message
chat-menu-cut = Couper
chat-menu-copy = Copier
chat-menu-paste = Coller
chat-menu-select-all = Tout sélectionner
chat-menu-quote = Citer
chat-menu-quote-reply = Citer dans une réponse
chat-menu-quote-elsewhere = Citer ailleurs…
chat-menu-quoted-by = Cité par…

# --- The map along the window’s edge (src/space_view/minimap.rs) ---

chat-map = Carte de la conversation
chat-map-responding = { $name }, en train de répondre
chat-map-draft = Brouillon
chat-map-post = Message
chat-map-node = { $name } : { $snippet }
chat-map-node-matches = { $node }. { $matches }

# --- Quoting into another conversation (src/space_view/references.rs) ---

chat-quote-into-name = Citer dans une autre conversation
chat-quote-into-heading = Citer dans
chat-quote-into-meaning-name = Ce qu’implique cette citation
chat-quote-into-meaning = Ce passage sera visible par tous les participants de { $title }. Le citer le copie : les modifications ultérieures faites ici ne le changeront pas là-bas.
chat-quote-into-confirm = Citer là-bas
chat-quote-into-confirm-label = Citer dans { $title }
chat-quote-into-cancel = Annuler
chat-quote-into-list = Conversations
chat-quote-into-failed = Impossible de charger vos conversations.
chat-quote-into-loading = Chargement…
chat-quote-into-empty = Pas encore d’autre conversation.
chat-quote-into-retry = Actualisation impossible — réessayer
chat-quote-into-retry-label = Réessayer
chat-space-untitled = Espace sans titre

# --- The quoted passages listed under a post (src/space_view/references.rs) ---

chat-reference = Référence { $index } : { $name } — { $passage }
chat-reference-ended = Référence { $index } : { $name } — { $ending } — { $passage }
chat-reference-earlier = a cité une version antérieure
chat-reference-whole = mentionné
chat-reference-remove = Retirer cette référence
chat-reference-keep = Garder cette référence
chat-reference-undo = rétablir
chat-reference-embed = insérer
chat-reference-embed-label = Insérer cette citation dans le brouillon
chat-reference-drop = Retirer cette citation

# --- What an agent did before replying (src/space_view/traces.rs) ---

chat-trace-show = Afficher ce que ce tour a fait
chat-trace-hide = Masquer ce que ce tour a fait
chat-trace-by = { $name } — { $summary }
chat-trace-declined = a choisi de ne pas répondre
chat-trace-calls =
    { $count ->
        [one] { $calls } appel d’outil
       *[other] { $calls } appels d’outils
    }
chat-trace-declined-calls =
    { $count ->
        [one] a choisi de ne pas répondre · { $calls } appel d’outil
       *[other] a choisi de ne pas répondre · { $calls } appels d’outils
    }
chat-trace-unanswered-calls =
    { $count ->
        [one] { $calls } appel d’outil · aucune réponse
       *[other] { $calls } appels d’outils · aucune réponse
    }
chat-trace-unanswered = aucune réponse
chat-trace-activity = activité
chat-trace-round = Étape { $n } : { $name } — { $detail }
chat-trace-round-bare = Étape { $n } : { $name }
chat-trace-unnamed = (outil sans nom)
chat-trace-round-declined = refus
chat-trace-no-reason = aucune raison donnée
chat-trace-not-run = non exécuté
chat-trace-args-not-run = { $arguments } — non exécuté
