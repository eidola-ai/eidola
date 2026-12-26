# Settings ▸ Agents, French.

agents-title = Agents
agents-lead = Chaque agent que vous avez partagé est un seul et même collègue dans tous les espaces qu’il rejoint. Ce que vous réglez ici le suit partout ; un espace peut toujours en décider autrement pour lui-même.
agents-load-failed = Impossible de charger vos agents partagés.
agents-list = Agents partagés
agents-empty = Aucun agent partagé pour l’instant. Ouvrez l’inspecteur d’un espace et choisissez « Partager cet agent… » pour lui donner une vie au-delà de cette conversation.

agents-summary = { $policy ->
    [human] { $model } · répond aux personnes
    [all] { $model } · répond à tout
   *[explicit] { $model } · répond quand on le sollicite
}
agents-summary-no-model = { $policy ->
    [human] aucun modèle · répond aux personnes
    [all] aucun modèle · répond à tout
   *[explicit] aucun modèle · répond quand on le sollicite
}

agents-notebook = Carnet
agents-notebook-name = Ouvrir le carnet de { $name }
agents-close = Fermer
agents-close-name = Fermer { $name }
agents-save-name = Enregistrer { $name }

agents-editor-name = Réglages de { $name }
agents-editor-lead = Ce sont les réglages propres à l’agent — tous les espaces où il se trouve les suivent, sauf là où un espace a défini les siens.
agents-charter = Consignes

# « Mettre hors service » plutôt que « Retirer », qui désigne déjà le retrait
# d'un participant d'un seul espace.
agents-retire = Mettre hors service
agents-retire-name = Mettre { $name } hors service
agents-retire-note = Mettre cet agent hors service le sort de la bibliothèque et archive son carnet. Ce qu’il a écrit reste en place, et cette action est irréversible.
agents-retire-cancel = Garder
agents-retire-cancel-name = Garder { $name }

agents-dismiss-name = Ignorer le message concernant { $name }
