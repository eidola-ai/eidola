# Settings ▸ Space Templates, French. « Modèle d'espace » is spelled out
# wherever « modèle » alone would read as an AI model.

templates-title = Modèles d’espace
templates-lead = Les modèles d’espace décident qui se trouve dans un nouvel espace. « Nouvel espace » utilise celui par défaut ; le menu Espace propose les autres.
templates-load-failed = Impossible de charger vos modèles d’espace.
templates-new = Nouveau modèle d’espace…
templates-new-name = Nouveau modèle d’espace

templates-summary = réponses en chaîne : { $limit } · { $names }
templates-summary-router = réponses en chaîne : { $limit } · routage { $router } · { $names }
templates-no-agents = aucun agent
templates-default-tag = par défaut
templates-default-name = { $name } — le modèle d’espace par défaut
templates-set-default = Utiliser par défaut
templates-set-default-name = Utiliser { $name } comme modèle d’espace par défaut

templates-editor-name = Modifier { $name }
templates-name = Nom du modèle d’espace
templates-save = Enregistrer le modèle d’espace
templates-cascade-help = Le nombre de réponses d’agents à la suite avant qu’un espace ne fasse une pause.
templates-router-cost = Chaque message des espaces créés à partir de ce modèle d’espace passe par ce modèle, facturé à l’appel. Le routage par un modèle local est gratuit.
templates-participants = Participants
templates-add-participant = Ajouter un participant…
templates-add-participant-name = Ajouter un participant
templates-participant-number = Participant { $number }
templates-remove-participant-number = Retirer le participant { $number }

templates-shared-name = { $name } — participant partagé
templates-shared-responds = { $policy ->
    [human] Répond aux personnes
    [all] Répond à tout
   *[explicit] Répond quand on le sollicite
}
templates-shared-model = { $policy ->
    [human] { $model } · répond aux personnes
    [all] { $model } · répond à tout
   *[explicit] { $model } · répond quand on le sollicite
}
