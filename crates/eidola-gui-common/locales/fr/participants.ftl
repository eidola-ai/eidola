# The shared participant field helpers (src/participants.rs), French.

participants-model-label = Modèle
participants-model-unset = Choisir un modèle…
participants-model-list = Modèles
participants-model-list-empty = Aucun modèle disponible.

participants-router-label = Modèle de routage
participants-router-list = Modèles de routage
# « Aucun » plutôt que « Désactivé » : l'absence de routeur est le choix par
# défaut, pas une fonctionnalité coupée.
participants-router-off = Aucun

participants-model-updated = Modèle mis à jour : { $tag } désigne désormais des poids plus récents.
participants-model-updated-local = Modèle mis à jour : { $tag } est un autre fichier que celui de la dernière réponse de cet agent.
participants-model-newer = Des poids plus récents sont disponibles sous { $tag }. Cet agent garde ceux auxquels il est épinglé.
participants-model-retiring = Ces poids seront retirés après le { $date }.
participants-model-retiring-past = Le retrait de ces poids était prévu pour le { $date }. Choisissez un autre modèle.
participants-model-retired = Ces poids sont retirés. Choisissez un autre modèle.
participants-model-weights = Poids { $hash } provenant de { $source }
participants-model-verify = Vérifiez ces poids par vous-même : { $url }
participants-model-pinned = { $model }, épinglé à { $hash }
participants-model-switch-newer = Passer aux poids plus récents
participants-model-switch-newer-for = Passer { $name } aux poids plus récents
participants-model-dismiss-update = Ignorer
participants-model-dismiss-update-for = Ignorer la mise à jour du modèle de { $name }
participants-model-unavailable = { $model } (indisponible lors de la dernière vérification)

participants-reasoning-label = Raisonnement
participants-reasoning-default = Par défaut
participants-reasoning-off = Désactivé
participants-reasoning-on = Activé
participants-reasoning-low = Faible
participants-reasoning-medium = Moyen
participants-reasoning-high = Élevé
participants-reasoning-extra-high = Très élevé

participants-seed-label = Graine
participants-seed-placeholder = Aléatoire
participants-seed-help = Avec une graine, cet agent donne la même réponse à la même conversation avec le même modèle : régénérer la répète. Laissez le champ vide pour une nouvelle réponse à chaque fois.
participants-seed-invalid = Une graine est un nombre entier de 0 à { $max }.
participants-seed-shared = Tous les espaces où se trouve cet agent partagent sa graine : modifiez-la en modifiant le participant partagé.
