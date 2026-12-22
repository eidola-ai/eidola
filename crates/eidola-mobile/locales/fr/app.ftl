app-starting = Ouverture…
app-start-failed = Eidola n’a pas pu ouvrir ses données sur cet appareil.
app-start-failed-detail = { $reason }

nav-back = Retour
nav-copy = Copier
nav-copy-label = Copier { $label }
app-confirm-failed = Le shell autour de cette application n’a pas confirmé cette version : rien de ce que vous feriez maintenant ne serait conservé. { $reason }
nav-copied = Copié
nav-labelled = { $label } : { $value }
nav-unavailable = Indisponible pour l’instant
shell-refused =
    { $kind ->
        [io] Le shell n’a pas pu lire ou écrire ses fichiers.
        [not-found] Le shell n’a pas trouvé ce qui était demandé.
        [unknown] Le shell ne sait pas faire cela.
       *[other] Le shell a refusé la demande.
    }
shell-unreachable = Le shell autour de cette application n’a pas répondu.
shell-unreadable = Le shell a donné une réponse que cette application ne sait pas lire.
shell-contract = Cette application a besoin d’un shell plus récent : celui-ci utilise la version { $contract } du contrat, et l’application a besoin de la version { $needed } ou ultérieure.
