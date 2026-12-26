# Ce qui a échoué, pour chaque erreur du cœur (src/error_copy.rs), français.

error-with-detail = { $message } Détails : « { $reason } »
error-about = { $subject } : { $message }

error-not-configured = Un élément nécessaire est absent ou n’est pas configuré.
error-driven-conversation = Cette conversation gère elle-même ses tours : un message qui demande aussi une réponse n’y est pas accepté.
error-wrong-post-kind = Cette action est impossible sur ce message.
error-network = Une requête réseau a échoué.
error-attestation = L’attestation a échoué.
error-attestation-untrusted = L’attestation a échoué : la mesure de l’enclave du serveur ne figure pas dans votre liste trusted_measurements. Ce client ne fait pas confiance à la version du serveur en cours d’exécution.
error-attestation-certificate = L’attestation a échoué : le certificat TLS ne correspond pas à l’enclave attestée.
error-no-transport = Cette version d’Eidola n’a aucun moyen d’accéder au réseau.
error-server = Le serveur a répondu par une erreur (HTTP { $code }).
error-credential = Un problème est survenu avec un identifiant de dépense du portefeuille.
error-no-account = Aucun compte pour l’instant : créez-en un pour commencer une conversation.
error-insufficient-balance = Pas assez de crédits pour envoyer. Ajoutez des crédits pour continuer.
error-provisioning-timeout = Les crédits n’étaient pas prêts à temps, car une requête ou une conversion précédente n’est pas terminée. Réessayez dans quelques minutes.
error-not-a-participant = Ce message appartient à une conversation à laquelle ce participant ne prend pas part.
error-database = La base de données locale a signalé une erreur.
error-database-in-use = Une autre copie d’Eidola a ouvert la base de données locale : celle-ci ne peut donc pas l’utiliser.
error-config = Il y a un problème avec un réglage ou une valeur.
error-account-not-saved = Le compte { $name } a été créé, mais ce profil n’a pas pu l’enregistrer.
error-backend-held = { $backend } détient encore un compte ou des crédits : le retrait n’a donc pas eu lieu.
error-backend-restorable = Un backend retiré nommé { $backend } détient encore un compte ou des crédits. Restaurez-le, ou ajoutez celui-ci sous un autre nom.
error-model-notice-stale = Cet avis concernant le modèle n’est plus d’actualité : rien n’a été modifié.
error-internal = Un problème est survenu dans Eidola.
error-local-model = Un problème est survenu avec un modèle sur l’appareil.
error-update = Un problème est survenu avec la mise à jour.
error-update-check-unreachable = La requête de la dernière version a échoué.
error-update-check-silent =
    Le serveur n’a rien envoyé pendant { $seconds ->
        [one] { $seconds } seconde
       *[other] { $seconds } secondes
    }.
error-update-check-status = Le serveur a répondu HTTP { $code }.
error-update-check-unreadable = La réponse du serveur n’a pas pu être lue comme une version.
error-update-check-tor-setup = Tor n’a pas pu être configuré sur cet ordinateur.
error-update-check-no-proxies = Le groupe ne contient aucun proxy ; ajoutez-en un dans Réglages ▸ Réseau.
error-update-check-setup = Eidola n’a pas pu se préparer à la vérification.
error-tool-loop = Les demandes d’outils du modèle n’ont pas pu aboutir : il n’y a donc pas de réponse finale.

error-request-refused = { $kind ->
    [invalid] La requête contient une valeur non valide : elle n’a donc pas été envoyée.
    [too-large] La requête est trop volumineuse : elle n’a donc pas été envoyée.
   *[unsupported] La requête demande quelque chose qui n’est pas pris en charge : elle n’a donc pas été envoyée.
}

error-delegation = { $kind ->
    [empty-brief] Une conversation déléguée a besoin d’une description du travail.
    [unknown-parent] La conversation à partir de laquelle déléguer n’existe pas.
    [parent-archived] Cette conversation est archivée : aucun travail ne peut être délégué à partir d’elle.
    [spawner] { $name } n’est pas un agent partagé participant à cette conversation et ne peut donc pas en ouvrir une.
    [too-deep] La délégation ne peut pas aller aussi loin : niveau { $count }, pour une limite de { $limit }.
    [too-many-open] Cet agent a trop de conversations déléguées ouvertes : { $count }, pour une limite de { $limit }.
    [too-many-agents] C’est trop de participants pour une seule conversation déléguée : { $count }, pour une limite de { $limit }.
    [no-model] { $name } n’a pas de modèle propre et ne répondrait donc jamais dans une conversation déléguée.
    [capability] Cette conversation n’a pas { $name } et ne peut donc pas le transmettre à une conversation déléguée.
    [not-eligible] { $name } n’est pas un agent partagé qui peut être invité dans une autre conversation.
    [has-left] { $name } ne participe plus à cette conversation et ne peut donc pas être invité dans une conversation ouverte à partir d’elle.
    [anchor] Le message à partir duquel déléguer ne fait pas partie de ceux que montre cette conversation : le résultat n’aurait nulle part où revenir.
    [nothing-to-report-to] Il n’y a rien à quoi répondre dans cette conversation : le résultat du travail délégué ne pourrait jamais y revenir.
   *[other] La conversation déléguée n’a pas été ouverte.
}

error-space-create = Impossible de créer l’espace. { $message }
error-space-rename = Impossible de renommer cet espace. { $message }
error-space-archive = Impossible d’archiver cet espace. { $message }
error-space-already-archived = Impossible d’archiver cet espace : il n’est plus dans votre bibliothèque.

error-space-discarded = Cette conversation était vide et inutilisée : elle a été supprimée à la fermeture de sa dernière fenêtre.

error-record-no-attestation = Le Registre ne contient pas l’attestation { $hash }.
error-record-no-request = Le Registre ne contient pas la requête { $name }.
