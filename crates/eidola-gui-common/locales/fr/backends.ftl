# Réglages ▸ Backends — la liste des backends et le détail de chacun
# (src/backends_settings/), en français.

## La liste

backends-title = Backends
backends-lead = Où les requêtes de vos agents peuvent aller. Ouvrez un backend pour le voir et le modifier.
backends-loading = Chargement des backends…
backends-load-failed = Impossible de lire vos backends.
backends-retry = Réessayer
backends-stale = Actualisation impossible — réessayer
backends-row-name = { $name }
backends-kind-eidola = Service Eidola
backends-kind-local = Sur cet ordinateur
backends-kind-openai = Serveur compatible OpenAI
backends-state-on = Activé
backends-state-off = Désactivé
backends-state-local = { $count ->
        [0] Aucun modèle ajouté
        [one] 1 modèle
       *[other] { $count } modèles
    }{ $loaded ->
        [0] {""}
        [one] , { $loaded } chargé
       *[other] , { $loaded } chargés
    }
backends-attention-overrides = Réglages de confiance remplacés
backends-attention-local = { $count ->
        [one] { $count } demande votre attention
       *[other] { $count } demandent votre attention
    }
backends-add = Ajouter un backend…
backends-add-name = Ajouter un backend

## Le cadre d'un détail

backends-back = ‹ Tous les backends
backends-back-name = Revenir à la liste des backends
backends-enable = Activer
backends-disable = Désactiver
backends-enable-name = Activer { $name }
backends-disable-name = Désactiver { $name }
backends-remove = Retirer
backends-remove-name = Retirer { $name }
backends-disabled-marker = désactivé
backends-save = Enregistrer
backends-cancel = Annuler
backends-copy = Copier
backends-error-about = { $subject } : { $message }
backends-error-dismiss-name = Ignorer le message concernant { $subject }

## Ajouter

backends-add-heading = Ajouter un backend
backends-add-kind = Type
backends-add-kind-name = Ajouter un backend : { $kind }
backends-add-id = Nom
backends-add-id-hint = Minuscules, chiffres et tirets. Les modèles se désignent par <model>@<name>.
backends-add-url = URL de base
backends-add-key = Clé d’API
backends-add-key-hint = Facultative ; envoyée comme jeton porteur (bearer).
backends-add-submit = Ajouter
backends-add-submit-name = Ajouter ce backend
backends-add-cancel-name = Annuler l’ajout d’un backend
backends-adding = Ajout…

## Le service Eidola

backends-eidola-subtitle = Inférence confidentielle par le service Eidola : matériel attesté, crédits anonymes. Désactivez-le pour fonctionner sans compte, sur cet ordinateur uniquement.
backends-eidola-disabled = Sans compte, sur cet ordinateur uniquement. Activez Eidola pour créer ou associer un compte et acheter des crédits d’inférence confidentielle.
backends-eidola-loading = Chargement des réglages de connexion…
backends-eidola-warning-title = Réglages de confiance remplacés
backends-eidola-overridden = Remplacé : { $list }.
backends-eidola-overridden-url = URL de base
backends-eidola-overridden-measurements = mesures de confiance
backends-eidola-overridden-root-ca = AC racine matérielle
backends-eidola-overridden-intermediate-ca = AC intermédiaire matérielle
backends-eidola-warning-body = Ce client n’effectue plus ses vérifications par rapport à la racine de confiance intégrée à ce binaire. Revenez à la valeur épinglée, sauf si vous savez exactement pourquoi ces valeurs sont définies.
backends-eidola-warning-name = { $summary } Ce client n’effectue plus ses vérifications par rapport à la racine de confiance intégrée à ce binaire.
backends-eidola-url = URL de base
backends-eidola-url-override = Remplacement — la valeur épinglée intégrée est { $pin }.
backends-eidola-url-pin = Valeur épinglée intégrée — vérifiée par rapport à la racine de confiance de cette version.
backends-eidola-row-status = { $row } : { $status }
backends-eidola-revert = Revenir à la valeur épinglée
backends-eidola-url-revert-name = Remettre l’URL de base à la valeur épinglée
backends-eidola-change = Modifier…
backends-eidola-url-change-name = Modifier l’URL de base
backends-eidola-measurements = Mesures de confiance
backends-eidola-measurements-override = { $count ->
        [one] { $count } mesure que vous avez ajoutée — remplace la valeur épinglée.
       *[other] { $count } mesures que vous avez ajoutées — remplacent la valeur épinglée.
    }
backends-eidola-measurements-pin = 1 mesure — épinglée à la compilation.
backends-eidola-measurements-revert-name = Remettre les mesures de confiance à la valeur épinglée
backends-eidola-trust-new = Faire confiance à une mesure…
backends-eidola-trust-new-name = Faire confiance à une nouvelle mesure
backends-eidola-add-measurement-name = Ajouter une mesure de confiance
backends-eidola-add-measurement-submit-name = Ajouter la mesure de confiance
backends-eidola-add-measurement-cancel-name = Annuler l’ajout d’une mesure
backends-eidola-open-record = Examiner les preuves d’attestation dans le Registre ({ $chord })
backends-eidola-open-record-name = Examiner les preuves d’attestation dans le Registre
backends-eidola-pin-not-trusted = épinglée — confiance non accordée
backends-eidola-measurement-copy-name = Copier la mesure { $summary }
backends-eidola-untrust = Retirer la confiance
backends-eidola-untrust-name = Retirer la confiance accordée à la mesure { $summary }
backends-eidola-trust = Faire confiance
backends-eidola-trust-pin-name = Faire confiance à la mesure épinglée de cette version
backends-eidola-root-ca = AC racine matérielle
backends-eidola-intermediate-ca = AC intermédiaire
backends-eidola-ca-override = Certificat personnalisé — remplace la chaîne du fabricant AMD/Intel.
backends-eidola-ca-pin = Chaîne intégrée du fabricant AMD/Intel.
backends-eidola-ca-paste-name = Coller le PEM : { $subject }
backends-eidola-ca-set = Définir
backends-eidola-ca-set-name = Définir : { $subject }
backends-eidola-ca-cancel-name = Annuler la modification : { $subject }
backends-eidola-ca-copy-name = Copier : { $subject }
backends-eidola-ca-replace = Remplacer…
backends-eidola-ca-replace-name = Remplacer : { $subject }
backends-eidola-ca-clear = Effacer
backends-eidola-ca-clear-name = Effacer : { $subject }
backends-eidola-ca-set-custom = Définir un certificat personnalisé…
backends-eidola-ca-set-custom-name = Définir un certificat personnalisé : { $subject }
backends-eidola-domain-separator = Séparateur de domaine

## Un serveur compatible OpenAI

backends-openai-subtitle = Serveur compatible OpenAI. Ses modèles se désignent par <model>@{ $backend }.
backends-openai-no-url = pas d’URL
backends-openai-key-set = Une clé d’API est définie. Elle est envoyée comme jeton porteur (bearer).
backends-openai-key-unset = Aucune clé d’API n’est définie.
backends-openai-change-name = Modifier l’URL de base ou la clé d’API
backends-openai-key-clear = Effacer la clé
backends-openai-key-clear-name = Oublier la clé d’API de ce serveur
backends-openai-key-keep-hint = Laissez vide pour conserver la clé déjà définie, qui sera envoyée à cette URL de base.
backends-openai-save-name = Enregistrer l’URL de base et la clé d’API
backends-openai-cancel-name = Annuler la modification de l’URL de base et de la clé d’API
backends-openai-pinned = Modèles épinglés : { $models }

## Le backend local

backends-local-subtitle = Des modèles sur cet ordinateur, exécutés par un moteur llama.cpp géré. Sans frais, sans compte.
backends-local-engine = Moteur : llama-server à l’emplacement { $path }
backends-local-no-engine = Cette version n’embarque pas de moteur : les modèles ne peuvent pas être chargés sur cet ordinateur. (Versions de développement : lancez `just engine`, ou faites pointer le réglage `llama_server_path` vers un llama-server.) Ajouter et télécharger des modèles fonctionne toujours.
backends-local-added = Modèles ajoutés
backends-local-loading = Chargement des modèles…
backends-local-load-failed = Impossible de lire les modèles de cet ordinateur.
backends-local-none = Aucun modèle ajouté pour l’instant. Ajoutez-en un trouvé sur cet ordinateur, ou téléchargez-en un depuis une URL.
backends-local-origin = { $source } · { $place }
backends-local-state-available = Disponible
backends-local-state-unverified = Disponible — le fichier a été touché depuis le calcul de son empreinte ; il sera vérifié à nouveau au chargement.
backends-local-state-changed = Modifié depuis son ajout — rien ne le charge tant que vous n’acceptez pas le nouveau fichier.
backends-local-state-missing = Manquant — rien à l’emplacement { $path }
backends-local-state-downloading = Téléchargement — { $received }
backends-local-state-downloading-of = Téléchargement — { $received } sur { $total }
backends-local-state-hashing = Lecture du fichier pour enregistrer son empreinte — { $hashed } sur { $total }
backends-local-state-loading = Démarrage du moteur…
backends-local-state-loaded = Chargé — à l’écoute sur 127.0.0.1:{ $port }
backends-local-state-loaded-pinned = Chargé — à l’écoute sur 127.0.0.1:{ $port } · épinglé
backends-local-accepted-hash = Accepté : { $hash }
backends-local-found-hash = Trouvé maintenant : { $hash }
backends-local-load = Charger
backends-local-load-name = Charger { $name }
backends-local-unload = Décharger
backends-local-unload-name = Décharger { $name }
backends-local-pin = Épingler
backends-local-pin-name = Épingler { $name }
backends-local-unpin = Désépingler
backends-local-unpin-name = Désépingler { $name }
backends-local-verify = Vérifier
backends-local-verify-name = Vérifier le fichier de { $name }
backends-local-forget = Oublier
backends-local-forget-name = Oublier { $name }
backends-local-delete = Supprimer
backends-local-delete-name = Supprimer { $name } et son fichier
backends-local-accept = Accepter le nouveau fichier
backends-local-accept-name = Accepter le nouveau fichier de { $name }
backends-local-cancel-name = Annuler le téléchargement de { $name }
backends-local-refused-changed = Le fichier contient désormais { $found }, et non { $accepted }, qui avait été accepté. Acceptez le nouveau fichier pour l’utiliser.
backends-local-refused-missing = Il n’y a plus rien à l’emplacement { $path }.
backends-local-refused-not-added = { $model } ne fait pas partie des modèles ajoutés ici.

backends-local-failure-download = Impossible de télécharger le modèle.
backends-local-failure-status = Impossible de télécharger le modèle : le serveur a répondu HTTP { $code }.
backends-local-failure-interrupted = Le téléchargement a été coupé en cours de route.
backends-local-failure-stalled =
    Le téléchargement a été arrêté : rien n’est arrivé pendant { $seconds ->
        [one] { $seconds } seconde
       *[other] { $seconds } secondes
    }.
backends-local-failure-part-refused = Impossible de télécharger le modèle : le serveur a répondu HTTP { $code } pour { $file }, qui est l’une des parties du modèle.
backends-local-failure-part-wrong = Impossible de télécharger le modèle : ce que le serveur a envoyé pour { $file } n’est pas cette partie du modèle.
backends-local-failure-disk-space = L’espace disque est insuffisant : ce modèle a besoin de { $needed }, et { $available } sont libres.
backends-local-failure-save = Impossible d’enregistrer le téléchargement.
backends-local-failure-name-taken = Un autre fichier nommé { $file } est apparu dans le dossier des modèles pendant le téléchargement. Il a été laissé tel quel et le téléchargement a été abandonné.
backends-local-failure-not-added = Le modèle a été téléchargé, mais n’a pas pu être ajouté.
backends-local-failure-start = Impossible de démarrer le moteur.
backends-local-failure-exited-loading = Le moteur s’est arrêté pendant le chargement du modèle.
backends-local-failure-timeout =
    Le moteur n’était toujours pas prêt après { $seconds ->
        [one] { $seconds } seconde
       *[other] { $seconds } secondes
    } : il a été arrêté.
backends-local-failure-exited = Le moteur s’est arrêté de façon inattendue.
backends-local-failure-unguarded = Le moteur a répondu sans demander sa clé : d’autres comptes de cet ordinateur auraient pu l’utiliser. Il a été arrêté.
backends-local-failure-key = Le moteur a refusé la clé avec laquelle il a été démarré : il a été arrêté.
backends-local-failure-stopped = Le moteur a été arrêté avant la fin du chargement du modèle.

backends-load-refused-unsupported = Cette version d’Eidola ne peut pas exécuter de modèles sur cet appareil.
backends-load-refused-no-engine = Cette version d’Eidola n’embarque pas de moteur : elle ne peut pas exécuter de modèles sur cet ordinateur.
backends-load-refused-wrong-backend = { $backend } n’exécute pas de modèles sur cet ordinateur.
backends-load-refused-backend-changed = { $backend } a changé pendant le chargement du modèle. Réessayez.
backends-load-refused-model-changed = { $model } a changé pendant la vérification de son fichier. Réessayez.
backends-load-refused-unreadable = Impossible de lire le fichier du modèle, { $file }.
backends-load-refused-too-large = Ce modèle a besoin d’environ { $needed } de mémoire, plus que les { $budget } que les modèles peuvent utiliser sur cet ordinateur.
backends-load-refused-no-room = Ce modèle a besoin d’environ { $needed } de mémoire, mais les modèles épinglés ou en cours d’utilisation en occupent environ { $held }. Désépinglez-en ou déchargez-en un dans Réglages ▸ Backends.
backends-load-refused-no-port = Impossible d’attribuer un port au moteur sur cet ordinateur.
backends-load-refused-key-file = Impossible d’enregistrer la clé du moteur : il n’a pas été démarré.
backends-load-refused-quitting = Eidola est en train de quitter : le modèle n’a pas été chargé.

## Détection

backends-local-detected = Sur cet ordinateur
backends-local-detected-lead = Les modèles GGUF qu’Ollama, LM Studio, le cache Hugging Face, llama.cpp ou vos dossiers conservent ici. Un modèle est proposé une fois ajouté ; l’ajouter lit le fichier entier pour enregistrer son empreinte.
backends-local-find = Chercher des modèles
backends-local-find-again = Chercher à nouveau
backends-local-find-name = Chercher des modèles sur cet ordinateur
backends-local-looking = Recherche…
backends-local-detected-none = Aucun modèle GGUF trouvé.
backends-local-detect-failed = Impossible de chercher des modèles : { $error }
backends-local-add = Ajouter
backends-local-add-name = Ajouter { $name }
backends-local-adding = Ajout…
backends-local-added-as = Ajouté sous le nom { $model }
backends-local-source-download = Téléchargé
backends-local-source-store = Dossier de modèles d’Eidola
backends-local-source-ollama = Ollama
backends-local-source-lmstudio = LM Studio
backends-local-source-huggingface = Cache Hugging Face
backends-local-source-llamacpp = Cache llama.cpp
backends-local-source-folder = Vos dossiers
backends-local-source-file = Fichiers isolés

## Dossiers

backends-local-folders = Dossiers
backends-local-folders-lead = La détection cherche aussi dans les dossiers que vous ajoutez ici.
backends-local-folder-path = Chemin du dossier
backends-local-folder-add = Ajouter le dossier
backends-local-folder-add-name = Ajouter ce dossier
backends-local-folder-saving = Enregistrement…
backends-local-folder-remove-name = Ne plus chercher dans { $path }

## Depuis une URL

backends-local-url-heading = Depuis une URL
backends-local-url-lead = Collez un lien direct vers un .gguf ou la page d’un fichier Hugging Face.
backends-local-url-name = URL du modèle
backends-local-download = Télécharger
backends-local-download-name = Télécharger depuis l’URL

## Passerelles Eidola ajoutées

backends-kind-gateway = Passerelle Eidola
backends-add-gateway-url-hint = Facultatif. Laissez vide pour utiliser l’adresse d’Eidola.
backends-add-gateway-note = Tout le reste (les mesures par rapport auxquelles elle est vérifiée, les certificats matériels) suit cette version de l’application jusqu’à ce que vous le changiez dans les réglages de la passerelle.
backends-add-restore = Restaurer { $backend }
backends-gateway-subtitle = Une passerelle Eidola, vérifiée par rapport aux mesures de cette version sauf indication contraire ci-dessous. Ses modèles se désignent par <model>@{ $backend }.
backends-gateway-disabled = Cette passerelle est désactivée : rien ne lui est envoyé, pas même une récupération, et son compte et son portefeuille restent tels quels. Les identifiants de dépense restés en cours reviennent dès qu’elle est réactivée.
backends-eidola-url-gateway = L’adresse de cette passerelle. Celle d’Eidola est { $pin }.
backends-holding-account = Un compte
backends-holding-credits = { $count ->
        [one] { $credits } crédit
       *[other] { $credits } crédits
    }
backends-holding-spending = { $count ->
        [one] { $count } requête en cours ou remboursement à venir
       *[other] { $count } requêtes en cours ou remboursements à venir
    }
backends-holding-issuances = { $count ->
        [one] { $count } achat de crédits encore sans réponse
       *[other] { $count } achats de crédits encore sans réponse
    }
backends-holding-history = { $count ->
        [one] L’historique de { $count } identifiant de dépense
       *[other] L’historique de { $count } identifiants de dépense
    }
backends-removal-checking = Vérification de ce que détient cette passerelle…
backends-removal-name = Retirer { $name }
backends-removal-title = { $name } détient des éléments qu’un retrait conserverait
backends-removal-body = La retirer conserve tout cela sur cet ordinateur. Elle revient, telle quelle, si vous ajoutez à nouveau un backend nommé { $backend }.
backends-removal-export = Enregistrer le fichier de récupération du compte
backends-removal-export-name = Enregistrer le compte de cette passerelle dans un fichier de récupération
backends-removal-saving = Enregistrement…
backends-removal-saved = Enregistré dans { $path }. Conservez-le en lieu sûr : il contient le secret du compte.
backends-removal-confirm = Retirer en les conservant
backends-removal-confirm-name = Retirer { $name } en conservant son compte et son portefeuille
backends-removal-keep = Garder la passerelle
backends-removal-cancel-name = Garder { $name }
backends-refused-held = { $backend } détient désormais { $holdings }. Ouvrez-la et choisissez à nouveau « Retirer » pour voir ce qu’un retrait conserverait.
backends-refused-restorable = Un backend retiré nommé { $backend } détient encore { $holdings }. Restaurez-le pour les récupérer, ou ajoutez celui-ci sous un autre nom.
backends-refused-disabled = { $backend } est désactivée, donc rien ne lui a été envoyé. Activez-la dans Réglages ▸ Backends pour l’utiliser ; son compte et son portefeuille sont conservés, et les identifiants de dépense restés en cours reviennent dès qu’elle est activée.
backends-models-failed = Les modèles de { $backend } n’ont pas pu être listés : { $reason }
backends-models-retry-name = Réessayer de lister les modèles de { $backend }
