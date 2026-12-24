
# Every verified intermediate release is listed, oldest first.
updates-skipped-versions = Versions vérifiées sautées : { $versions }
updates-checkpoint = Installez cette version avant de passer aux versions suivantes.

updates-check = Vérifier maintenant
updates-check-running = Vérification…
updates-this-build = Cette version
updates-checking = Recherche de mises à jour…
updates-checking-note = Connexion au flux des versions.
updates-none-yet = Aucune recherche de mise à jour n’a encore abouti.
updates-up-to-date = Eidola est à jour.
updates-latest-release = Dernière version publiée : v{ $version }
updates-latest-none = Aucune version n’est encore marquée comme la dernière.
updates-last-checked = { $unit ->
   *[now] Dernière vérification : à l’instant
    [minutes] Dernière vérification : il y a { $count } min
    [hours] Dernière vérification : il y a { $count } h
    [days] Dernière vérification : il y a { $count } j
}
updates-check-failed = Impossible de rechercher des mises à jour (hors ligne ?).
updates-last-attempt = { $unit ->
   *[now] Dernière tentative : à l’instant
    [minutes] Dernière tentative : il y a { $count } min
    [hours] Dernière tentative : il y a { $count } h
    [days] Dernière tentative : il y a { $count } j
}
updates-reported = « { $detail } »

updates-available = Eidola v{ $version } est disponible
updates-accepted = Vous avez accepté les changements de cette version après avoir examiné l’avertissement.
updates-install = Installer et redémarrer
updates-downloading = Téléchargement…
updates-restart = Redémarrer pour mettre à jour
updates-installing = Installation…
updates-restarting = Redémarrage…
updates-try-again = Réessayer
updates-view-release = Voir la version…
updates-verified = Vérifiée · { $summary }

updates-failed-nothing-offered = La mise à jour n’a pas été installée : la dernière recherche ne propose aucune mise à jour vérifiée. Relancez la recherche.
updates-failed-offer-changed = La mise à jour n’a pas été installée : la version trouvée maintenant ({ $found }) n’est pas celle que proposait la dernière recherche ({ $offered }). Relancez la recherche.
updates-failed-unreachable = La mise à jour n’a pas été installée : la version n’a pas pu être récupérée.
updates-failed-rejected = La mise à jour n’a pas été installée : la version n’a pas pu être vérifiée.
updates-failed-download = La mise à jour n’a pas été installée : elle n’a pas pu être téléchargée.
updates-failed-unsound = La mise à jour n’a pas été installée : ce qui a été téléchargé n’a pas satisfait aux contrôles.
updates-failed-storage = La mise à jour n’a pas été installée : elle n’a pas pu être écrite sur cet ordinateur.
updates-failed-declined = La mise à jour n’a pas été installée : l’installer demande le mot de passe d’un administrateur, et aucun n’a été donné.
updates-failed-no-authorizer = La mise à jour n’a pas été installée : installer un paquet demande un administrateur, et `pkexec` n’est pas disponible pour en demander un.
updates-failed-command = Pour l’installer vous-même, lancez : { $command }
updates-failed-not-writable = La mise à jour n’a pas été installée : cet utilisateur ne peut pas écrire dans { $directory }. Téléchargez { $url } et remplacez le fichier à la main.
updates-failed-not-replaced = La mise à jour n’a pas été installée : elle n’a pas pu prendre la place de cette version.
updates-failed-tor-setup = La mise à jour n’a pas été installée : Tor n’a pas pu être configuré sur cet ordinateur.
updates-failed-no-proxies = La mise à jour n’a pas été installée : le groupe ne contient aucun proxy ; ajoutez-en un dans Réglages ▸ Réseau.
updates-failed-setup = La mise à jour n’a pas été installée : Eidola n’a pas pu se préparer à la récupérer.
updates-failed-missing = La mise à jour n’a pas été installée : Eidola ne se trouve plus dans { $path }.
updates-failed-wrong-platform = La mise à jour n’a pas été installée : elle est réservée à macOS.
updates-failed-interrupted = La mise à jour a été interrompue avant de donner un résultat. Relancez la recherche de mises à jour.
updates-failed-restart = La mise à jour est installée, mais Eidola n’a pas pu redémarrer pour l’utiliser.
updates-failed-other = La mise à jour n’a pas été installée.

updates-refused-translocated = macOS exécute Eidola depuis un emplacement temporaire, car il a été ouvert là où il a été téléchargé. Placez-le dans Applications et rouvrez-le pour le mettre à jour.
updates-refused-nix = Cette copie d’Eidola a été installée avec Nix. Mettez-la à jour par le profil Nix qui l’a installée.
updates-refused-mobile = L’application mobile se met à jour par ses propres moyens, pas avec cet installateur.
updates-refused-unmanaged = Cette copie d’Eidola est une version de développement ou une archive décompressée, que le programme de mise à jour ne remplace pas. Téléchargez la version publiée et installez-la.
updates-refused-architecture = Aucune version n’est publiée pour cette architecture ({ $arch }).
updates-refused-unpublished = La version { $version } ne publie rien pour ce type d’installation. Installez-la à la main depuis la page de la version.
updates-refused-other = Cette installation ne peut pas se mettre à jour elle-même.

updates-warning = Avertissement de sécurité
updates-unverifiable = La version marquée comme la dernière (v{ $version }) n’a pas pu être vérifiée.
updates-unverifiable-consequence = Eidola a bloqué cette mise à jour. La version pourrait ne pas être sûre. Consultez les détails de la vérification avant toute autre action.
updates-insufficient = Mise à jour intégrée bloquée pour Eidola v{ $version }. { $summary }
updates-insufficient-consequence = Les signatures ont été vérifiées. Trop peu de personnes ont affirmé toutes les déclarations exigées. Eidola ne peut pas installer cette version.
updates-diagnostic = Échec de la vérification
updates-review-version = Examen requis pour Eidola v{ $version }
updates-review-note = Les signatures ont été vérifiées. Examinez les différences avant d’autoriser cette mise à jour. L’installation demande une action distincte.
updates-difference-expected = Attendu    { $value }
updates-difference-attested = Attesté    { $value }
updates-difference-absent = absent
updates-treat-as-update = Traiter comme une mise à jour

updates-summary = { $count ->
    [one] { $count } attestation complète · minimum exigé : { $required }
   *[other] { $count } attestations complètes · minimum exigé : { $required }
}
updates-omissions = Un attestant n’a pas affirmé une déclaration
updates-omission = { $name } n’a pas affirmé { $claim }
updates-signed-note = Note signée
updates-no-note = Aucune note fournie.
updates-attestations = Détails des attestations
updates-signing-key = SHA-256 de la clé de signature
updates-claim-affirmed = ✓ { $name } · Attestée
updates-claim-unaffirmed = ✕ { $name } · Non affirmée
updates-no-attestation = Aucune attestation de { $name } dans cette version
updates-no-attestation-key = Aucune attestation dans cette version pour la clé
updates-notes = Notes de version
updates-authorization = Autorisation de la version
updates-statement-sha256 = SHA-256 de la déclaration de version signée
updates-authorizing-key = SHA-256 de la clé qui autorise
updates-ci = Signature de GitHub Actions
updates-manifest-signer = Manifeste signé par
updates-issuer = Émetteur
updates-source-commit = Commit source certifié
updates-runner = Exécuteur de la signature
updates-manifest-sha256 = SHA-256 du manifeste d’artefacts
updates-run = Exécution de la signature
updates-code = Changements du code
updates-installed-commit = Commit installé
updates-offered-commit = Commit proposé
updates-compare = Comparer les commits
updates-source = Voir le code source
updates-installed-guarantees = Garanties installées
updates-offered-guarantees = Garanties proposées
updates-privacy = Garanties de confidentialité
updates-privacy-changed = Garanties de confidentialité · Texte modifié
updates-privacy-unchanged = Garanties de confidentialité · Inchangées
updates-installed-document = SHA-256 du document installé
updates-offered-document = SHA-256 du document proposé
updates-detail = Détails

updates-progress-downloading = Eidola v{ $version } est en cours de téléchargement.
updates-progress-ready = Eidola v{ $version } est téléchargé. Redémarrez pour l’installer.
updates-progress-installing = Eidola v{ $version } est en cours d’installation.
updates-progress-installed = Eidola v{ $version } est installé. Eidola redémarre.
