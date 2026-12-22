# The Record (src/record.rs), French.

record-title = Registre
record-sections = Sections du Registre
record-section-attestations = Attestations
record-section-requests = Requêtes
record-section-spending = Dépenses

record-refresh = Actualiser
record-refresh-new = Nouvelles entrées — actualiser

record-loading = Chargement…
record-load-more = Charger la suite…
record-loading-more = Chargement de la suite…
record-empty-attestations = Aucune attestation enregistrée pour l'instant.
record-empty-requests = Aucune requête enregistrée pour l'instant.
record-empty-spending = Rien de dépensé pour l'instant.

record-no-attestation = Le Registre ne contient aucune attestation { $hash }.
record-no-request = Le Registre ne contient aucune requête { $id }.

record-attestation-name = Attestation { $hash }
record-pcr = pcr { $digest }
record-no-pcr = aucune empreinte pcr
record-connections =
    { $count ->
        [one] { $number } connexion
       *[other] { $number } connexions
    }

record-request-name = { $request } — { $outcome }
record-failed = échec
record-no-response = pas de réponse
record-duration = { $ms } ms
record-attempt = tentative { $number }
record-credential = identifiant { $nonce }
record-attested = attestée

record-credential-state =
    { $state ->
        [active] identifiant { $nonce } · actif
        [spending] identifiant { $nonce } · en cours
        [spent] identifiant { $nonce } · dépensé
        [expired] identifiant { $nonce } · expiré
       *[other] identifiant { $nonce } · { $state }
    }
record-credits =
    { $count ->
        [one] { $credits } crédit
       *[other] { $credits } crédits
    }
record-credits-held =
    { $count ->
        [one] { $credits } crédit retenu
       *[other] { $credits } crédits retenus
    }
record-credits-charged =
    { $count ->
        [one] { $credits } crédit facturé
       *[other] { $credits } crédits facturés
    }
record-in-space = dans « { $title } »
record-in-untitled-space = dans un espace sans titre

record-detail = Détail de l'entrée
record-detail-loading = Chargement de l'entrée
record-back = ‹ { $section }
record-back-name = Retour : { $section }

record-field-hash = Hash
record-field-pcr = Empreinte PCR
record-field-recorded = Enregistrée
record-field-size = Taille
record-field-request = Requête
record-field-endpoint = Adresse
record-field-transport = Transport
record-field-status = État
record-field-sent = Envoyée
record-field-attestation = Attestation
record-field-credential = Identifiant
record-field-retry = Nouvelle tentative
record-field-space = Espace

record-status-error = { $status } — { $error }
record-status-no-response-error = pas de réponse — { $error }
record-status-no-response = aucune réponse enregistrée
record-attempt-retry = tentative { $number } — reprise de { $id }
record-open-attestation = Ouvrir l'attestation { $hash }
record-open-space = Ouvrir l'espace { $title }

record-payload =
    { $kind ->
        [request-headers] En-têtes de la requête
        [request-body] Corps de la requête
        [response-headers] En-têtes de la réponse
        [response-body] Corps de la réponse
       *[document] Document
    }
record-payload-copy = Copier
record-payload-copy-name =
    { $kind ->
        [request-headers] Copier les en-têtes de la requête
        [request-body] Copier le corps de la requête
        [response-headers] Copier les en-têtes de la réponse
        [response-body] Copier le corps de la réponse
       *[document] Copier le document
    }
record-payload-copied =
    { $kind ->
        [request-headers] En-têtes de la requête copiés
        [request-body] Corps de la requête copié
        [response-headers] En-têtes de la réponse copiés
        [response-body] Corps de la réponse copié
       *[document] Document copié
    }
record-payload-none = (rien d'enregistré)
record-payload-empty = (vide)
record-payload-capped = Les 64 premiers Kio sur { $size } sont affichés — Copier emporte toutes les données.
