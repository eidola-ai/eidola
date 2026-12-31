# The first run on a phone (src/ui/onboarding.rs), French: the
# desktop app's onboarding translations where the words are the same.

# The screen's title.
onboarding-title = Bienvenue

# The two published document titles and the id placeholder are deliberately
# absent, as on the desktop: they fall back to the English source.

onboarding-get-started-body =
    ## Commencer

    Il vous faudra des crédits pour exécuter des modèles.

    Votre compte n’est qu’un identifiant aléatoire — l’achat de crédit est la seule étape qui touche à un moyen de paiement, et même alors il nous est structurellement impossible de relier vos requêtes à celui-ci.

onboarding-link-unlinkability = Comment vos requêtes restent dissociées de votre paiement
onboarding-cta-skip-account = Continuer sans compte.
onboarding-cta-plans = Choisir une formule…
onboarding-create-failed = Impossible de créer le compte. { $reason }
onboarding-verify-failed = Impossible de vérifier ce compte. { $reason }

onboarding-accept-terms-body =
    ## Accepter les conditions

    Veuillez lire les { -fixed-terms-of-service } et la { -fixed-privacy-policy } en vigueur. Votre acceptation est enregistrée pour ce compte.
onboarding-cta-review-terms = Lire et accepter les conditions…
onboarding-cta-record-agreement = Enregistrer mon acceptation.
onboarding-cta-record-agreement-pending = Enregistrement de votre acceptation…
onboarding-terms-recorded = Votre acceptation est enregistrée.
onboarding-cta-continue = Continuer.
onboarding-accept-failed = Impossible d’enregistrer l’acceptation. { $reason }
onboarding-terms-outstanding = L’acceptation de { $documents } par ce compte n’est pas enregistrée ; ses achats seront refusés tant qu’elle ne le sera pas.
onboarding-terms-unknown = Impossible de confirmer que l’acceptation des conditions par ce compte a été enregistrée ; un achat pourrait être refusé. { $reason }
