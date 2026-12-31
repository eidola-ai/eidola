# The first run on a phone (src/ui/onboarding.rs), Spanish: the
# desktop app's onboarding translations where the words are the same.

# The screen's title.
onboarding-title = Bienvenida

# The two published document titles and the id placeholder are deliberately
# absent, as on the desktop: they fall back to the English source.

onboarding-get-started-body =
    ## Empezar

    Necesitarás créditos para ejecutar modelos.

    Tu cuenta no es más que un identificador aleatorio: comprar crédito es el único paso en el que interviene un método de pago, e incluso entonces no podemos, por construcción, vincular tus solicitudes con él.

onboarding-link-unlinkability = Cómo tus solicitudes quedan desvinculadas de tu pago
onboarding-cta-skip-account = Continuar sin cuenta.
onboarding-cta-plans = Elegir un plan…
onboarding-create-failed = No se pudo crear la cuenta. { $reason }
onboarding-verify-failed = No se pudo comprobar esa cuenta. { $reason }

onboarding-accept-terms-body =
    ## Aceptar los términos

    Lee los documentos { -fixed-terms-of-service } y { -fixed-privacy-policy } vigentes. Tu aceptación se registra para esta cuenta.
onboarding-cta-review-terms = Revisar y aceptar los términos…
onboarding-cta-record-agreement = Registrar mi aceptación.
onboarding-cta-record-agreement-pending = Registrando tu aceptación…
onboarding-terms-recorded = Tu aceptación ha quedado registrada.
onboarding-cta-continue = Continuar.
onboarding-accept-failed = No se pudo registrar la aceptación. { $reason }
onboarding-terms-outstanding = La aceptación de { $documents } por parte de la cuenta no está registrada, así que sus compras se rechazarán hasta que lo esté.
onboarding-terms-unknown = No se pudo confirmar si quedó registrada la aceptación de los términos por parte de la cuenta, así que una compra podría rechazarse. { $reason }
