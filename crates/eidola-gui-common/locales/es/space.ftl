# The conversation window (src/space_view/mod.rs), Spanish.

space-error-archived = Esta conversación está archivada, así que no puede recibir nuevas respuestas.
space-error-not-joined = Tus agentes abrieron esta conversación entre ellos. Puedes leerla entera; para cambiar algo o volver a pedirlo aquí, participa primero publicando un mensaje.

space-footnote-delegation-concluded = llegó a su fin
space-footnote-delegation-concluded-truncated = llegó a su fin, con una respuesta cortada en su límite de longitud
space-footnote-delegation-paused = alcanzó su límite de respuestas ({ $depth } de { $limit })
space-footnote-delegation-paused-truncated = alcanzó su límite de respuestas ({ $depth } de { $limit }), con una respuesta cortada en su límite de longitud
space-footnote-delegation-budget = agotó sus { $limit } turnos
space-footnote-delegation-budget-truncated = agotó sus { $limit } turnos, con una respuesta cortada en su límite de longitud
space-footnote-delegation-failed = se detuvo: { $reason ->
        [upstream] no se pudo contactar con el modelo
        [funding] no se pudo pagar el turno
        [configuration] algo en su configuración
       *[other] no se pudo completar un turno
    }

space-regenerating = Regenerando…
space-error-model-unavailable = { $model } ya no está disponible en su backend, y ningún otro modelo responderá en su lugar. No se envió nada ni se cobró nada: elige otro modelo e inténtalo de nuevo.
space-error-model-not-serving = { $model } no está disponible ahora mismo: nada lo está sirviendo, y ningún otro modelo responderá en su lugar. No se envió nada ni se cobró nada: vuelve a intentarlo en un rato o elige otro modelo.
space-error-local-model-not-added = { $model } se ejecuta en este ordenador, pero no es uno de los modelos añadidos en él, así que no se envió nada. Añade o descarga un modelo en Ajustes ▸ Backends ▸ Local, o elige otro, y vuelve a intentarlo.
space-error-local-model-missing = El archivo de { $model } ya no está ({ $path }), así que no se envió nada. Vuelve a ponerlo, u olvida el modelo en Ajustes ▸ Backends ▸ Local y elige otro.
space-error-local-model-changed = El archivo de { $model } ha cambiado desde que se añadió, así que no se envió nada. Si querías cambiarlo, acepta el archivo nuevo en Ajustes ▸ Backends ▸ Local; si no, vuelve a poner el anterior.
space-error-hold-exceeds-denomination = Esta respuesta podría costar más de lo que una sola solicitud puede retener, así que la solicitud no se envió ni se cobró nada por ella. Es posible que añadir crédito no lo cambie: prueba con una conversación más corta o con otro modelo.
space-regenerating-elsewhere = Esta respuesta ya se está regenerando.
space-answer-cut-off = Esta respuesta se detuvo en su límite de longitud.
space-continue-answer = Continuar
space-continue-answer-label = Continuar esta respuesta desde donde se detuvo
space-continuing = Continuando…

space-highlight-picker-group = Mensajes que citan este pasaje
space-highlight-picker-group-post = Mensajes que citan pasajes de este mensaje
space-highlight-picker-heading = Citado por
space-highlight-picker-here = { $byline }: { $snippet }
space-highlight-picker-elsewhere = { $byline }, en { $space }
space-highlight-picker-elsewhere-untitled = { $byline }, en otro espacio
space-highlight-picker-unnamed = Un mensaje en { $space }
space-highlight-picker-unnamed-untitled = Un mensaje en otro espacio
space-highlight-picker-nth = { $label } ({ $n })
space-highlight-picker-ordinal = ({ $n })

space-error-issuer-key-off-calendar = El servidor de Eidola ofreció una clave de pago que no sigue el calendario público de claves, así que esta app no la usó. No se envió nada ni se cobró nada, y los créditos que ya tienes siguen funcionando.
space-error-issuer-key-second-for-epoch = El servidor de Eidola ofreció una clave de pago distinta de la que esta app ya tiene para el mismo período. Un servidor honesto usa una sola clave por período, así que esta app no aceptará créditos nuevos hasta que las claves del servidor vuelvan a coincidir. No se envió nada ni se cobró nada, y los créditos que ya tienes siguen funcionando.
space-error-issuer-key-reused = El servidor de Eidola ofreció la misma clave de pago para dos períodos distintos, algo que un servidor honesto nunca hace, así que esta app no la usó. No se envió nada ni se cobró nada, y los créditos que ya tienes siguen funcionando.
space-error-uncached-retry-unfunded = El motor de Eidola ya no tenía preparado el contexto anterior de esta conversación, y los créditos que tiene esta app no alcanzan para enviarla de nuevo completa. No se convirtió nada más de tu cuenta. Vuelve a intentarlo para enviarla como una solicitud nueva.

space-error-terms-required = Cambió el documento { -fixed-terms-of-service } o { -fixed-privacy-policy } y no se pueden convertir más créditos hasta que aceptes la versión vigente, así que esta solicitud no se envió. Revísala y acéptala en Ajustes ▸ Cuenta.
