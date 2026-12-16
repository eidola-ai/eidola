# Ajustes ▸ Backends — un motor directo: tu propio nodo de inferencia de
# Eidola, al que esta app llega directamente con su token.

engines-kind = Motor de Eidola
engines-add-lead = Tu propio nodo de inferencia de Eidola, al que se llega directamente: sin pasarela, sin cuenta, sin cobros.
engines-add-url-hint = Obligatoria: la dirección en la que sirve tu nodo.
engines-add-token = Token
engines-add-token-hint = El token con el que se inició tu nodo. Puedes dejarlo para más tarde y ponerlo en los ajustes del propio motor. No se vuelve a mostrar nunca.
engines-add-note = Todo lo demás (las mediciones con las que se comprueba, los certificados de hardware) sigue esta versión de la app hasta que lo cambies en los ajustes del propio motor.
engines-token-refused-shape = Ese no es un token con el que se inicie un nodo de Eidola: tiene de 16 a 1024 caracteres ASCII visibles, sin comas. No se ha guardado nada.
engines-attention-no-token = Sin token
engines-named = { $name } (tu motor)

engines-subtitle = Tu propio nodo de inferencia de Eidola, al que se llega directamente: sin pasarela, sin cuenta, sin cobros. Su modelo se nombra como <model>@{ $backend }.
engines-disabled = Este motor está desactivado: no se le envía nada.
engines-loading = Cargando los ajustes de este motor…
engines-url = Dirección
engines-url-status = La dirección de tu nodo. Cada conexión comprueba antes su atestación.
engines-url-change-name = Cambiar la dirección del motor

engines-token = Token
engines-token-set = Puesto. Nunca se muestra, y quitar el motor lo olvida.
engines-token-unset = Sin poner: no se envía nada al motor hasta que lo esté.
engines-token-set-verb = Poner…
engines-token-replace = Reemplazar…
engines-token-set-name = Poner el token del motor
engines-token-replace-name = Reemplazar el token del motor
engines-token-clear = Borrar
engines-token-clear-name = Olvidar el token del motor
engines-token-field = El token del motor
engines-token-save-name = Guardar el token
engines-token-cancel-name = Cancelar la puesta del token

engines-model = Modelo
engines-model-unchecked = Aún sin comprobar. Comprobar pregunta al motor qué modelo sirve; no se le pregunta nada hasta que lo hagas.
engines-model-checking = Preguntando al motor…
engines-model-found = { $name } · pesos { $hash }
engines-model-check = Comprobar
engines-model-check-again = Comprobar de nuevo
engines-model-try-again = Reintentar
engines-model-check-name = Preguntar a { $backend } qué modelo sirve

engines-refused = { $refusal ->
        [disabled] El motor está desactivado, así que no se ha preguntado nada. Actívalo y vuelve a comprobar.
        [no-token] No hay token, así que no se ha preguntado nada. Pon el token y vuelve a comprobar.
        [info-unreadable] El motor no ha dicho qué modelo sirve.
        [unknown-weights] El motor sirve unos pesos ({ $hash }) que esta versión de la app no conoce, así que no se le enviará nada.
        [unverified] El motor no sirve su modelo como lo hace un despliegue verificado, así que no se le enviará nada.
        [unbound-pin] La atestación del motor coincidió con mediciones que no son las de los pesos que sirve ({ $hash }), así que no se le enviará nada.
        [wrong-token] El motor no ha aceptado el token. Reemplázalo y vuelve a comprobar.
        [weights-mismatch] El motor sirve otros pesos que los que describió. Si al volver a comprobar responde lo mismo, el nodo está mal configurado.
        [no-model] El motor no sirve el modelo que describió.
        [overloaded] El motor está ocupado con otras peticiones.
        [failed] La respuesta del motor falló a medias ({ $error }).
        [unresponsive] El motor dejó de responder a tiempo.
        [unreachable] No se ha podido llegar al motor: { $error }
        [attestation] La atestación del motor no coincidió con las mediciones con las que se comprueba, así que no se ha enviado nada: { $error }
       *[other] { $error }
    }

engines-pins = Mediciones de confianza
engines-pins-build = { $count ->
        [one] 1 medición, incluida en esta versión de la app.
       *[other] { $count } mediciones, incluidas en esta versión de la app.
    }
engines-pins-override = { $count ->
        [one] 1 medición tuya, en lugar de las de esta versión.
       *[other] { $count } mediciones tuyas, en lugar de las de esta versión.
    }
engines-pin-for = para { $name } ({ $hash })
engines-pin-any = para cualquier modelo que esta versión conozca
engines-pin-gpus = { $gpus ->
        [0] sin GPU
        [one] 1 GPU
       *[other] { $gpus } GPU
    }
engines-pin-not-trusted = de esta versión — sin confianza
engines-pin-copy-name = Copiar el pin completo de { $summary }
engines-pin-untrust-name = Retirar la confianza en la medición { $summary }
engines-pin-trust-name = Confiar en la medición { $summary } de esta versión
engines-pins-revert = Volver a las de esta versión
engines-pins-revert-name = Devolver el motor a las mediciones de esta versión
engines-pins-trust-new = Confiar en una medición…
engines-pins-trust-new-name = Confiar en una medición propia para este motor
engines-pins-add-name = Una medición en la que confiar, como su pin completo
engines-pins-add-hint = Pega el pin completo en JSON: su identidad de arranque, la política de la máquina y las GPU que atestigua. El modelo que sirva debe seguir siendo uno que esta versión de la app conozca.
engines-pins-add-submit-name = Confiar en esta medición
engines-pins-add-cancel-name = Cancelar la confianza en una medición
engines-pins-refused = Se ha rechazado ese pin: { $error }
engines-warning-name = { $summary } Este motor ya no se comprueba con las mediciones incluidas en esta versión de la app.
engines-warning-body = Este motor ya no se comprueba con las mediciones incluidas en esta versión de la app: respondes tú del despliegue, y se acepta de él cualquier modelo que esta versión conozca. Vuelve atrás salvo que sepas exactamente por qué están puestas.

space-error-engine = { $refusal ->
        [disabled] { $backend } está desactivado, así que no se le ha enviado nada. Actívalo en Settings ▸ Backends ▸ { $backend }.
        [no-token] { $backend } no tiene token, así que no se ha enviado nada. Ponlo en Settings ▸ Backends ▸ { $backend }.
        [info-unreadable] { $backend } no ha dicho qué modelo sirve, así que no se ha enviado nada. Compruébalo en Settings ▸ Backends ▸ { $backend }.
        [unknown-weights] { $backend } sirve unos pesos ({ $hash }) que esta versión de la app no conoce, así que no se ha enviado nada.
        [unverified] { $backend } no sirve su modelo como lo hace un despliegue verificado, así que no se ha enviado nada.
        [unbound-pin] La atestación de { $backend } coincidió con mediciones que no son las de los pesos que sirve ({ $hash }), así que no se ha enviado nada.
        [wrong-token] { $backend } no ha aceptado su token, así que no hay respuesta. Reemplázalo en Settings ▸ Backends ▸ { $backend }.
        [weights-mismatch] { $backend } sirve otros pesos que los que describió, así que no hay respuesta. Vuelve a comprobarlo en Settings ▸ Backends ▸ { $backend }.
        [no-model] { $backend } no sirve el modelo que se le pidió, así que no hay respuesta. Vuelve a comprobarlo en Settings ▸ Backends ▸ { $backend }.
        [overloaded] { $backend } está ocupado con otras peticiones, así que no hay respuesta. Inténtalo de nuevo en un momento.
        [failed] La respuesta de { $backend } falló a medias ({ $error }), así que no se ha guardado. Inténtalo de nuevo.
        [unresponsive] { $backend } dejó de responder a tiempo, así que su respuesta no se ha guardado. Inténtalo de nuevo, o comprueba que está en marcha.
       *[other] { $backend } rechazó la petición: { $error }
    }
