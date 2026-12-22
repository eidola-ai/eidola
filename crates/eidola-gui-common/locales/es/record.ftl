# The Record (src/record.rs), Spanish.

record-title = Registro
record-sections = Secciones del Registro
record-section-attestations = Atestaciones
record-section-requests = Solicitudes
record-section-spending = Gasto

record-refresh = Actualizar
record-refresh-new = Entradas nuevas: actualizar

record-loading = Cargando…
record-load-more = Cargar más…
record-loading-more = Cargando más…
record-empty-attestations = Aún no hay atestaciones registradas.
record-empty-requests = Aún no hay solicitudes registradas.
record-empty-spending = Aún no se ha gastado nada.

record-no-attestation = El Registro no tiene ninguna atestación { $hash }.
record-no-request = El Registro no tiene ninguna solicitud { $id }.

record-attestation-name = Atestación { $hash }
record-pcr = pcr { $digest }
record-no-pcr = sin resumen pcr
record-connections =
    { $count ->
        [one] { $number } conexión
       *[other] { $number } conexiones
    }

record-request-name = { $request } — { $outcome }
record-failed = fallida
record-no-response = sin respuesta
record-duration = { $ms } ms
record-attempt = intento { $number }
record-credential = credencial { $nonce }
record-attested = atestiguada

record-credential-state =
    { $state ->
        [active] credencial { $nonce } · activa
        [spending] credencial { $nonce } · en curso
        [spent] credencial { $nonce } · gastada
        [expired] credencial { $nonce } · caducada
       *[other] credencial { $nonce } · { $state }
    }
record-credits =
    { $count ->
        [one] { $credits } crédito
       *[other] { $credits } créditos
    }
record-credits-held =
    { $count ->
        [one] { $credits } crédito retenido
       *[other] { $credits } créditos retenidos
    }
record-credits-charged =
    { $count ->
        [one] { $credits } crédito cobrado
       *[other] { $credits } créditos cobrados
    }
record-in-space = en «{ $title }»
record-in-untitled-space = en un espacio sin título

record-detail = Detalle de la entrada
record-detail-loading = Cargando la entrada
record-back = ‹ { $section }
record-back-name = Volver a { $section }

record-field-hash = Hash
record-field-pcr = Resumen PCR
record-field-recorded = Registrada
record-field-size = Tamaño
record-field-request = Solicitud
record-field-endpoint = Dirección
record-field-transport = Transporte
record-field-status = Estado
record-field-sent = Enviada
record-field-attestation = Atestación
record-field-credential = Credencial
record-field-retry = Reintento
record-field-space = Espacio

record-status-error = { $status } — { $error }
record-status-no-response-error = sin respuesta — { $error }
record-status-no-response = ninguna respuesta registrada
record-attempt-retry = intento { $number } — reintento de { $id }
record-open-attestation = Abrir la atestación { $hash }
record-open-space = Abrir el espacio { $title }

record-payload =
    { $kind ->
        [request-headers] Encabezados de la solicitud
        [request-body] Cuerpo de la solicitud
        [response-headers] Encabezados de la respuesta
        [response-body] Cuerpo de la respuesta
       *[document] Documento
    }
record-payload-copy = Copiar
record-payload-copy-name =
    { $kind ->
        [request-headers] Copiar los encabezados de la solicitud
        [request-body] Copiar el cuerpo de la solicitud
        [response-headers] Copiar los encabezados de la respuesta
        [response-body] Copiar el cuerpo de la respuesta
       *[document] Copiar el documento
    }
record-payload-copied =
    { $kind ->
        [request-headers] Encabezados de la solicitud copiados
        [request-body] Cuerpo de la solicitud copiado
        [response-headers] Encabezados de la respuesta copiados
        [response-body] Cuerpo de la respuesta copiado
       *[document] Documento copiado
    }
record-payload-none = (nada registrado)
record-payload-empty = (vacío)
record-payload-capped = Se muestran los primeros 64 KiB de { $size }; Copiar incluye todos los datos.
