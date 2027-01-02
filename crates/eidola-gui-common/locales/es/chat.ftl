# The conversation (src/space.rs and src/space_view/), Spanish.

# --- Who wrote a post (src/space.rs) ---

chat-author-you = Tú
chat-author-system = Sistema
chat-author-error = Error
chat-author-elsewhere = otro espacio
chat-backend-local = Local
chat-time-now = ahora

# --- The window (src/space_view/mod.rs) ---

chat-window-untitled = Nuevo espacio
chat-page-untitled = Nueva conversación
chat-conversation = Conversación
chat-dismiss = Descartar
chat-retry = Reintentar
chat-retry-label = Volver a pedir una respuesta
chat-copy = Copiar
chat-copy-error-label = Copiar el mensaje de error
chat-error-name = La solicitud falló
chat-quote-elsewhere-name = La cita lleva a otro lugar
chat-quote-elsewhere = Ese pasaje se citó de una conversación en la que no participas, así que desde aquí no se puede ir a ningún sitio.
chat-paused-name = Respuestas en pausa
chat-paused = Respuestas en pausa: la conversación alcanzó su límite de respuestas seguidas ({ $limit }). Pide una respuesta para continuar.
chat-ask = Preguntar a { $name }
chat-ask-continue-label = Pedir a { $name } que continúe

# --- Spoken when a reply ends (src/space_view/mod.rs). Never shown on screen ---

chat-announce-replied = { $name } ha respondido.
chat-announce-cut-off = La respuesta de { $name } se cortó.
chat-announce-no-reply = No se escribió ninguna respuesta.

# --- A post and its buttons (src/space_view/post.rs) ---

chat-post-save = Guardar
chat-post-save-label = Guardar la edición
chat-post-cancel = Cancelar
chat-post-cancel-label = Cancelar la edición
chat-post-edit = Editar
chat-post-edit-label = Editar este mensaje
chat-post-regenerate = Regenerar
chat-post-regenerate-label = Regenerar esta respuesta
chat-draft-open = Borrador: abrir para editar
chat-loading-model = Cargando el modelo…
chat-reconnecting = Se perdió la conexión. Reconectando…
chat-thinking = Razonando…
chat-thinking-show = Mostrar el razonamiento
chat-thinking-hide = Ocultar el razonamiento

# --- The strip between a post and its replies (src/space_view/post.rs) ---

chat-branches = Ramas
chat-branch = Rama { $n } de { $total }
chat-branch-replying = Rama { $n } de { $total }, respuesta en curso
chat-branch-draft = Rama { $n } de { $total }, con un borrador
chat-band-menu = Responder o preguntar a un participante
chat-band-reply = Responder
chat-band-reply-label = Responder aquí
chat-band-ask-label = Pedir a { $name } que responda aquí
chat-band-add = Responder o preguntar
chat-band-add-ask = Preguntar

# --- Writing a post (src/space_view/composer.rs) ---

chat-composer = Redactor de mensajes
chat-composer-resize = Cambiar el tamaño del redactor
chat-composer-post = Publicar
chat-composer-post-quiet = Publicar en silencio
chat-composer-post-quiet-label = Publicar en silencio: no avisar a nadie
chat-composer-home = Ver en contexto

# --- The menu a right-click opens (src/space_view/context_menu.rs) ---

chat-menu-edit = Menú de edición
chat-menu-post = Menú del mensaje
chat-menu-cut = Cortar
chat-menu-copy = Copiar
chat-menu-paste = Pegar
chat-menu-select-all = Seleccionar todo
chat-menu-quote = Citar
chat-menu-quote-reply = Citar en una respuesta
chat-menu-quote-elsewhere = Citar en otro lugar…
chat-menu-quoted-by = Citado por…

# --- The map along the window’s edge (src/space_view/minimap.rs) ---

chat-map = Mapa de la conversación
chat-map-responding = { $name }, respondiendo
chat-map-draft = Borrador
chat-map-post = Mensaje
chat-map-node = { $name }: { $snippet }
chat-map-node-matches = { $node }. { $matches }

# --- Quoting into another conversation (src/space_view/references.rs) ---

chat-quote-into-name = Citar en otra conversación
chat-quote-into-heading = Citar en
chat-quote-into-meaning-name = Qué implica citar allí
chat-quote-into-meaning = Este pasaje será visible para todos los participantes de { $title }. Al citarlo se copia: las ediciones posteriores aquí no lo cambiarán allí.
chat-quote-into-confirm = Citar allí
chat-quote-into-confirm-label = Citar en { $title }
chat-quote-into-cancel = Cancelar
chat-quote-into-list = Conversaciones
chat-quote-into-failed = No se pudieron cargar tus conversaciones.
chat-quote-into-loading = Cargando…
chat-quote-into-empty = Aún no hay otras conversaciones.
chat-quote-into-retry = No se pudo actualizar: reintentar
chat-quote-into-retry-label = Reintentar
chat-space-untitled = Espacio sin título

# --- The quoted passages listed under a post (src/space_view/references.rs) ---

chat-reference = Referencia { $index }: { $name } — { $passage }
chat-reference-ended = Referencia { $index }: { $name } — { $ending } — { $passage }
chat-reference-earlier = citó una versión anterior
chat-reference-whole = mencionado
chat-reference-remove = Quitar esta referencia
chat-reference-keep = Conservar esta referencia
chat-reference-undo = deshacer
chat-reference-embed = insertar
chat-reference-embed-label = Insertar esta cita en el borrador
chat-reference-drop = Quitar esta cita

# --- What an agent did before replying (src/space_view/traces.rs) ---

chat-trace-show = Mostrar lo que hizo este turno
chat-trace-hide = Ocultar lo que hizo este turno
chat-trace-by = { $name } — { $summary }
chat-trace-declined = declinó responder
chat-trace-calls =
    { $count ->
        [one] { $calls } llamada a herramientas
       *[other] { $calls } llamadas a herramientas
    }
chat-trace-declined-calls =
    { $count ->
        [one] declinó responder · { $calls } llamada a herramientas
       *[other] declinó responder · { $calls } llamadas a herramientas
    }
chat-trace-unanswered-calls =
    { $count ->
        [one] { $calls } llamada a herramientas · sin respuesta
       *[other] { $calls } llamadas a herramientas · sin respuesta
    }
chat-trace-unanswered = sin respuesta
chat-trace-activity = actividad
chat-trace-round = Ronda { $n }: { $name } — { $detail }
chat-trace-round-bare = Ronda { $n }: { $name }
chat-trace-unnamed = (herramienta sin nombre)
chat-trace-round-declined = declinó
chat-trace-no-reason = sin indicar el motivo
chat-trace-not-run = no se ejecutó
chat-trace-args-not-run = { $arguments } — no se ejecutó
