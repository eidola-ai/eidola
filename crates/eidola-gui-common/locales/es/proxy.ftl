# Ajustes ▸ Proxy — el proxy de inferencia local (src/proxy_settings.rs), español.

proxy-lead = Permite que otras herramientas de este ordenador usen los modelos a los que llegas con Eidola. Hablan la API de OpenAI o la de Anthropic, y cada respuesta que piden queda anotada en el Registro. Lo demás depende de adónde vaya: el servicio alojado de Eidola está atestiguado y se paga desde tu monedero; un modelo en el dispositivo se ejecuta en este ordenador y no cuesta nada; a un servidor que añadiste tú se llega directamente, sin atestación, bajo las condiciones de ese servidor.

proxy-serve = Atender solicitudes
proxy-serve-name = Atender solicitudes locales a través de Eidola

proxy-listening = Escuchando en { $address }
proxy-stopped = No está escuchando
proxy-listen-failed = No se pudo escuchar en esa dirección: «{ $reason }»

proxy-exposed-warning = Esta dirección es accesible desde tu red, y el proxy aún no cifra nada. Todo lo que pase por él (tus prompts y las respuestas) viaja sin cifrar.

proxy-address = Dirección
proxy-address-name = La dirección IP en la que escucha el proxy
proxy-port-name = El puerto en el que escucha el proxy
proxy-binding-change = Cambiar…
proxy-binding-save = Guardar
proxy-binding-cancel = Cancelar

proxy-backends = Backends
proxy-backends-note = Solo se puede llegar a lo que marques aquí. A una herramienta que nombre cualquier otra cosa se le dice que el modelo no existe. Pedir la lista de modelos también queda anotado en el Registro y, si es un servidor que añadiste tú, se le pide su catálogo con la clave de ese servidor.
proxy-backend-name = Ofrecer { $backend } a través del proxy
proxy-backends-empty = Aún no hay ningún backend configurado.

proxy-exposure = Modelos en el dispositivo
proxy-exposure-loaded = Solo los cargados
proxy-exposure-downloaded = Todos los descargados
proxy-exposure-note = «Todos los descargados» inicia un motor con la primera solicitud que nombre un modelo, lo que tarda un rato y ocupa memoria. «Solo los cargados» ofrece lo que ya está en ejecución.

proxy-keys = Claves de API
proxy-keys-note = Una herramienta envía su clave como token de portador o en x-api-key. Eidola solo guarda un hash, así que una clave se muestra una vez y no se puede volver a mostrar.
proxy-keys-cache-note = Una solicitud que indica su caché (un prompt_cache_key o la sesión de Claude Code) se guarda en caché con una clave propia de Eidola, nunca la de la herramienta, y esa clave cambia según el calendario de Eidola. «Caché automática» guarda también las demás solicitudes de la herramienta, agrupadas por cómo empieza cada prompt. El servidor que responde puede saber que las solicitudes con una misma clave van juntas.
proxy-keys-empty = Aún no hay claves: nada puede llegar al proxy hasta que crees una.
proxy-key-label-placeholder = ¿Qué va a usar esta clave?
proxy-key-create = Generar una clave
proxy-key-creating = Generando…
proxy-key-show-first = Copia la clave de arriba y pulsa «Listo» primero.
proxy-key-revoked = revocada
proxy-key-unused = sin usar
proxy-key-used = usada
proxy-key-revoke = Revocar
proxy-key-revoke-name = Revocar la clave llamada { $label }
proxy-key-auto-cache = Caché automática
proxy-key-auto-cache-name = Guardar en caché las solicitudes de { $label } que no indican clave de caché
proxy-key-strict-fields = Rechazar campos desconocidos
proxy-key-strict-fields-name = Rechazar las solicitudes de { $label } que envían un campo que Eidola no admite

proxy-key-minted = Cópiala ahora. Eidola solo guardó su hash y no puede volver a mostrarla.
proxy-key-copy = Copiar
proxy-key-done = Listo

proxy-failed = No se pudieron leer los ajustes del proxy.
proxy-retry = Reintentar
proxy-keys-failed = No se pudieron listar las claves de API.
proxy-backends-failed = No se pudo leer la lista de backends.
proxy-loading = Cargando…
proxy-stale = No se pudo actualizar; se muestra la última respuesta.

proxy-error-not-an-address = { $value } no es una dirección IP. El proxy escucha en una dirección, no en un nombre.
proxy-error-no-port = El proxy necesita un puerto. El puerto 0 tomaría cualquiera que estuviera libre, y esa no es una dirección que se le pueda indicar a una herramienta.
proxy-error-not-a-port = { $value } no es un puerto. Un puerto es un número entero del 1 al 65535.
proxy-error-key-needs-name = Una clave necesita un nombre, para que más adelante sepas qué herramienta la tiene.
proxy-error-cannot-listen = No se pudo escuchar en { $address }: «{ $reason }»
proxy-error-stopped-accepting = El proxy dejó de aceptar conexiones: «{ $reason }»
proxy-error-about = { $subject }: { $message }
proxy-error-dismiss-name = Descartar el mensaje sobre { $subject }
