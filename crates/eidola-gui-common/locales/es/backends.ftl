# Ajustes ▸ Backends — la lista de backends y el detalle de cada uno
# (src/backends_settings/), en español.

## La lista

backends-title = Backends
backends-lead = Adónde pueden ir las solicitudes de tus agentes. Abre un backend para verlo y cambiarlo.
backends-loading = Cargando los backends…
backends-load-failed = No se pudieron leer tus backends.
backends-retry = Reintentar
backends-stale = No se pudo actualizar: reintentar
backends-row-name = { $name }
backends-kind-eidola = Servicio de Eidola
backends-kind-local = En este ordenador
backends-kind-openai = Servidor compatible con OpenAI
backends-state-on = Activado
backends-state-off = Desactivado
backends-state-local = { $count ->
        [0] Ningún modelo añadido
        [one] 1 modelo
       *[other] { $count } modelos
    }{ $loaded ->
        [0] {""}
        [one] , { $loaded } cargado
       *[other] , { $loaded } cargados
    }
backends-attention-overrides = Valores de confianza sustituidos
backends-attention-local = { $count ->
        [one] 1 requiere atención
       *[other] { $count } requieren atención
    }
backends-add = Añadir backend…
backends-add-name = Añadir un backend

## El marco de un detalle

backends-back = ‹ Todos los backends
backends-back-name = Volver a la lista de backends
backends-enable = Activar
backends-disable = Desactivar
backends-enable-name = Activar { $name }
backends-disable-name = Desactivar { $name }
backends-remove = Quitar
backends-remove-name = Quitar { $name }
backends-disabled-marker = desactivado
backends-save = Guardar
backends-cancel = Cancelar
backends-copy = Copiar
backends-error-about = { $subject }: { $message }
backends-error-dismiss-name = Descartar el mensaje sobre { $subject }

## Añadir

backends-add-heading = Añadir un backend
backends-add-kind = Tipo
backends-add-kind-name = Añadir un backend: { $kind }
backends-add-id = Nombre
backends-add-id-hint = Minúsculas, dígitos y guiones. Los modelos se nombran como <model>@<name>.
backends-add-url = URL base
backends-add-key = Clave de API
backends-add-key-hint = Opcional; se envía como token de portador.
backends-add-submit = Añadir
backends-add-submit-name = Añadir este backend
backends-add-cancel-name = Cancelar la adición de un backend
backends-adding = Añadiendo…

## El servicio Eidola

backends-eidola-subtitle = Inferencia confidencial a través del servicio de Eidola: hardware atestiguado, créditos anónimos. Desactívalo para usar la app sin cuenta, solo en este ordenador.
backends-eidola-disabled = Sin cuenta, solo en este ordenador. Activa Eidola para crear o vincular una cuenta y comprar créditos de inferencia confidencial.
backends-eidola-loading = Cargando los ajustes de conexión…
backends-eidola-warning-title = Valores de confianza sustituidos
backends-eidola-overridden = Sustituidos: { $list }.
backends-eidola-overridden-url = URL base
backends-eidola-overridden-measurements = mediciones de confianza
backends-eidola-overridden-root-ca = CA raíz de hardware
backends-eidola-overridden-intermediate-ca = CA intermedia de hardware
backends-eidola-warning-body = Este cliente ya no verifica con la raíz de confianza integrada en este binario. Vuelve al valor fijado salvo que sepas exactamente por qué se sustituyeron.
backends-eidola-warning-name = { $summary } Este cliente ya no verifica con la raíz de confianza integrada en este binario.
backends-eidola-url = URL base
backends-eidola-url-override = Valor sustituido: el valor fijado integrado es { $pin }.
backends-eidola-url-pin = Valor fijado integrado: verificado con la raíz de confianza de esta versión.
backends-eidola-row-status = { $row }: { $status }
backends-eidola-revert = Volver al valor fijado
backends-eidola-url-revert-name = Devolver la URL base al valor fijado
backends-eidola-change = Cambiar…
backends-eidola-url-change-name = Cambiar la URL base
backends-eidola-measurements = Mediciones de confianza
backends-eidola-measurements-override = { $count ->
        [one] 1 medición de confianza del usuario, en lugar del valor fijado.
       *[other] { $count } mediciones de confianza del usuario, en lugar del valor fijado.
    }
backends-eidola-measurements-pin = 1 medición, fijada en la compilación.
backends-eidola-measurements-revert-name = Devolver las mediciones de confianza al valor fijado
backends-eidola-trust-new = Confiar en una medición…
backends-eidola-trust-new-name = Confiar en una medición nueva
backends-eidola-add-measurement-name = Añadir una medición de confianza
backends-eidola-add-measurement-submit-name = Añadir la medición de confianza
backends-eidola-add-measurement-cancel-name = Cancelar la adición de una medición
backends-eidola-open-record = Examinar la evidencia de atestación en el Registro ({ $chord })
backends-eidola-open-record-name = Examinar la evidencia de atestación en el Registro
backends-eidola-pin-not-trusted = fijada — sin confianza
backends-eidola-measurement-copy-name = Copiar la medición { $summary }
backends-eidola-untrust = Retirar confianza
backends-eidola-untrust-name = Retirar la confianza en la medición { $summary }
backends-eidola-trust = Confiar
backends-eidola-trust-pin-name = Confiar en la medición fijada de esta versión
backends-eidola-root-ca = CA raíz de hardware
backends-eidola-intermediate-ca = CA intermedia
backends-eidola-ca-override = Certificado personalizado, en lugar de la cadena del fabricante AMD/Intel.
backends-eidola-ca-pin = Cadena integrada del fabricante AMD/Intel.
backends-eidola-ca-paste-name = Pegar el PEM de la { $subject }
backends-eidola-ca-set = Establecer
backends-eidola-ca-set-name = Establecer la { $subject }
backends-eidola-ca-cancel-name = Cancelar la edición de la { $subject }
backends-eidola-ca-copy-name = Copiar la { $subject }
backends-eidola-ca-replace = Sustituir…
backends-eidola-ca-replace-name = Sustituir la { $subject }
backends-eidola-ca-clear = Borrar
backends-eidola-ca-clear-name = Borrar la { $subject }
backends-eidola-ca-set-custom = Establecer un certificado personalizado…
backends-eidola-ca-set-custom-name = Establecer una { $subject } personalizada
backends-eidola-domain-separator = Separador de dominio

## Un servidor compatible con OpenAI

backends-openai-subtitle = Servidor compatible con OpenAI. Sus modelos se nombran como <model>@{ $backend }.
backends-openai-no-url = sin URL
backends-openai-key-set = Hay una clave de API establecida. Se envía como token de portador.
backends-openai-key-unset = No hay ninguna clave de API establecida.
backends-openai-change-name = Cambiar la URL base o la clave de API
backends-openai-key-clear = Borrar clave
backends-openai-key-clear-name = Olvidar la clave de API de este servidor
backends-openai-key-keep-hint = Déjalo vacío para conservar la clave ya establecida, que se enviará a esta URL base.
backends-openai-save-name = Guardar la URL base y la clave de API
backends-openai-cancel-name = Cancelar el cambio de la URL base y la clave de API
backends-openai-pinned = Modelos fijados: { $models }

## El backend local

backends-local-subtitle = Modelos en este ordenador, ejecutados por un motor llama.cpp gestionado. Sin coste y sin cuenta.
backends-local-engine = Motor: llama-server en { $path }
backends-local-no-engine = Esta versión no incluye un motor, así que no se pueden cargar modelos en este ordenador. (Compilaciones de desarrollo: ejecuta `just engine` o apunta el ajuste `llama_server_path` a un llama-server.) Añadir y descargar modelos sigue funcionando.
backends-local-added = Modelos añadidos
backends-local-loading = Cargando los modelos…
backends-local-load-failed = No se pudieron leer los modelos de este ordenador.
backends-local-none = Aún no hay modelos añadidos. Añade uno encontrado en este ordenador o descarga uno desde una URL.
backends-local-origin = { $source } · { $place }
backends-local-state-available = Disponible
backends-local-state-unverified = Disponible — el archivo pudo cambiar después de calcular su hash; al cargarlo se vuelve a comprobar.
backends-local-state-changed = Ha cambiado desde que se añadió — nada lo carga hasta que aceptes el archivo nuevo.
backends-local-state-missing = Falta — no hay nada en { $path }
backends-local-state-downloading = Descargando — { $received }
backends-local-state-downloading-of = Descargando — { $received } de { $total }
backends-local-state-hashing = Leyendo el archivo para registrar su hash — { $hashed } de { $total }
backends-local-state-loading = Iniciando el motor…
backends-local-state-loaded = Cargado — sirviendo en 127.0.0.1:{ $port }
backends-local-state-loaded-pinned = Cargado — sirviendo en 127.0.0.1:{ $port } · fijado
backends-local-accepted-hash = Aceptado: { $hash }
backends-local-found-hash = Encontrado ahora: { $hash }
backends-local-load = Cargar
backends-local-load-name = Cargar { $name }
backends-local-unload = Descargar de memoria
backends-local-unload-name = Descargar { $name } de memoria
backends-local-pin = Fijar
backends-local-pin-name = Fijar { $name }
backends-local-unpin = Dejar de fijar
backends-local-unpin-name = Dejar de fijar { $name }
backends-local-verify = Verificar
backends-local-verify-name = Verificar el archivo de { $name }
backends-local-forget = Olvidar
backends-local-forget-name = Olvidar { $name }
backends-local-delete = Eliminar
backends-local-delete-name = Eliminar { $name } y su archivo
backends-local-accept = Aceptar el archivo nuevo
backends-local-accept-name = Aceptar el archivo nuevo de { $name }
backends-local-cancel-name = Cancelar la descarga de { $name }
backends-local-refused-changed = El archivo contiene ahora { $found }, no el aceptado { $accepted }. Acepta el archivo nuevo para usarlo.
backends-local-refused-missing = Ya no hay nada en { $path }.
backends-local-refused-not-added = { $model } no es uno de los modelos añadidos aquí.

backends-local-failure-download = No se pudo descargar el modelo.
backends-local-failure-status = No se pudo descargar el modelo: el servidor respondió HTTP { $code }.
backends-local-failure-interrupted = La descarga se cortó a medias.
backends-local-failure-stalled =
    La descarga se detuvo: no llegó nada durante { $seconds ->
        [one] 1 segundo
       *[other] { $seconds } segundos
    }.
backends-local-failure-part-refused = No se pudo descargar el modelo: el servidor respondió HTTP { $code } para { $file }, que es una de las partes del modelo.
backends-local-failure-part-wrong = No se pudo descargar el modelo: lo que envió el servidor para { $file } no es esa parte del modelo.
backends-local-failure-disk-space = No hay suficiente espacio en el disco: este modelo necesita { $needed } y hay { $available } libres.
backends-local-failure-save = No se pudo guardar la descarga.
backends-local-failure-name-taken = Durante la descarga apareció otro archivo llamado { $file } en la carpeta de modelos. Se dejó como está y la descarga se descartó.
backends-local-failure-not-added = El modelo se descargó, pero no se pudo añadir.
backends-local-failure-start = No se pudo iniciar el motor.
backends-local-failure-exited-loading = El motor se detuvo mientras cargaba el modelo.
backends-local-failure-timeout =
    El motor seguía sin estar listo después de { $seconds ->
        [one] 1 segundo
       *[other] { $seconds } segundos
    }, así que se detuvo.
backends-local-failure-exited = El motor se detuvo inesperadamente.
backends-local-failure-unguarded = El motor respondió sin pedir su clave, así que otras cuentas de este ordenador podrían haberlo usado. Se detuvo.
backends-local-failure-key = El motor rechazó la clave con la que se inició, así que se detuvo.
backends-local-failure-stopped = El motor se detuvo antes de que el modelo terminara de cargarse.

backends-load-refused-unsupported = Esta versión de Eidola no puede ejecutar modelos en este dispositivo.
backends-load-refused-no-engine = Esta versión de Eidola no incluye un motor, así que no puede ejecutar modelos en este ordenador.
backends-load-refused-wrong-backend = { $backend } no ejecuta modelos en este ordenador.
backends-load-refused-backend-changed = { $backend } cambió mientras se cargaba el modelo. Inténtalo de nuevo.
backends-load-refused-model-changed = { $model } cambió mientras se comprobaba su archivo. Inténtalo de nuevo.
backends-load-refused-unreadable = No se pudo leer el archivo del modelo, { $file }.
backends-load-refused-too-large = Este modelo necesita unos { $needed } de memoria, más de los { $budget } que los modelos pueden usar en este ordenador.
backends-load-refused-no-room = Este modelo necesita unos { $needed } de memoria, pero los modelos fijados o en uso ocupan unos { $held }. Deja de fijar o descarga de memoria alguno en Ajustes ▸ Backends.
backends-load-refused-no-port = No se pudo asignar al motor un puerto en este ordenador.
backends-load-refused-key-file = No se pudo guardar la clave del motor, así que el motor no se inició.
backends-load-refused-quitting = Eidola se está cerrando, así que el modelo no se cargó.

## Detección

backends-local-detected = En este ordenador
backends-local-detected-lead = Modelos GGUF que Ollama, LM Studio, la caché de Hugging Face, llama.cpp o tus carpetas guardan aquí. Un modelo se ofrece cuando está añadido; añadirlo lee el archivo entero para registrar su hash.
backends-local-find = Buscar modelos
backends-local-find-again = Volver a buscar
backends-local-find-name = Buscar modelos en este ordenador
backends-local-looking = Buscando…
backends-local-detected-none = No se encontraron modelos GGUF.
backends-local-detect-failed = No se pudieron buscar modelos: { $error }
backends-local-add = Añadir
backends-local-add-name = Añadir { $name }
backends-local-adding = Añadiendo…
backends-local-added-as = Añadido como { $model }
backends-local-source-download = Descargado
backends-local-source-store = Carpeta de modelos de Eidola
backends-local-source-ollama = Ollama
backends-local-source-lmstudio = LM Studio
backends-local-source-huggingface = Caché de Hugging Face
backends-local-source-llamacpp = Caché de llama.cpp
backends-local-source-folder = Tus carpetas
backends-local-source-file = Archivos sueltos

## Carpetas

backends-local-folders = Carpetas
backends-local-folders-lead = La detección también busca en las carpetas que añadas aquí.
backends-local-folder-path = Ruta de la carpeta
backends-local-folder-add = Añadir carpeta
backends-local-folder-add-name = Añadir esta carpeta
backends-local-folder-saving = Guardando…
backends-local-folder-remove-name = Dejar de buscar en { $path }

## Desde una URL

backends-local-url-heading = Desde una URL
backends-local-url-lead = Pega un enlace directo a un .gguf o la página de un archivo de Hugging Face.
backends-local-url-name = URL del modelo
backends-local-download = Descargar
backends-local-download-name = Descargar desde la URL

## Pasarelas de Eidola añadidas

backends-kind-gateway = Pasarela de Eidola
backends-add-gateway-url-hint = Opcional. Déjalo vacío para usar la dirección propia de Eidola.
backends-add-gateway-note = Todo lo demás (las mediciones con las que se comprueba, los certificados de hardware) sigue a esta versión de la app hasta que lo cambies en los ajustes de la propia pasarela.
backends-add-restore = Restaurar { $backend }
backends-gateway-subtitle = Una pasarela de Eidola, comprobada con las mediciones de esta versión salvo que se indique otra cosa abajo. Sus modelos se nombran como <model>@{ $backend }.
backends-gateway-disabled = Esta pasarela está desactivada: no se le envía nada, ni siquiera una recuperación, y su cuenta y su monedero quedan como están. Las credenciales que quedaron en curso vuelven en cuanto se activa de nuevo.
backends-eidola-url-gateway = La dirección de esta pasarela. La propia de Eidola es { $pin }.
backends-holding-account = Una cuenta
backends-holding-credits = { $count ->
        [one] { $credits } crédito
       *[other] { $credits } créditos
    }
backends-holding-spending = { $count ->
        [one] 1 solicitud en curso o reembolso pendiente
       *[other] { $count } solicitudes en curso o reembolsos pendientes
    }
backends-holding-issuances = { $count ->
        [one] 1 compra de créditos aún sin respuesta
       *[other] { $count } compras de créditos aún sin respuesta
    }
backends-holding-history = { $count ->
        [one] El historial de 1 credencial
       *[other] El historial de { $count } credenciales
    }
backends-removal-checking = Comprobando qué guarda esta pasarela…
backends-removal-name = Quitar { $name }
backends-removal-title = { $name } guarda datos que se conservarán al quitarla
backends-removal-body = Al quitarla, todo esto se conserva en este ordenador. Vuelve, tal como estaba, si añades de nuevo un backend llamado { $backend }.
backends-removal-export = Guardar el archivo de recuperación de la cuenta
backends-removal-export-name = Guardar la cuenta de esta pasarela en un archivo de recuperación
backends-removal-saving = Guardando…
backends-removal-saved = Guardado en { $path }. Guárdalo en un lugar seguro: contiene el secreto de la cuenta.
backends-removal-confirm = Quitar y conservarlos
backends-removal-confirm-name = Quitar { $name }, conservando su cuenta y su monedero
backends-removal-keep = Conservar la pasarela
backends-removal-cancel-name = Conservar { $name }
backends-refused-held = { $backend } guarda ahora { $holdings }. Ábrela y elige Quitar de nuevo para ver qué se conservaría.
backends-refused-restorable = Un backend quitado llamado { $backend } aún guarda { $holdings }. Restáuralo para recuperarlos, o añade este con otro nombre.
backends-refused-disabled = { $backend } está desactivada, así que no se le envió nada. Actívala en Ajustes ▸ Backends para usarla; su cuenta y su monedero se conservan, y las credenciales que quedaron en curso vuelven en cuanto se activa.
backends-models-failed = No se pudieron listar los modelos de { $backend }: { $reason }
backends-models-retry-name = Reintentar listar los modelos de { $backend }
