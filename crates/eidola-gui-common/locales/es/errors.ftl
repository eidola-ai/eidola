# Qué ha fallado, para cada error del núcleo (src/error_copy.rs), español.

error-with-detail = { $message } Detalles: «{ $reason }»
error-about = { $subject }: { $message }

error-not-configured = Falta algo necesario o no está configurado.
error-driven-conversation = Esta conversación gestiona sus propios turnos, así que aquí no se acepta un mensaje que además pida una respuesta.
error-wrong-post-kind = Eso no se puede hacer con este mensaje.
error-network = Falló una solicitud de red.
error-attestation = La atestación falló.
error-attestation-untrusted = La atestación falló: la medición del enclave del servidor no está en tu lista trusted_measurements. Este cliente no confía en la versión del servidor que está en ejecución.
error-attestation-certificate = La atestación falló: el certificado TLS no coincide con el enclave atestiguado.
error-no-transport = Esta versión de Eidola no tiene forma de acceder a la red.
error-server = El servidor respondió con un error (HTTP { $code }).
error-credential = Algo falló con una credencial del monedero.
error-no-account = Aún no hay ninguna cuenta: crea una para empezar una conversación.
error-insufficient-balance = No hay créditos suficientes para enviar. Añade créditos para continuar.
error-provisioning-timeout = Los créditos no estuvieron listos a tiempo, porque una solicitud o conversión anterior no ha terminado. Vuelve a intentarlo en unos minutos.
error-not-a-participant = Ese mensaje pertenece a una conversación en la que este participante no está.
error-database = La base de datos local dio un error.
error-database-in-use = Otra copia de Eidola tiene abierta la base de datos local, así que esta no puede usarla.
error-config = Hay un problema con un ajuste o un valor.
error-account-not-saved = La cuenta { $name } se creó, pero este perfil no pudo guardarla.
error-backend-held = { $backend } aún guarda una cuenta o créditos, así que no se quitó.
error-backend-restorable = Un backend quitado llamado { $backend } aún guarda una cuenta o créditos. Restáuralo, o añade este con otro nombre.
error-model-notice-stale = Ese aviso sobre el modelo ya no se aplica, así que no se cambió nada.
error-internal = Algo falló dentro de Eidola.
error-local-model = Algo falló con un modelo de este dispositivo.
error-update = Algo falló con la actualización.
error-update-check-unreachable = Falló la solicitud de la última versión.
error-update-check-silent =
    El servidor no envió nada durante { $seconds ->
        [one] 1 segundo
       *[other] { $seconds } segundos
    }.
error-update-check-status = El servidor respondió HTTP { $code }.
error-update-check-unreadable = La respuesta del servidor no se pudo leer como una versión.
error-update-check-tor-setup = No se pudo configurar Tor en este ordenador.
error-update-check-no-proxies = No hay proxies en el grupo; añade uno en Ajustes ▸ Red.
error-update-check-setup = Eidola no pudo prepararse para la comprobación.
error-tool-loop = No se pudieron completar las solicitudes de herramientas del modelo, así que no hay respuesta final.

error-request-refused = { $kind ->
    [invalid] La solicitud contiene un valor que no es válido, así que no se envió.
    [too-large] La solicitud es demasiado grande, así que no se envió.
   *[unsupported] La solicitud pide algo que no se admite, así que no se envió.
}

error-delegation = { $kind ->
    [empty-brief] Una conversación delegada necesita una descripción del trabajo.
    [unknown-parent] La conversación desde la que se delega no existe.
    [parent-archived] Esta conversación está archivada, así que no se puede delegar trabajo desde ella.
    [spawner] { $name } no es un agente compartido que participe en esta conversación, así que no puede abrir una propia.
    [too-deep] No se puede delegar a tanta profundidad: nivel { $count }, con un límite de { $limit }.
    [too-many-open] Este agente tiene demasiadas conversaciones delegadas abiertas: { $count }, con un límite de { $limit }.
    [too-many-agents] Son demasiados participantes para una sola conversación delegada: { $count }, con un límite de { $limit }.
    [no-model] { $name } no tiene un modelo propio, así que nunca respondería en una conversación delegada.
    [capability] Esta conversación no tiene { $name }, así que no puede pasarlo a una delegada.
    [not-eligible] { $name } no es un agente compartido al que se pueda invitar a otra conversación.
    [has-left] { $name } ya no participa en esta conversación, así que no se le puede invitar a una abierta desde ella.
    [anchor] El mensaje desde el que se delega no es uno de los que muestra esta conversación, así que no habría dónde informar del resultado.
    [nothing-to-report-to] En esta conversación no hay nada a lo que responder, así que nunca se podría informar del trabajo delegado.
   *[other] La conversación delegada no se abrió.
}

error-space-create = No se pudo crear el espacio. { $message }
error-space-rename = No se pudo cambiar el nombre de este espacio. { $message }
error-space-archive = No se pudo archivar este espacio. { $message }
error-space-already-archived = No se pudo archivar este espacio: ya no está en tu biblioteca.

error-space-discarded = Esta conversación estaba vacía y sin tocar, así que se descartó al cerrarse su última ventana.

error-record-no-attestation = El Registro no tiene la atestación { $hash }.
error-record-no-request = El Registro no tiene la solicitud { $name }.
