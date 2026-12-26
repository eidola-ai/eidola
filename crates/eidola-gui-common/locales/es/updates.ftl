
# Every verified intermediate release is listed, oldest first.
updates-skipped-versions = Versiones verificadas omitidas: { $versions }
updates-checkpoint = Instala esta versión antes de continuar con versiones más recientes.

updates-check = Comprobar ahora
updates-check-running = Comprobando…
updates-this-build = Esta versión
updates-checking = Buscando actualizaciones…
updates-checking-note = Contactando con la lista de versiones.
updates-none-yet = Aún no se ha completado ninguna comprobación de actualizaciones.
updates-up-to-date = Eidola está al día.
updates-latest-release = Última versión publicada: v{ $version }
updates-latest-none = Aún no hay ninguna versión marcada como la última.
updates-last-checked = { $unit ->
   *[now] Última comprobación: ahora mismo
    [minutes] Última comprobación: hace { $count } min
    [hours] Última comprobación: hace { $count } h
    [days] { $count ->
        [one] Última comprobación: hace { $count } día
       *[other] Última comprobación: hace { $count } días
    }
}
updates-check-failed = No se pudo comprobar si hay actualizaciones (¿sin conexión?).
updates-last-attempt = { $unit ->
   *[now] Último intento: ahora mismo
    [minutes] Último intento: hace { $count } min
    [hours] Último intento: hace { $count } h
    [days] { $count ->
        [one] Último intento: hace { $count } día
       *[other] Último intento: hace { $count } días
    }
}
updates-reported = «{ $detail }»

updates-available = Eidola v{ $version } está disponible
updates-accepted = Aceptaste los cambios de esta versión tras revisar la advertencia.
updates-install = Instalar y reiniciar
updates-downloading = Descargando…
updates-restart = Reiniciar para actualizar
updates-installing = Instalando…
updates-restarting = Reiniciando…
updates-try-again = Reintentar
updates-view-release = Ver la versión…
updates-verified = Verificada · { $summary }

updates-failed-nothing-offered = La actualización no se instaló: la última comprobación no ofrece ninguna actualización verificada. Vuelve a comprobar si hay actualizaciones.
updates-failed-offer-changed = La actualización no se instaló: la versión encontrada ahora ({ $found }) no es la que ofreció la última comprobación ({ $offered }). Vuelve a comprobar si hay actualizaciones.
updates-failed-unreachable = La actualización no se instaló: no se pudo obtener la versión.
updates-failed-rejected = La actualización no se instaló: no se pudo verificar la versión.
updates-failed-download = La actualización no se instaló: no se pudo descargar.
updates-failed-unsound = La actualización no se instaló: lo descargado no superó sus comprobaciones.
updates-failed-storage = La actualización no se instaló: no se pudo escribir en este ordenador.
updates-failed-declined = La actualización no se instaló: instalarla requiere la contraseña de un administrador, y no se dio ninguna.
updates-failed-no-authorizer = La actualización no se instaló: instalar un paquete requiere un administrador, y `pkexec` no está disponible para pedirlo.
updates-failed-command = Para instalarla tú, ejecuta: { $command }
updates-failed-not-writable = La actualización no se instaló: este usuario no puede escribir en { $directory }. Descarga { $url } y sustituye el archivo a mano.
updates-failed-not-replaced = La actualización no se instaló: no se pudo poner en el lugar de esta versión.
updates-failed-tor-setup = La actualización no se instaló: no se pudo configurar Tor en este ordenador.
updates-failed-no-proxies = La actualización no se instaló: no hay proxies en el grupo; añade uno en Ajustes ▸ Red.
updates-failed-setup = La actualización no se instaló: Eidola no pudo prepararse para obtenerla.
updates-failed-missing = La actualización no se instaló: Eidola ya no está en { $path }.
updates-failed-wrong-platform = La actualización no se instaló: es solo para macOS.
updates-failed-interrupted = La actualización se interrumpió antes de dar un resultado. Vuelve a comprobar si hay actualizaciones.
updates-failed-restart = La actualización está instalada, pero Eidola no se pudo reiniciar para usarla.
updates-failed-other = La actualización no se instaló.

updates-refused-translocated = macOS está ejecutando Eidola desde una ubicación temporal porque se abrió donde se descargó. Muévela a Aplicaciones y ábrela de nuevo para actualizarla.
updates-refused-nix = Esta copia de Eidola se instaló con Nix. Actualízala desde el perfil de Nix que la instaló.
updates-refused-mobile = La app móvil se actualiza mediante su propio shell, no con este instalador.
updates-refused-unmanaged = Esta copia de Eidola es una compilación de desarrollo o un archivo descomprimido, que el actualizador no sustituye. Descarga la versión e instálala.
updates-refused-architecture = No se publica ninguna versión para esta arquitectura ({ $arch }).
updates-refused-unpublished = La versión { $version } no publica nada para este tipo de instalación. Instálala a mano desde la página de la versión.
updates-refused-other = Esta instalación no puede actualizarse sola.

updates-warning = Advertencia de seguridad
updates-unverifiable = No se pudo verificar la versión marcada como la última (v{ $version }).
updates-unverifiable-consequence = Eidola ha bloqueado esta actualización. La versión podría no ser segura. Revisa los detalles de la verificación antes de hacer nada más.
updates-insufficient = Autoactualización bloqueada para Eidola v{ $version }. { $summary }
updates-insufficient-consequence = Las firmas se verificaron. No hay suficientes personas que hayan suscrito todas las afirmaciones exigidas. Eidola no puede instalar esta versión.
updates-diagnostic = Fallo de verificación
updates-review-version = Revisión necesaria para Eidola v{ $version }
updates-review-note = Las firmas se verificaron. Revisa las diferencias antes de permitir esta actualización. Instalarla requiere una acción aparte.
updates-difference-expected = Esperado       { $value }
updates-difference-attested = Atestiguado    { $value }
updates-difference-absent = ausente
updates-treat-as-update = Tratar como actualización

updates-summary = { $count ->
    [one] { $count } atestación completa · se exigen { $required }
   *[other] { $count } atestaciones completas · se exigen { $required }
}
updates-omissions = Un firmante no suscribió una afirmación
updates-omission = { $name } no suscribió { $claim }
updates-signed-note = Nota firmada
updates-no-note = No se incluyó ninguna nota.
updates-attestations = Detalles de las atestaciones
updates-signing-key = SHA-256 de la clave de firma
updates-claim-affirmed = ✓ { $name } · Atestiguada
updates-claim-unaffirmed = ✕ { $name } · No suscrita
updates-no-attestation = Esta versión no tiene ninguna atestación de { $name }
updates-no-attestation-key = Esta versión no tiene ninguna atestación de la clave
updates-notes = Notas de la versión
updates-authorization = Autorización de la versión
updates-statement-sha256 = SHA-256 de la declaración firmada de la versión
updates-authorizing-key = SHA-256 de la clave que autoriza
updates-ci = Firma de GitHub Actions
updates-manifest-signer = Manifiesto firmado por
updates-issuer = Emisor
updates-source-commit = Commit certificado del código fuente
updates-runner = Máquina que firmó
updates-manifest-sha256 = SHA-256 del manifiesto de artefactos
updates-run = Ejecución de la firma
updates-code = Cambios en el código
updates-installed-commit = Commit instalado
updates-offered-commit = Commit ofrecido
updates-compare = Comparar los commits
updates-source = Ver el código fuente
updates-installed-guarantees = Garantías instaladas
updates-offered-guarantees = Garantías ofrecidas
updates-privacy = Garantías de privacidad
updates-privacy-changed = Garantías de privacidad · Texto modificado
updates-privacy-unchanged = Garantías de privacidad · Sin cambios
updates-installed-document = SHA-256 del documento instalado
updates-offered-document = SHA-256 del documento ofrecido
updates-detail = Detalles

updates-progress-downloading = Eidola v{ $version } se está descargando.
updates-progress-ready = Eidola v{ $version } está descargada. Reinicia para instalarla.
updates-progress-installing = Eidola v{ $version } se está instalando.
updates-progress-installed = Eidola v{ $version } está instalada. Eidola se está reiniciando.
