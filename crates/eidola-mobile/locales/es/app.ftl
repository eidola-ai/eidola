app-starting = Abriendo…
app-start-failed = Eidola no pudo abrir sus datos en este dispositivo.
app-start-failed-detail = { $reason }

nav-back = Atrás
nav-copy = Copiar
nav-copy-label = Copiar { $label }
app-confirm-failed = El shell que rodea esta app no confirmó esta versión, así que nada de lo que hagas ahora se conservaría. { $reason }
nav-copied = Copiado
nav-labelled = { $label }: { $value }
shell-refused =
    { $kind ->
        [io] El shell no pudo leer o escribir sus archivos.
        [not-found] El shell no encontró lo que se le pidió.
        [unknown] El shell no sabe hacer esto.
       *[other] El shell rechazó la solicitud.
    }
shell-unreachable = El shell que rodea esta app no respondió.
shell-unreadable = El shell dio una respuesta que esta app no puede leer.
shell-contract = Esta app necesita un shell más reciente: este usa la versión { $contract } del contrato, y la app necesita la versión { $needed } o posterior.
