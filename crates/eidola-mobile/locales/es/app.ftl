app-starting = Abriendo…
app-start-failed = Eidola no pudo abrir sus datos en este dispositivo.
app-start-failed-detail = { $reason }

nav-back = Atrás
nav-copy = Copiar
nav-copy-label = Copiar { $label }
app-confirm-failed = El shell que rodea esta aplicación no confirmó esta versión, así que nada de lo que hagas ahora se conservaría. { $reason }
nav-copied = Copiado
nav-labelled = { $label }: { $value }
nav-unavailable = No disponible ahora
shell-refused =
    { $kind ->
        [io] El shell no pudo leer o escribir sus archivos.
        [not-found] El shell no encontró lo que se le pidió.
        [unknown] El shell no sabe hacer esto.
       *[other] El shell rechazó la petición.
    }
shell-unreachable = El shell que rodea esta aplicación no respondió.
shell-unreadable = El shell dio una respuesta que esta aplicación no puede leer.
shell-contract = Esta aplicación necesita un shell más reciente: este usa la versión { $contract } del contrato, y la aplicación necesita la versión { $needed } o posterior.
