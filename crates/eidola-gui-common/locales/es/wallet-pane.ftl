# Settings ▸ Wallet (src/wallet.rs), Spanish.

wallet-pane-name = Monedero
wallet-pane-heading = Credenciales
wallet-pane-note = Las credenciales de gasto anónimas se generan solas a partir de tu saldo; el servidor no puede vincularlas con tu cuenta.

wallet-pane-recover = Recuperar las que están en curso
wallet-pane-refresh = Actualizar
wallet-pane-refresh-name = Actualizar las credenciales
wallet-pane-recovered =
    { $count ->
        [0] No se pudo recuperar ninguna credencial.
        [one] Se recuperó { $count } credencial.
       *[other] Se recuperaron { $count } credenciales.
    }
wallet-pane-recover-failed = No se pudieron recuperar las credenciales en curso. { $reason }

wallet-pane-loading = Cargando…
wallet-pane-empty = Aún no hay credenciales; aparecen cuando empiezas a conversar.

wallet-pane-credential = Credencial { $nonce }
wallet-pane-credits =
    { $count ->
        [one] { $credits } crédito
       *[other] { $credits } créditos
    }
wallet-pane-active = activa · generación { $generation }
wallet-pane-spending =
    { $count ->
        [one] en curso: { $credits } crédito retenido
       *[other] en curso: { $credits } créditos retenidos
    }
wallet-pane-spent =
    { $count ->
        [one] gastada: { $credits } crédito cobrado
       *[other] gastada: { $credits } créditos cobrados
    }
wallet-pane-expired = caducada
wallet-pane-row-value = { $credits } · { $state }
