# Settings ▸ Wallet: expiry of the wallet's value, Spanish.

wallet-expiry-heading = Caducidad
wallet-expiry-explainer = Cada credencial puede gastarse hasta una fecha límite fijada por la clave con la que se emitió, y el cambio de un gasto conserva esa fecha. El crédito que siga sin gastar en su fecha límite se pierde.
wallet-expiry-notice =
    { $count ->
        [one] { $credits } crédito caduca en los próximos { $days } días, el primero el { $when }. El crédito sin gastar en su fecha límite se pierde.
       *[other] { $credits } créditos caducan en los próximos { $days } días, el primero el { $when }. El crédito sin gastar en su fecha límite se pierde.
    }
wallet-expiry-row =
    { $count ->
        [one] { $credits } crédito · gastar antes del { $when } ({ $left })
       *[other] { $credits } créditos · gastar antes del { $when } ({ $left })
    }
wallet-expiry-in-days =
    { $count ->
        [one] en { $count } día
       *[other] en { $count } días
    }
wallet-expiry-in-hours =
    { $count ->
        [one] en { $count } hora
       *[other] en { $count } horas
    }
wallet-expiry-in-minutes =
    { $count ->
        [one] en { $count } minuto
       *[other] en { $count } minutos
    }
wallet-expiry-settling =
    { $count ->
        [one] incluido al menos { $credits } crédito aún por liquidar
       *[other] incluidos al menos { $credits } créditos aún por liquidar
    }
wallet-expiry-converting =
    { $count ->
        [one] más { $credits } crédito si se completó una conversión que espera respuesta
       *[other] más { $credits } créditos si se completó una conversión que espera respuesta
    }
wallet-expiry-nothing-held = No hay crédito pendiente de gastar.
wallet-expired-total =
    { $count ->
        [one] { $credits } crédito caducó sin gastarse; el más reciente, el { $when }.
       *[other] { $credits } créditos caducaron sin gastarse; el más reciente, el { $when }.
    }
wallet-expired-converting =
    { $count ->
        [one] Hasta { $credits } crédito más estaba en una conversión aún sin respuesta en su fecha límite.
       *[other] Hasta { $credits } créditos más estaban en conversiones aún sin respuesta en su fecha límite.
    }
wallet-expired-none = Nada ha caducado sin gastarse.
