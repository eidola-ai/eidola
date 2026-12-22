# Settings ▸ Account (src/account.rs), Spanish.

account-heading = Cuenta

account-id-label = ID de la cuenta
account-secret-label = Secreto de la cuenta
account-id-copy = Copiar el ID de la cuenta
account-secret-copy = Copiar el secreto de la cuenta
account-id-copied = ID de la cuenta copiado
account-secret-copied = Secreto de la cuenta copiado
account-secret-show = Mostrar el secreto de la cuenta
account-secret-hide = Ocultar el secreto de la cuenta

account-reset = Restablecer la cuenta…
account-reset-warning = Esto olvida las claves de la cuenta en este dispositivo. El saldo restante queda inaccesible; la anotación local de lo gastado se queda en el Registro.
account-reset-confirm = Restablecer la cuenta
account-reset-keep = Conservar la cuenta

account-none = Aún no hay cuenta: un espacio nuevo ({ $chord }) te guía para crearla.
account-set-up = Configurar una cuenta…

account-balance-heading = Saldo
account-balance-amount =
    { $count ->
        [one] { $credits } crédito disponible
       *[other] { $credits } créditos disponibles
    }
account-balance-unit =
    { $count ->
        [one] crédito disponible
       *[other] créditos disponibles
    }
account-pool =
    { $source ->
        [purchase] { $count ->
            [one] compra — { $credits } crédito
           *[other] compra — { $credits } créditos
        }
        [subscription] { $count ->
            [one] suscripción — { $credits } crédito
           *[other] suscripción — { $credits } créditos
        }
       *[other] { $count ->
            [one] otro origen — { $credits } crédito
           *[other] otro origen — { $credits } créditos
        }
    }
account-pool-expiring = { $pool } · { $expiry }
account-expiry =
    { $when ->
        [today] caduca hoy
        [tomorrow] caduca mañana
        [days] { $amount ->
            [one] caduca en { $amount } día
           *[other] caduca en { $amount } días
        }
        [weeks] { $amount ->
            [one] caduca en { $amount } semana
           *[other] caduca en { $amount } semanas
        }
        [months] { $amount ->
            [one] caduca en { $amount } mes
           *[other] caduca en { $amount } meses
        }
        [years] { $amount ->
            [one] caduca en { $amount } año
           *[other] caduca en { $amount } años
        }
       *[past] ya caducó
    }
account-pool-name = Grupo de créditos { $number }
account-loading = Cargando…
account-not-loaded = Sin cargar.
account-refresh = Actualizar
account-refresh-name = Actualizar los saldos

account-subscription-heading = Suscripción
account-subscription-checking = Comprobando tu suscripción…
account-subscription-failed = No se pudo comprobar tu suscripción
account-subscription-stale = No se pudo volver a comprobar tu suscripción; se muestra la última respuesta.
account-subscription-retry = Reintentar
account-subscription-check-again = Volver a comprobar
account-subscription-status =
    { $status ->
        [active] Tu suscripción está activa.
        [trialing] Tu suscripción está en su periodo de prueba.
        [past_due] Tu suscripción está activa, pero un pago no se completó. Actualiza tu método de pago para conservarla.
       *[other] Tu suscripción está vigente, con el estado «{ $status }».
    }
account-subscription-in-force = Tu suscripción está vigente.
account-subscription-period =
    { $when ->
        [today] El periodo de facturación actual termina hoy.
        [tomorrow] El periodo de facturación actual termina mañana.
        [days] { $amount ->
            [one] El periodo de facturación actual termina en { $amount } día.
           *[other] El periodo de facturación actual termina en { $amount } días.
        }
        [weeks] { $amount ->
            [one] El periodo de facturación actual termina en { $amount } semana.
           *[other] El periodo de facturación actual termina en { $amount } semanas.
        }
        [months] { $amount ->
            [one] El periodo de facturación actual termina en { $amount } mes.
           *[other] El periodo de facturación actual termina en { $amount } meses.
        }
        [years] { $amount ->
            [one] El periodo de facturación actual termina en { $amount } año.
           *[other] El periodo de facturación actual termina en { $amount } años.
        }
       *[past] El periodo de facturación actual ha terminado.
    }
account-subscription-summary = { $standing } { $period }
account-subscription-inactive = Ahora mismo no tienes ninguna suscripción.
account-subscription-none = No tienes ninguna suscripción en esta cuenta.
account-manage = Gestionar la suscripción
account-manage-note = Abre en tu navegador el portal de facturación de nuestro procesador de pagos.
account-billing = Facturación y recibos
account-billing-note = Abre en tu navegador el portal de facturación de nuestro procesador de pagos, donde están tus métodos de pago, facturas y recibos anteriores.
account-opening = Abriendo…

account-plans-loading = Cargando planes…
account-plans-none = No se ha cargado ningún plan.
account-plans-none-topups = Ahora mismo no hay recargas puntuales disponibles.

account-terms-outstanding = Cambió el documento { -fixed-terms-of-service } o { -fixed-privacy-policy }. Los créditos que ya tienes siguen funcionando, pero no se pueden convertir ni comprar más hasta que revises y aceptes la versión vigente.
account-terms-loading = Comprobando los documentos vigentes…
account-terms-accepting = Registrando tu aceptación…
account-terms-upcoming = Se publicó una nueva versión de un documento que aceptaste. Nada cambia en tu cuenta antes de su fecha, y ya puedes revisarla y aceptarla.
account-terms-upcoming-document = { $name } (versión { $version }): aceptación obligatoria a partir del { $date }
