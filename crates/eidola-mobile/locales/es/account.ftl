account-none = No hay ninguna cuenta en este dispositivo. Una cuenta guarda el crédito que compras; las conversaciones se pagan con créditos anónimos sacados de ella.
account-section-credentials = Credenciales
account-show-secret = Mostrar el secreto de la cuenta
account-hide-secret = Ocultar el secreto de la cuenta
account-secret-note = Guárdalos en un lugar seguro. Si se pierde el secreto, no se puede recuperar, y el crédito de la cuenta no se podrá usar.
account-balance = Disponible
account-pool =
    { $count ->
        [one] { $credits } crédito
       *[other] { $credits } créditos
    }
account-pool-expiring =
    { $count ->
        [one] { $credits } crédito, { $when }
       *[other] { $credits } créditos, { $when }
    }
account-expired = con caducidad vencida
account-expires-today = con caducidad hoy
account-expires-tomorrow = con caducidad mañana
account-expires-days =
    { $count ->
        [one] con caducidad en { $count } día
       *[other] con caducidad en { $count } días
    }
account-expires-weeks =
    { $count ->
        [one] con caducidad en { $count } semana
       *[other] con caducidad en { $count } semanas
    }
account-expires-months =
    { $count ->
        [one] con caducidad en { $count } mes
       *[other] con caducidad en { $count } meses
    }
account-expires-years =
    { $count ->
        [one] con caducidad en { $count } año
       *[other] con caducidad en { $count } años
    }
account-balance-failed = No se pudo leer el saldo. { $reason }
account-balance-stale = No se pudo volver a leer el saldo; se muestra el último. { $reason }
account-retry = Reintentar
account-add-credit = Añadir crédito
account-subscription-failed = No se pudo comprobar tu suscripción.
account-subscription-active = Tu suscripción está activa.
account-subscription-trialing = Tu suscripción está en su periodo de prueba.
account-subscription-past-due = Tu suscripción está activa, pero un pago no se completó. Actualiza tu método de pago para conservarla.
account-subscription-other = Tu suscripción está vigente, con el estado «{ $status }».
account-door-failed = No se pudo abrir. { $reason }
account-section-reset = Restablecer
account-reset-warning = Esto olvida las claves de la cuenta en este dispositivo. El saldo restante queda inaccesible; el registro local de lo gastado se queda en este dispositivo.
account-op-failed = No se pudo cambiar la cuenta. { $reason }
wallet-failed = No se pudo leer el monedero. { $reason }
account-secret-hidden = oculto
wallet-other = con el estado «{ $state }»

account-terms-upcoming = Se publicó una nueva versión de los documentos siguientes. Nada cambia en tu cuenta antes de la fecha indicada, y ya puedes revisarla y aceptarla.
