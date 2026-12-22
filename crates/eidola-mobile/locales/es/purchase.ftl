# Purchase (Spanish). See the English source for what each message is.
purchase-title = Añadir crédito
purchase-intro = Elige un plan o haz una compra puntual de crédito. Los créditos de suscripción duran su periodo de facturación; las compras puntuales duran un año. Los créditos no usados y no caducados son reembolsables si lo solicitas.
purchase-checkout-note = La página de pago se abre en tu navegador, fuera de esta app, y el crédito llega a esta cuenta. Vuelve aquí cuando termines.
purchase-subscribed-note = Esta cuenta ya tiene una suscripción; gestiónala desde Cuenta. Aun así, aquí puedes añadir crédito puntual.
purchase-loading = Cargando planes…
purchase-failed = No se pudieron cargar los planes. { $reason }
purchase-none = Ahora mismo no hay planes disponibles.
purchase-none-topups = Ahora mismo no hay recargas puntuales disponibles.
purchase-opened = La página de pago está abierta en tu navegador. Tu saldo se volverá a consultar cuando regreses.

# The plan rows: the desktop app's plans.ftl translations.
plans-list = Planes disponibles
plans-opening-checkout = Abriendo la página de pago…
plans-free = Gratis
plans-price-cadence =
    { $count ->
        [1]
            { $interval ->
                [day] { $amount }/día
                [week] { $amount }/semana
                [month] { $amount }/mes
                [year] { $amount }/año
               *[other] { $amount }/{ $interval }
            }
       *[other]
            { $interval ->
                [day] { $amount } cada { $count } días
                [week] { $amount } cada { $count } semanas
                [month] { $amount } cada { $count } meses
                [year] { $amount } cada { $count } años
               *[other] { $amount } cada { $count } { $interval }
            }
    }
plans-credits-one-time =
    { $count ->
        [one] { $credits } crédito, caduca un año después de la compra
       *[other] { $credits } créditos, caducan un año después de la compra
    }
plans-credits-recurring =
    { $count ->
        [one] { $credits } crédito, caduca al final de cada periodo de facturación
       *[other] { $credits } créditos, caducan al final de cada periodo de facturación
    }
plans-credits-described = { $line } — { $description }

purchase-terms-required = Se rechazó la compra: esta cuenta no ha aceptado los términos vigentes. Revísalos y acéptalos, y vuelve a intentarlo.
purchase-review-terms = Revisar los términos…
