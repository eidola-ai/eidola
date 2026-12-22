# Ajustes ▸ Red (src/network_settings.rs) y las palabras para cómo llegan las
# peticiones a la red (src/network_copy.rs), en español.

network-title = Red
network-lead = Cómo llegan a internet las solicitudes de Eidola. La opción predeterminada se aplica al servicio de Eidola, salvo que le des un transporte propio en Backends, y a buscar y descargar actualizaciones. A un servidor que añadiste tú se llega directamente, salvo que lo configures para seguir la opción predeterminada. Los modelos en el dispositivo y sus descargas siempre se conectan directamente.

network-default = Predeterminado
network-default-name = Transporte predeterminado: { $via }
network-name = { $transport ->
    [tor] Tor
    [socks5h] Proxies SOCKS
   *[direct] Directo
}
network-route = { $route ->
    [tor] por Tor
    [socks5h] a través de tus proxies SOCKS
   *[direct] directamente
}
network-note-direct = Las solicitudes salen desde la propia dirección de este ordenador.
network-note-tor = Las solicitudes viajan por Tor, que oculta tu dirección a Eidola y a los servidores a los que llegas. Las solicitudes comparten un circuito solo cuando ya van juntas, como los turnos de una conversación. Tor oculta dónde estás, no cuándo envías solicitudes ni lo grandes que son. Si Tor no puede llevar una solicitud, falla; nunca se envía de otra manera.
network-note-socks = Las solicitudes pasan por uno de los proxies SOCKS5 de abajo, normalmente los de tu proveedor de VPN. Si un proxy no puede llevar una solicitud, falla; nunca se reintenta por otro proxy ni se envía directamente.

network-follows = Qué lo usa
network-follows-default = { $backend } sigue la opción predeterminada, así que sus solicitudes van { $how }.
network-follows-own = { $backend } tiene su propio ajuste: sus solicitudes van { $how }.
network-follows-updates = La búsqueda y la descarga de actualizaciones siguen la opción predeterminada, así que van { $how }.
network-follows-note = Dale a un backend su propio transporte en Ajustes ▸ Backends.

network-tor = Tor
network-tor-status = { $kind ->
    [off] Nada usa Tor ahora mismo.
    [not-started] Tor aún no está en ejecución. Se inicia con la primera solicitud que lo necesite.
    [starting] Tor se está iniciando ({ $progress } %).
    [ready] Tor está conectado.
    [failed] Tor no pudo iniciarse. La próxima solicitud que lo necesite lo intentará de nuevo.
    [update-required] La red Tor ya no admite esta versión de Eidola. Actualiza Eidola para usar Tor.
   *[loading] Comprobando Tor…
}
network-tor-blocked = { $reason ->
    [offline] Tor no avanza ({ $progress } %): parece que ninguna conexión a internet funciona. Sigue intentándolo.
    [filtered] Tor no avanza ({ $progress } %): parece que en esta red se bloquean las conexiones a Tor. Sigue intentándolo.
    [cant-reach] Tor no avanza ({ $progress } %): no se puede llegar a la red Tor. Sigue intentándolo.
    [clock] Tor no avanza ({ $progress } %): parece que el reloj de este ordenador está mal, y Tor lo necesita en hora. Sigue intentándolo.
    [directory] Tor no avanza ({ $progress } %): no puede obtener el directorio de la red Tor. Sigue intentándolo.
    [cache-in-use] Tor no avanza ({ $progress } %): otra copia de Eidola con este perfil está usando el directorio de Tor. Sigue intentándolo.
   *[other] Tor no avanza ({ $progress } %). Sigue intentándolo.
}
network-tor-start = Iniciar ahora
network-tor-start-name = Iniciar Tor ahora
network-tor-try-again = Reintentar
network-tor-try-again-name = Volver a intentar iniciar Tor

network-error-tor = Tor no pudo llevar esta solicitud: { $why }. No se envió, ni por Tor ni de ninguna otra manera.
network-tor-why = { $kind ->
    [update-required] la red Tor ya no admite esta versión de Eidola; actualiza Eidola para usar Tor
    [not-started] Tor no pudo iniciarse
    [starting] Tor aún se estaba iniciando ({ $progress } %); inténtalo de nuevo en un momento
    [blocked] Tor no avanza en esta red
    [timed-out] la conexión por Tor tardó demasiado
    [refused] la conexión se rechazó al final del circuito de Tor
    [host-not-found] el final del circuito de Tor no encontró el servidor
    [invalid-target] Tor no se conecta a esa dirección
    [setup] Tor no se pudo configurar en este ordenador
   *[network] la conexión por Tor falló
}
network-error-socks = El proxy SOCKS no pudo llevar esta solicitud: { $why }. No se envió, ni por otro proxy ni de ninguna otra manera.
network-socks-why = { $kind ->
    [empty] no hay proxies en el grupo; añade uno en Ajustes ▸ Red
    [unreachable] no se pudo llegar a { $proxy }; si es el de tu VPN, comprueba que la VPN está conectada
    [auth] { $proxy } rechazó el usuario y la contraseña
    [refused] { $proxy } rechazó la conexión (respuesta { $code })
    [timed-out] la conexión a través del proxy tardó demasiado
    [protocol] { $proxy } no respondió como un proxy SOCKS5
   *[invalid-target] el nombre del servidor es demasiado largo para un proxy SOCKS
}
network-error-unsupported = Esta versión de Eidola no puede enviar solicitudes { $how }.
network-error-target = { $refusal ->
    [not-https] Las solicitudes solo pueden ir { $how } a un servidor cuya dirección empiece por https://. Si no, quien las lleve podría leer tus prompts y la clave del servidor.
    [local-host] Las solicitudes no pueden ir { $how } a este servidor: está en este ordenador o en tu red local, y a eso solo se llega directamente.
   *[no-url] Las solicitudes no pueden ir { $how } a este servidor: no tiene una dirección válida.
}
network-error-setup = Tor no se pudo configurar en este ordenador: { $reason }

network-socks = Proxies SOCKS
network-socks-note = Un grupo de proxies SOCKS5, normalmente los de tu proveedor de VPN: Mullvad e IVPN tienen uno en cada uno de sus servidores, accesible solo mientras la VPN está conectada. A cada tipo de solicitud se le asigna un proxy del grupo, y las solicitudes se reparten entre sus salidas. La lista de Mullvad puede llenar el grupo por ti. IVPN no publica la lista de sus proxies, así que escribe a mano los de sus servidores (socks5.<servidor>.wg.ivpn.net:1080).
network-socks-vpn-note = Con la VPN apagada no se puede llegar a sus proxies, así que las solicitudes fallan en lugar de salir desde tu propia dirección. Eso te protege de olvidarte de conectar la VPN. No comprueba quién responde en la dirección de un proxy: algo en tu red local que se hiciera pasar por un proxy llevaría tus solicitudes y vería adónde van.
network-socks-empty = No hay proxies escritos a mano.
network-socks-empty-warning = Están elegidos los proxies SOCKS, pero el grupo está vacío: toda solicitud que los use falla hasta que añadas un proxy.
network-socks-row = { $proxy } · { $credentials ->
    [set] usuario { $username }
   *[none] sin usuario
}
network-socks-remove = Quitar
network-socks-remove-name = Quitar el proxy { $proxy }
network-socks-add-heading = Añadir un proxy
network-socks-add-address = host:puerto
network-socks-add-address-name = La dirección del proxy, como host:puerto
network-socks-add-username = Usuario (opcional)
network-socks-add-password = Contraseña (opcional)
network-socks-add = Añadir
network-socks-add-name = Añadir este proxy al grupo

network-mullvad = Lista de Mullvad
network-mullvad-use-name = Llenar el grupo con la lista de servidores de Mullvad
network-mullvad-note = Eidola descarga la lista de servidores de Mullvad directamente de Mullvad, sea cual sea la opción predeterminada, y añade el proxy de cada servidor salvo el del servidor que estás usando. Vuelve a descargarla más o menos una vez al día mientras el grupo esté en uso.
network-mullvad-count = { $count ->
    [one] 1 proxy de la lista de Mullvad.
   *[other] { $count } proxies de la lista de Mullvad.
}
network-mullvad-countries = Países
network-mullvad-countries-name = Países de los que tomar los proxies de Mullvad, como códigos de dos letras
network-mullvad-countries-placeholder = p. ej. se, nl — vacío para todos los países
network-mullvad-countries-apply = Aplicar
network-mullvad-countries-apply-name = Usar los proxies de Mullvad en estos países
network-mullvad-fetched = { $unit ->
    [never] Aún no se ha descargado.
    [now] Descargada ahora mismo.
    [minutes] { $count ->
        [one] Descargada hace un minuto.
       *[other] Descargada hace { $count } minutos.
    }
    [hours] { $count ->
        [one] Descargada hace una hora.
       *[other] Descargada hace { $count } horas.
    }
   *[days] { $count ->
        [one] Descargada hace un día.
       *[other] Descargada hace { $count } días.
    }
}
network-mullvad-refresh = Descargar de nuevo
network-mullvad-refresh-name = Descargar de nuevo la lista de servidores de Mullvad
network-mullvad-refreshing = Descargando…

network-error-not-an-address = { $value } no es la dirección de un proxy. Escríbela como host:puerto.
network-error-half-credentials = Indica usuario y contraseña, o ninguno de los dos.
network-error-credential-too-long = Un usuario o una contraseña puede tener como mucho 255 bytes.
network-error-not-a-country = { $value } no es un código de país de dos letras.

network-backend-row = Red
network-backend-follow = Usar el predeterminado ({ $via })
network-backend-follow-name = Usar el transporte predeterminado, ahora { $via }, para { $backend }
network-backend-choice-name = Llegar a { $backend } { $how }
network-backend-resolves = Las solicitudes a { $backend } van { $how }.

network-loading = Cargando…
network-failed = No se pudieron leer los ajustes de red.
network-pool-failed = No se pudo leer el grupo de proxies SOCKS.
network-follows-failed = No se pudo leer qué backends lo usan.
network-tor-failed = No se pudo leer el estado de Tor.
network-retry = Reintentar
network-stale = No se pudo actualizar; se muestra la última respuesta.

network-error-about = { $subject }: { $message }
network-error-dismiss-name = Descartar el mensaje sobre { $subject }
