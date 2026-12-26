# Tiempos relativos (src/i18n/fmt.rs), español.

formats-now = ahora mismo
formats-today = hoy
formats-yesterday = ayer
formats-tomorrow = mañana

formats-minutes-ago = hace { $count } min
formats-hours-ago = hace { $count } h
formats-days-ago = { $count ->
    [one] hace { $count } día
   *[other] hace { $count } días
}
formats-weeks-ago = { $count ->
    [one] hace { $count } semana
   *[other] hace { $count } semanas
}
formats-months-ago = { $count ->
    [one] hace { $count } mes
   *[other] hace { $count } meses
}
formats-years-ago = { $count ->
    [one] hace { $count } año
   *[other] hace { $count } años
}

formats-in-days = { $count ->
    [one] en { $count } día
   *[other] en { $count } días
}
formats-in-weeks = { $count ->
    [one] en { $count } semana
   *[other] en { $count } semanas
}
formats-in-months = { $count ->
    [one] en { $count } mes
   *[other] en { $count } meses
}
formats-in-years = { $count ->
    [one] en { $count } año
   *[other] en { $count } años
}
