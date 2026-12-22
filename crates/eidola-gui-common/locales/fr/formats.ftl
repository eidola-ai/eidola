# Temps relatifs (src/i18n/fmt.rs), français.

formats-now = à l’instant
formats-today = aujourd’hui
formats-yesterday = hier
formats-tomorrow = demain

formats-minutes-ago = il y a { $count } min
formats-hours-ago = il y a { $count } h
formats-days-ago = { $count ->
    [one] il y a { $count } jour
   *[other] il y a { $count } jours
}
formats-weeks-ago = { $count ->
    [one] il y a { $count } semaine
   *[other] il y a { $count } semaines
}
formats-months-ago = il y a { $count } mois
formats-years-ago = { $count ->
    [one] il y a { $count } an
   *[other] il y a { $count } ans
}

formats-in-days = { $count ->
    [one] dans { $count } jour
   *[other] dans { $count } jours
}
formats-in-weeks = { $count ->
    [one] dans { $count } semaine
   *[other] dans { $count } semaines
}
formats-in-months = dans { $count } mois
formats-in-years = { $count ->
    [one] dans { $count } an
   *[other] dans { $count } ans
}
