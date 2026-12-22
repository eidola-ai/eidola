# The shared participant field helpers (src/participants.rs), Spanish.

participants-model-label = Modelo
participants-model-unset = Elige un modelo…
participants-model-list = Modelos
participants-model-list-empty = No hay modelos disponibles.

participants-router-label = Modelo de enrutamiento
participants-router-list = Modelos de enrutamiento
# "Ninguno" rather than "Desactivado": no router is the default and an ordinary
# choice, not something switched off.
participants-router-off = Ninguno

participants-model-updated = Modelo actualizado: { $tag } ahora designa pesos más recientes.
participants-model-updated-local = Modelo actualizado: { $tag } es un archivo distinto del que usó este agente en su última respuesta.
participants-model-newer = Hay pesos más recientes disponibles como { $tag }. Este agente sigue con los que tiene fijados.
participants-model-retiring = Estos pesos se retiran después del { $date }.
participants-model-retiring-past = La retirada de estos pesos estaba prevista para el { $date }. Elige otro modelo.
participants-model-retired = Estos pesos están retirados. Elige otro modelo.
participants-model-weights = Pesos { $hash } de { $source }
participants-model-verify = Comprueba estos pesos por tu cuenta: { $url }
participants-model-pinned = { $model }, fijado a { $hash }
participants-model-switch-newer = Cambiar a los pesos más recientes
participants-model-switch-newer-for = Cambiar { $name } a los pesos más recientes
participants-model-dismiss-update = Descartar
participants-model-dismiss-update-for = Descartar la actualización del modelo de { $name }
participants-model-unavailable = { $model } (no disponible en la última comprobación)

participants-reasoning-label = Razonamiento
participants-reasoning-default = Predeterminado
participants-reasoning-off = Desactivado
participants-reasoning-on = Activado
participants-reasoning-low = Bajo
participants-reasoning-medium = Medio
participants-reasoning-high = Alto
participants-reasoning-extra-high = Muy alto

participants-seed-label = Semilla
participants-seed-placeholder = Aleatoria
participants-seed-help = Con una semilla, este agente da la misma respuesta a la misma conversación con el mismo modelo, así que regenerar la repite. Déjala vacía para obtener una respuesta nueva cada vez.
participants-seed-invalid = Una semilla es un número entero de 0 a { $max }.
participants-seed-shared = Todos los espacios en los que está este agente comparten su semilla: cámbiala editando el participante compartido.
