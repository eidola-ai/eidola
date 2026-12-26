# Settings ▸ Space Templates, Spanish.

templates-title = Plantillas de espacio
templates-lead = Las plantillas deciden quién está en un espacio nuevo. «Nuevo espacio» usa la predeterminada; el menú Espacio muestra las demás.
templates-load-failed = No se pudieron cargar tus plantillas de espacio.
templates-new = Nueva plantilla…
templates-new-name = Nueva plantilla

templates-summary = respuestas seguidas: { $limit } · { $names }
templates-summary-router = respuestas seguidas: { $limit } · enrutamiento { $router } · { $names }
templates-no-agents = sin agentes
templates-default-tag = predeterminada
templates-default-name = { $name } — la plantilla predeterminada
templates-set-default = Usar como predeterminada
templates-set-default-name = Usar { $name } como plantilla predeterminada

templates-editor-name = Editar { $name }
templates-name = Nombre de la plantilla
templates-save = Guardar plantilla
templates-cascade-help = Cuántas respuestas seguidas de agentes admite un espacio antes de hacer una pausa.
templates-router-cost = Cada mensaje de los espacios creados con esta plantilla pasa por este modelo y se factura por llamada. Los modelos locales enrutan gratis.
templates-participants = Participantes
templates-add-participant = Añadir participante…
templates-add-participant-name = Añadir participante
templates-participant-number = Participante { $number }
templates-remove-participant-number = Quitar el participante { $number }

templates-shared-name = { $name } — participante compartido
templates-shared-responds = { $policy ->
    [human] Responde a las personas
    [all] Responde a todo
   *[explicit] Responde cuando se le pregunta
}
templates-shared-model = { $policy ->
    [human] { $model } · responde a las personas
    [all] { $model } · responde a todo
   *[explicit] { $model } · responde cuando se le pregunta
}
