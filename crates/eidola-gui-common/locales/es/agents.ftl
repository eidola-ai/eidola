# Settings ▸ Agents, Spanish.

agents-title = Agentes
agents-lead = Los agentes que has compartido son un mismo colega en todos los espacios a los que se unen. Lo que ajustes aquí lo llevan a todas partes; cada espacio puede cambiarlo solo para sí.
agents-load-failed = No se pudieron cargar tus agentes compartidos.
agents-list = Agentes compartidos
agents-empty = Aún no hay agentes compartidos. Abre el inspector de un espacio y elige «Compartir este agente…» para darle vida más allá de esa conversación.

agents-summary = { $policy ->
    [human] { $model } · responde a las personas
    [all] { $model } · responde a todo
   *[explicit] { $model } · responde cuando se le pregunta
}
agents-summary-no-model = { $policy ->
    [human] sin modelo · responde a las personas
    [all] sin modelo · responde a todo
   *[explicit] sin modelo · responde cuando se le pregunta
}

agents-notebook = Cuaderno
agents-notebook-name = Abrir el cuaderno de { $name }
agents-close = Cerrar
agents-close-name = Cerrar { $name }
agents-save-name = Guardar { $name }

agents-editor-name = Ajustes de { $name }
agents-editor-lead = Estos son los ajustes propios del agente — los siguen todos los espacios en los que está, salvo donde un espacio haya definido los suyos.
agents-charter = Instrucciones

agents-retire = Retirar
agents-retire-name = Retirar { $name }
agents-retire-note = Al retirarlo, este agente sale de la biblioteca y su cuaderno se archiva. Lo que ha escrito se queda donde está, y esto no se puede deshacer.
agents-retire-cancel = Mantener
agents-retire-cancel-name = Mantener { $name }

agents-dismiss-name = Descartar el mensaje sobre { $name }
