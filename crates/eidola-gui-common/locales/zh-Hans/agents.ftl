# Settings ▸ Agents, Simplified Chinese.

agents-title = 助理
agents-lead = 你共享的助理在它加入的每个空间里都是同一位同事。你在这里的设置会随它到处生效；各空间仍可为自己单独覆盖。
agents-load-failed = 无法加载你共享的助理。
agents-list = 共享的助理
agents-empty = 还没有共享的助理。打开某个空间的检查器，选择“共享此助理…”，让它走出那个对话。

agents-summary = { $policy ->
    [human] { $model } · 回应真人的消息
    [all] { $model } · 回应所有消息
   *[explicit] { $model } · 被问到时回应
}
agents-summary-no-model = { $policy ->
    [human] 未设置模型 · 回应真人的消息
    [all] 未设置模型 · 回应所有消息
   *[explicit] 未设置模型 · 被问到时回应
}

agents-notebook = 笔记本
agents-notebook-name = 打开 { $name } 的笔记本
agents-close = 关闭
agents-close-name = 关闭 { $name }
agents-save-name = 保存 { $name }

agents-editor-name = { $name } 的设置
agents-editor-lead = 这些是助理自身的设置 — 它所在的每个空间都会遵循，除非该空间另有设置。
agents-charter = 职责说明

agents-retire = 退役
agents-retire-name = 让 { $name } 退役
agents-retire-note = 退役会将此助理移出助理库，并归档它的笔记本。它写下的内容会留在原处，此操作无法撤销。
agents-retire-cancel = 保留
agents-retire-cancel-name = 保留 { $name }

agents-dismiss-name = 关闭关于“{ $name }”的消息
