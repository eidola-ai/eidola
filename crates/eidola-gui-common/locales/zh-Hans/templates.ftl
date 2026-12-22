# Settings ▸ Space Templates, Simplified Chinese.

templates-title = 空间模板
templates-lead = 模板决定新空间里有谁。“新建空间”使用默认模板；其余模板列在“空间”菜单中。
templates-load-failed = 无法加载你的空间模板。
templates-new = 新建模板…
templates-new-name = 新建模板

templates-summary = 连续回复 { $limit } 条 · { $names }
templates-summary-router = 连续回复 { $limit } 条 · 路由 { $router } · { $names }
templates-no-agents = 没有助理
templates-default-tag = 默认
templates-default-name = { $name } — 默认模板
templates-set-default = 设为默认
templates-set-default-name = 将 { $name } 设为默认模板

templates-editor-name = 编辑 { $name }
templates-name = 模板名称
templates-save = 保存模板
templates-cascade-help = 助理连续回复多少条后，空间会暂停。
templates-router-cost = 由此模板创建的空间中，每条消息都会经过此模型路由，并按次计费。本地模型路由免费。
templates-participants = 参与者
templates-add-participant = 添加参与者…
templates-add-participant-name = 添加参与者
templates-participant-number = 参与者 { $number }
templates-remove-participant-number = 移除参与者 { $number }

templates-shared-name = { $name } — 共享的参与者
templates-shared-responds = { $policy ->
    [human] 回应真人的消息
    [all] 回应所有消息
   *[explicit] 被问到时回应
}
templates-shared-model = { $policy ->
    [human] { $model } · 回应真人的消息
    [all] { $model } · 回应所有消息
   *[explicit] { $model } · 被问到时回应
}
