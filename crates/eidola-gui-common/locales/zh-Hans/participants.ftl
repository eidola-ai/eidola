# The shared participant field helpers (src/participants.rs), Simplified Chinese.

participants-model-label = 模型
participants-model-unset = 选择一个模型…
participants-model-list = 模型列表
participants-model-list-empty = 没有可用的模型。

participants-router-label = 路由模型
participants-router-list = 路由模型列表
# 用「无」而不是「已关闭」：不设置路由是默认选项，并非被停用的功能。
participants-router-off = 无

participants-model-updated = 模型已更新：{ $tag } 现在指向更新的权重。
participants-model-updated-local = 模型已更新：{ $tag } 与此助理上次回答时使用的文件不同。
participants-model-newer = { $tag } 已有更新的权重可用。此助理仍使用它所固定的权重。
participants-model-retiring = 这些权重将在 { $date } 之后停用。
participants-model-retiring-past = 这些权重原定于 { $date } 停用。请选择其他模型。
participants-model-retired = 这些权重已停用。请选择其他模型。
participants-model-weights = 权重 { $hash }，来自 { $source }
participants-model-verify = 自行核验这些权重：{ $url }
participants-model-pinned = { $model }，固定到 { $hash }
participants-model-switch-newer = 切换到更新的权重
participants-model-switch-newer-for = 将 { $name } 切换到更新的权重
participants-model-dismiss-update = 忽略
participants-model-dismiss-update-for = 忽略 { $name } 的模型更新
participants-model-unavailable = { $model }（上次检查时不可用）

participants-reasoning-label = 推理
participants-reasoning-default = 默认
participants-reasoning-off = 关闭
participants-reasoning-on = 开启
participants-reasoning-low = 低
participants-reasoning-medium = 中
participants-reasoning-high = 高
participants-reasoning-extra-high = 超高

participants-seed-label = 种子
participants-seed-placeholder = 随机
participants-seed-help = 设置种子后，此助理在同一模型上对同一对话会给出相同的回答，因此重新生成会重复该回答。留空则每次生成新的回答。
participants-seed-invalid = 种子是 0 到 { $max } 之间的整数。
participants-seed-shared = 此助理所在的所有空间共用它的种子：请编辑共享的参与者来更改。

participants-model-via = 经由 { $gateway }
participants-backend-local = 本地
participants-router-help = 一个小模型，用来判断一条消息值得唤起哪些参与者。不使用时，通知只按各参与者的回应设置进行。

participants-responds = 回应
participants-notify-explicit = 被问到时
participants-notify-human = 真人的消息
participants-notify-all = 所有消息

participants-name = 名称
participants-prompt = 系统提示词
participants-prompt-placeholder = 用一小段话说明这位参与者的行事方式。
participants-name-required = 请输入名称。
participants-field-refused = { $label }：{ $problem }

participants-cascade = 连续回复上限
participants-cascade-decrease = 降低连续回复上限
participants-cascade-increase = 提高连续回复上限
participants-cascade-lowest = 已是最低上限。
participants-cascade-highest = 已是最高上限。

participants-shared-tag = 共享
participants-no-model = 未设置模型

participants-cancel = 取消
participants-save = 保存
participants-remove = 移除
participants-remove-name = 移除 { $name }
participants-edit = 编辑
participants-edit-name = 编辑 { $name }
participants-dismiss = 忽略
participants-not-now = 暂不
participants-loading = 正在加载…
participants-retry = 重试
participants-refresh-failed = 无法刷新——重试
