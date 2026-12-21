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
participants-model-updated-local = 模型已更新：{ $tag } 与此代理上次回答时使用的文件不同。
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
participants-seed-help = 设置种子后，此智能体在同一模型上对同一对话会给出相同的回答，因此重新生成会重复该回答。留空则每次生成新的回答。
participants-seed-invalid = 种子是 0 到 { $max } 之间的整数。
participants-seed-shared = 此智能体所在的所有空间共用它的种子：请编辑共享的参与者来更改。
