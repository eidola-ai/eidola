# The conversation (src/space.rs and src/space_view/), Simplified Chinese.

# --- Who wrote a post (src/space.rs) ---

chat-author-you = 你
chat-author-system = 系统
chat-author-error = 错误
chat-author-elsewhere = 另一个空间
chat-backend-local = 本地
chat-time-now = 现在

# --- The window (src/space_view/mod.rs) ---

chat-window-untitled = 新空间
chat-page-untitled = 新对话
chat-conversation = 对话
chat-dismiss = 忽略
chat-retry = 重试
chat-retry-label = 重新请求回复
chat-copy = 复制
chat-copy-error-label = 复制错误信息
chat-error-name = 请求失败
chat-quote-elsewhere-name = 引用来自别处
chat-quote-elsewhere = 这段文字引自一个你没有参与的对话，因此无法从这里前往。
chat-paused-name = 回复已暂停
chat-paused = 回复已暂停：此对话已达到连续回复上限（{ $limit }）。请求回复即可继续。
chat-ask = 询问 { $name }
chat-ask-continue-label = 请 { $name } 继续

# --- Spoken when a reply ends (src/space_view/mod.rs). Never shown on screen ---

chat-announce-replied = { $name } 已回复。
chat-announce-cut-off = { $name } 的回复中断了。
chat-announce-no-reply = 没有写下任何回复。

# --- A post and its buttons (src/space_view/post.rs) ---

chat-post-save = 保存
chat-post-save-label = 保存编辑
chat-post-cancel = 取消
chat-post-cancel-label = 取消编辑
chat-post-edit = 编辑
chat-post-edit-label = 编辑这条消息
chat-post-regenerate = 重新生成
chat-post-regenerate-label = 重新生成这条回复
chat-draft-open = 草稿——打开以编辑
chat-loading-model = 正在加载模型…
chat-reconnecting = 连接已断开。正在重新连接…
chat-thinking = 正在推理…
chat-thinking-show = 显示推理过程
chat-thinking-hide = 隐藏推理过程

# --- The strip between a post and its replies (src/space_view/post.rs) ---

chat-branches = 分支
chat-branch = 第 { $n } 个分支，共 { $total } 个
chat-branch-replying = 第 { $n } 个分支，共 { $total } 个，正在回复
chat-branch-draft = 第 { $n } 个分支，共 { $total } 个，有草稿
chat-band-menu = 回复或询问参与者
chat-band-reply = 回复
chat-band-reply-label = 在此回复
chat-band-ask-label = 请 { $name } 在此回复
chat-band-add = 回复或询问
chat-band-add-ask = 询问

# --- Writing a post (src/space_view/composer.rs) ---

chat-composer = 消息编辑区
chat-composer-resize = 调整编辑区大小
chat-composer-post = 发布
chat-composer-post-quiet = 静默发布
chat-composer-post-quiet-label = 静默发布——不通知任何人
chat-composer-home = 在上下文中查看

# --- The menu a right-click opens (src/space_view/context_menu.rs) ---

chat-menu-edit = 编辑菜单
chat-menu-post = 消息菜单
chat-menu-cut = 剪切
chat-menu-copy = 拷贝
chat-menu-paste = 粘贴
chat-menu-select-all = 全选
chat-menu-quote = 引用
chat-menu-quote-reply = 在回复中引用
chat-menu-quote-elsewhere = 引用到别处…
chat-menu-quoted-by = 查看引用者…

# --- The map along the window’s edge (src/space_view/minimap.rs) ---

chat-map = 对话地图
chat-map-responding = { $name }，正在回复
chat-map-draft = 草稿
chat-map-post = 消息
chat-map-node = { $name }：{ $snippet }
chat-map-node-matches = { $node }。{ $matches }

# --- Quoting into another conversation (src/space_view/references.rs) ---

chat-quote-into-name = 引用到另一个对话
chat-quote-into-heading = 引用到
chat-quote-into-meaning-name = 引用到那里意味着什么
chat-quote-into-meaning = { $title } 中的所有人都能看到这段文字。引用会复制它——之后在这里的编辑不会改变那里的内容。
chat-quote-into-confirm = 引用到那里
chat-quote-into-confirm-label = 引用到 { $title }
chat-quote-into-cancel = 取消
chat-quote-into-list = 对话
chat-quote-into-failed = 无法加载你的对话。
chat-quote-into-loading = 正在加载…
chat-quote-into-empty = 还没有其他对话。
chat-quote-into-retry = 无法刷新——重试
chat-quote-into-retry-label = 重试
chat-space-untitled = 未命名的空间

# --- The quoted passages listed under a post (src/space_view/references.rs) ---

chat-reference = 引用 { $index }：{ $name }——{ $passage }
chat-reference-ended = 引用 { $index }：{ $name }——{ $ending }——{ $passage }
chat-reference-earlier = 引用了较早的版本
chat-reference-whole = 已提及
chat-reference-remove = 移除这条引用
chat-reference-keep = 保留这条引用
chat-reference-undo = 撤销
chat-reference-embed = 嵌入
chat-reference-embed-label = 将这段引用嵌入草稿
chat-reference-drop = 移除这段引用

# --- What an agent did before replying (src/space_view/traces.rs) ---

chat-trace-show = 显示这个回合做了什么
chat-trace-hide = 隐藏这个回合做了什么
chat-trace-by = { $name }——{ $summary }
chat-trace-declined = 选择不回复
chat-trace-calls = { $calls } 次工具调用
chat-trace-declined-calls = 选择不回复 · { $calls } 次工具调用
chat-trace-unanswered-calls = { $calls } 次工具调用 · 没有回复
chat-trace-unanswered = 没有回复
chat-trace-activity = 活动
chat-trace-round = 第 { $n } 轮：{ $name }——{ $detail }
chat-trace-round-bare = 第 { $n } 轮：{ $name }
chat-trace-unnamed = （未命名的工具）
chat-trace-round-declined = 选择不回复
chat-trace-no-reason = 未说明原因
chat-trace-not-run = 未执行
chat-trace-args-not-run = { $arguments }——未执行
