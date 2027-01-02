# The conversation (src/space.rs and src/space_view/), Traditional Chinese.

# --- Who wrote a post (src/space.rs) ---

chat-author-you = 你
chat-author-system = 系統
chat-author-error = 錯誤
chat-author-elsewhere = 另一個空間
chat-backend-local = 本機
chat-time-now = 現在

# --- The window (src/space_view/mod.rs) ---

chat-window-untitled = 新空間
chat-page-untitled = 新對話
chat-conversation = 對話
chat-dismiss = 忽略
chat-retry = 重試
chat-retry-label = 重新要求回覆
chat-copy = 複製
chat-copy-error-label = 複製錯誤訊息
chat-error-name = 請求失敗
chat-quote-elsewhere-name = 引用來自別處
chat-quote-elsewhere = 這段文字引自一個你沒有參與的對話，因此無法從這裡前往。
chat-paused-name = 回覆已暫停
chat-paused = 回覆已暫停：此對話已達到連續回覆上限（{ $limit }）。要求回覆即可繼續。
chat-ask = 詢問 { $name }
chat-ask-continue-label = 請 { $name } 繼續

# --- Spoken when a reply ends (src/space_view/mod.rs). Never shown on screen ---

chat-announce-replied = { $name } 已回覆。
chat-announce-cut-off = { $name } 的回覆中斷了。
chat-announce-no-reply = 沒有寫下任何回覆。

# --- A post and its buttons (src/space_view/post.rs) ---

chat-post-save = 儲存
chat-post-save-label = 儲存編輯
chat-post-cancel = 取消
chat-post-cancel-label = 取消編輯
chat-post-edit = 編輯
chat-post-edit-label = 編輯這則訊息
chat-post-regenerate = 重新產生
chat-post-regenerate-label = 重新產生這則回覆
chat-draft-open = 草稿——開啟以編輯
chat-loading-model = 正在載入模型…
chat-reconnecting = 連線已中斷。正在重新連線…
chat-thinking = 正在推理…
chat-thinking-show = 顯示推理過程
chat-thinking-hide = 隱藏推理過程

# --- The strip between a post and its replies (src/space_view/post.rs) ---

chat-branches = 分支
chat-branch = 第 { $n } 個分支，共 { $total } 個
chat-branch-replying = 第 { $n } 個分支，共 { $total } 個，正在回覆
chat-branch-draft = 第 { $n } 個分支，共 { $total } 個，有草稿
chat-band-menu = 回覆或詢問參與者
chat-band-reply = 回覆
chat-band-reply-label = 在此回覆
chat-band-ask-label = 請 { $name } 在此回覆
chat-band-add = 回覆或詢問
chat-band-add-ask = 詢問

# --- Writing a post (src/space_view/composer.rs) ---

chat-composer = 訊息編輯區
chat-composer-resize = 調整編輯區大小
chat-composer-post = 發布
chat-composer-post-quiet = 靜默發布
chat-composer-post-quiet-label = 靜默發布——不通知任何人
chat-composer-home = 在上下文中檢視

# --- The menu a right-click opens (src/space_view/context_menu.rs) ---

chat-menu-edit = 編輯選單
chat-menu-post = 訊息選單
chat-menu-cut = 剪下
chat-menu-copy = 拷貝
chat-menu-paste = 貼上
chat-menu-select-all = 全選
chat-menu-quote = 引用
chat-menu-quote-reply = 在回覆中引用
chat-menu-quote-elsewhere = 引用到別處…
chat-menu-quoted-by = 檢視引用者…

# --- The map along the window’s edge (src/space_view/minimap.rs) ---

chat-map = 對話地圖
chat-map-responding = { $name }，正在回覆
chat-map-draft = 草稿
chat-map-post = 訊息
chat-map-node = { $name }：{ $snippet }
chat-map-node-matches = { $node }。{ $matches }

# --- Quoting into another conversation (src/space_view/references.rs) ---

chat-quote-into-name = 引用到另一個對話
chat-quote-into-heading = 引用到
chat-quote-into-meaning-name = 引用到那裡代表什麼
chat-quote-into-meaning = { $title } 中的所有人都能看到這段文字。引用會複製它——之後在這裡的編輯不會改變那裡的內容。
chat-quote-into-confirm = 引用到那裡
chat-quote-into-confirm-label = 引用到 { $title }
chat-quote-into-cancel = 取消
chat-quote-into-list = 對話
chat-quote-into-failed = 無法載入你的對話。
chat-quote-into-loading = 正在載入…
chat-quote-into-empty = 還沒有其他對話。
chat-quote-into-retry = 無法重新整理——重試
chat-quote-into-retry-label = 重試
chat-space-untitled = 未命名的空間

# --- The quoted passages listed under a post (src/space_view/references.rs) ---

chat-reference = 引用 { $index }：{ $name }——{ $passage }
chat-reference-ended = 引用 { $index }：{ $name }——{ $ending }——{ $passage }
chat-reference-earlier = 引用了較早的版本
chat-reference-whole = 已提及
chat-reference-remove = 移除這則引用
chat-reference-keep = 保留這則引用
chat-reference-undo = 還原
chat-reference-embed = 嵌入
chat-reference-embed-label = 將這段引用嵌入草稿
chat-reference-drop = 移除這段引用

# --- What an agent did before replying (src/space_view/traces.rs) ---

chat-trace-show = 顯示這個回合做了什麼
chat-trace-hide = 隱藏這個回合做了什麼
chat-trace-by = { $name }——{ $summary }
chat-trace-declined = 選擇不回覆
chat-trace-calls = { $calls } 次工具呼叫
chat-trace-declined-calls = 選擇不回覆 · { $calls } 次工具呼叫
chat-trace-unanswered-calls = { $calls } 次工具呼叫 · 沒有回覆
chat-trace-unanswered = 沒有回覆
chat-trace-activity = 活動
chat-trace-round = 第 { $n } 輪：{ $name }——{ $detail }
chat-trace-round-bare = 第 { $n } 輪：{ $name }
chat-trace-unnamed = （未命名的工具）
chat-trace-round-declined = 選擇不回覆
chat-trace-no-reason = 未說明原因
chat-trace-not-run = 未執行
chat-trace-args-not-run = { $arguments }——未執行
