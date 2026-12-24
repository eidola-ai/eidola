# The shared participant field helpers (src/participants.rs), Traditional Chinese.

participants-model-label = 模型
participants-model-unset = 選擇一個模型…
participants-model-list = 模型清單
participants-model-list-empty = 沒有可用的模型。

participants-router-label = 路由模型
participants-router-list = 路由模型清單
# 用「無」而不是「已關閉」：不設定路由是預設選項，並非被停用的功能。
participants-router-off = 無

participants-model-updated = 模型已更新：{ $tag } 現在指向更新的權重。
participants-model-updated-local = 模型已更新：{ $tag } 與此助理上次回答時使用的檔案不同。
participants-model-newer = { $tag } 已有更新的權重可用。此助理仍使用它所固定的權重。
participants-model-retiring = 這些權重將在 { $date } 之後停用。
participants-model-retiring-past = 這些權重原定於 { $date } 停用。請選擇其他模型。
participants-model-retired = 這些權重已停用。請選擇其他模型。
participants-model-weights = 權重 { $hash }，來自 { $source }
participants-model-verify = 自行查驗這些權重：{ $url }
participants-model-pinned = { $model }，固定到 { $hash }
participants-model-switch-newer = 切換到更新的權重
participants-model-switch-newer-for = 將 { $name } 切換到更新的權重
participants-model-dismiss-update = 忽略
participants-model-dismiss-update-for = 忽略 { $name } 的模型更新
participants-model-unavailable = { $model }（上次檢查時無法使用）

participants-reasoning-label = 推理
participants-reasoning-default = 預設
participants-reasoning-off = 關閉
participants-reasoning-on = 開啟
participants-reasoning-low = 低
participants-reasoning-medium = 中
participants-reasoning-high = 高
participants-reasoning-extra-high = 超高

participants-seed-label = 種子
participants-seed-placeholder = 隨機
participants-seed-help = 設定種子後，此助理在同一模型上對同一對話會給出相同的回答，因此重新產生會重複該回答。留空則每次產生新的回答。
participants-seed-invalid = 種子是 0 到 { $max } 之間的整數。
participants-seed-shared = 此助理所在的所有空間共用它的種子：請編輯共享的參與者來變更。

participants-model-via = 經由 { $gateway }
participants-backend-local = 本機
participants-router-help = 一個小模型，用來判斷一則訊息值得喚起哪些參與者。不使用時，通知只依各參與者的回應設定進行。

participants-responds = 回應
participants-notify-explicit = 被問到時
participants-notify-human = 真人的訊息
participants-notify-all = 所有訊息

participants-name = 名稱
participants-prompt = 系統提示詞
participants-prompt-placeholder = 用一小段話說明這位參與者的行事方式。
participants-name-required = 請輸入名稱。
participants-field-refused = { $label }：{ $problem }

participants-cascade = 連續回覆上限
participants-cascade-decrease = 降低連續回覆上限
participants-cascade-increase = 提高連續回覆上限
participants-cascade-lowest = 已是最低上限。
participants-cascade-highest = 已是最高上限。

participants-shared-tag = 共享
participants-no-model = 未設定模型

participants-cancel = 取消
participants-save = 儲存
participants-remove = 移除
participants-remove-name = 移除 { $name }
participants-edit = 編輯
participants-edit-name = 編輯 { $name }
participants-dismiss = 忽略
participants-not-now = 暫不
participants-loading = 正在載入…
participants-retry = 重試
participants-refresh-failed = 無法重新整理——重試
