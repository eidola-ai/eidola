# Settings ▸ Space Templates, Traditional Chinese.

templates-title = 空間範本
templates-lead = 範本決定新空間裡有誰。「新增空間」使用預設範本；其餘範本列在「空間」選單中。
templates-load-failed = 無法載入你的空間範本。
templates-new = 新增範本…
templates-new-name = 新增範本

templates-summary = 連續回覆 { $limit } 則 · { $names }
templates-summary-router = 連續回覆 { $limit } 則 · 路由 { $router } · { $names }
templates-no-agents = 沒有助理
templates-default-tag = 預設
templates-default-name = { $name } — 預設範本
templates-set-default = 設為預設
templates-set-default-name = 將 { $name } 設為預設範本

templates-editor-name = 編輯 { $name }
templates-name = 範本名稱
templates-save = 儲存範本
templates-cascade-help = 助理連續回覆多少則後，空間會暫停。
templates-router-cost = 由此範本建立的空間中，每則訊息都會經過此模型路由，並按次計費。本機模型路由免費。
templates-participants = 參與者
templates-add-participant = 加入參與者…
templates-add-participant-name = 加入參與者
templates-participant-number = 參與者 { $number }
templates-remove-participant-number = 移除參與者 { $number }

templates-shared-name = { $name } — 共享的參與者
templates-shared-responds = { $policy ->
    [human] 回應真人的訊息
    [all] 回應所有訊息
   *[explicit] 被問到時回應
}
templates-shared-model = { $policy ->
    [human] { $model } · 回應真人的訊息
    [all] { $model } · 回應所有訊息
   *[explicit] { $model } · 被問到時回應
}
