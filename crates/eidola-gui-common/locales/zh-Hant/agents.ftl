# Settings ▸ Agents, Traditional Chinese.

agents-title = 助理
agents-lead = 你共享的助理在它加入的每個空間裡都是同一位同事。你在這裡的設定會隨它到處生效；各空間仍可為自己單獨覆寫。
agents-load-failed = 無法載入你共享的助理。
agents-list = 共享的助理
agents-empty = 還沒有共享的助理。打開某個空間的檢閱器，選擇「共享此助理…」，讓它走出那個對話。

agents-summary = { $policy ->
    [human] { $model } · 回應真人的訊息
    [all] { $model } · 回應所有訊息
   *[explicit] { $model } · 被問到時回應
}
agents-summary-no-model = { $policy ->
    [human] 未設定模型 · 回應真人的訊息
    [all] 未設定模型 · 回應所有訊息
   *[explicit] 未設定模型 · 被問到時回應
}

agents-notebook = 筆記本
agents-notebook-name = 打開 { $name } 的筆記本
agents-close = 關閉
agents-close-name = 關閉 { $name }
agents-save-name = 儲存 { $name }

agents-editor-name = { $name } 的設定
agents-editor-lead = 這些是助理本身的設定 — 它所在的每個空間都會遵循，除非該空間另有設定。
agents-charter = 職責說明

agents-retire = 退役
agents-retire-name = 讓 { $name } 退役
agents-retire-note = 退役會將此助理移出助理庫，並封存它的筆記本。它寫下的內容會留在原處，此操作無法復原。
agents-retire-cancel = 保留
agents-retire-cancel-name = 保留 { $name }

agents-dismiss-name = 關閉關於「{ $name }」的訊息
