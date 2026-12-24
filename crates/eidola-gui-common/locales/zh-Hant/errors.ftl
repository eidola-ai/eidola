# 應用程式核心每種失敗的說明（src/error_copy.rs），繁體中文。

error-with-detail = { $message }詳細資訊：「{ $reason }」
error-about = { $subject }：{ $message }

error-not-configured = 缺少所需的項目，或尚未設定。
error-driven-conversation = 此對話會自行安排回合，因此這裡不接受同時要求回覆的訊息。
error-wrong-post-kind = 無法對這則訊息執行該操作。
error-network = 網路請求失敗。
error-attestation = 證明驗證失敗。
error-attestation-untrusted = 證明驗證失敗：伺服器的飛地度量值不在你的 trusted_measurements 清單中。此用戶端不信任正在執行的伺服器版本。
error-attestation-certificate = 證明驗證失敗：TLS 憑證與經過證明的飛地不符。
error-no-transport = 此版本的 Eidola 無法連上網路。
error-server = 伺服器回應了錯誤（HTTP { $code }）。
error-credential = 錢包中的一個憑證發生問題。
error-no-account = 還沒有帳戶——建立一個即可開始對話。
error-insufficient-balance = 額度不足，無法傳送。請儲值後繼續。
error-provisioning-timeout = 所需的額度沒有及時就緒，因為先前的請求或兌換尚未完成。請過幾分鐘再試。
error-not-a-participant = 該訊息所屬的對話並沒有這位參與者。
error-database = 本機資料庫回報了錯誤。
error-database-in-use = 另一個 Eidola 已開啟本機資料庫，因此目前這個無法使用它。
error-config = 某項設定或某個值有問題。
error-account-not-saved = 帳戶 { $name } 已建立，但此設定檔無法儲存它。
error-backend-held = { $backend } 仍持有帳戶或額度，因此沒有移除。
error-backend-restorable = 一個已移除、名為 { $backend } 的後端仍持有帳戶或額度。請還原它，或者用其他名稱加入這個後端。
error-model-notice-stale = 關於該模型的提示已不再適用，因此沒有做任何變更。
error-internal = Eidola 內部發生問題。
error-local-model = 裝置端模型發生問題。
error-update = 更新發生問題。
error-update-check-unreachable = 取得最新版本的請求失敗。
error-update-check-silent = 伺服器在 { $seconds } 秒內沒有傳送任何資料。
error-update-check-status = 伺服器回應了 HTTP { $code }。
error-update-check-unreadable = 無法將伺服器的回應讀作一個版本。
error-update-check-tor-setup = 無法在這台電腦上設定 Tor。
error-update-check-no-proxies = 代理池中沒有代理，請在 設定 ▸ 網路 中加入一個。
error-update-check-setup = Eidola 未能做好檢查的準備。
error-tool-loop = 模型的工具請求未能完成，因此沒有最終回答。

error-request-refused = { $kind ->
    [invalid] 請求中含有無效的值，因此沒有傳送。
    [too-large] 請求過大，因此沒有傳送。
   *[unsupported] 請求要求了不支援的內容，因此沒有傳送。
}

error-delegation = { $kind ->
    [empty-brief] 委派的對話需要一段工作說明。
    [unknown-parent] 作為委派來源的對話不存在。
    [parent-archived] 此對話已封存，因此無法從中委派工作。
    [spawner] { $name } 不是參與此對話的共享助理，因此不能自行開啟對話。
    [too-deep] 委派層級過深：第 { $count } 層，上限為 { $limit }。
    [too-many-open] 該助理開啟的委派對話過多：{ $count } 個，上限為 { $limit }。
    [too-many-agents] 一個委派對話容納不下這麼多參與者：{ $count } 位，上限為 { $limit }。
    [no-model] { $name } 沒有自己的模型，因此在委派的對話中永遠不會回答。
    [capability] 此對話沒有 { $name }，因此無法把它交給委派的對話。
    [not-eligible] { $name } 不是可以受邀加入其他對話的共享助理。
    [has-left] { $name } 已不再參與此對話，因此無法受邀加入從中開啟的對話。
    [anchor] 作為委派來源的訊息不是此對話目前顯示的訊息，因此結果無處回報。
    [nothing-to-report-to] 此對話中沒有可以回覆的內容，因此委派的工作永遠無法回報。
   *[other] 委派的對話沒有開啟。
}

error-space-create = 無法建立空間。{ $message }
error-space-rename = 無法重新命名此空間。{ $message }
error-space-archive = 無法封存此空間。{ $message }
error-space-already-archived = 無法封存此空間——它已不在你的資源庫中。

error-space-discarded = 此對話是空的，也從未使用過，因此在最後一個視窗關閉時已被捨棄。

error-record-no-attestation = 「紀錄」中沒有證明 { $hash }。
error-record-no-request = 「紀錄」中沒有請求 { $name }。
