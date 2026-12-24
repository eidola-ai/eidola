# 設定 ▸ 後端 — 直連引擎：你自己的 Eidola 推論節點，本應用憑其權杖直接連線。

engines-kind = Eidola 引擎
engines-add-lead = 你自己的 Eidola 推論節點，直接連線：沒有閘道，沒有帳戶，不計費。
engines-add-url-hint = 必填：你的節點提供服務的位址。
engines-add-token = 權杖
engines-add-token-hint = 你的節點啟動時使用的權杖。可以先留空，稍後在該引擎自己的設定中填寫。它不會再次顯示。
engines-add-note = 其他一切（用於核對的度量值、硬體憑證）都沿用此版本應用程式的設定，直到你在該引擎自己的設定中變更。
engines-token-refused-shape = 這不是 Eidola 節點啟動時使用的權杖：權杖由 16 到 1024 個可見 ASCII 字元組成。未儲存任何內容。
engines-attention-no-token = 未設定權杖
engines-named = { $name }（你的引擎）

engines-subtitle = 你自己的 Eidola 推論節點，直接連線：沒有閘道，沒有帳戶，不計費。它的模型以 <model>@{ $backend } 的形式指定。
engines-disabled = 此引擎已關閉：不會向它傳送任何內容。
engines-loading = 正在載入此引擎的設定…
engines-url = 位址
engines-url-status = 你的節點的位址。每次連線都會先核對它的證明。
engines-url-change-name = 變更引擎的位址

engines-token = 權杖
engines-token-set = 已設定。它從不顯示，移除引擎時會一併忘記。
engines-token-unset = 未設定：設定之前不會向引擎傳送任何內容。
engines-token-set-verb = 設定…
engines-token-replace = 取代…
engines-token-set-name = 設定引擎的權杖
engines-token-replace-name = 取代引擎的權杖
engines-token-clear = 清除
engines-token-clear-name = 忘記引擎的權杖
engines-token-field = 引擎的權杖
engines-token-save-name = 儲存權杖
engines-token-cancel-name = 取消設定權杖

engines-model = 模型
engines-model-unchecked = 尚未檢查。「檢查」會詢問引擎提供哪個模型；你不按它，就不會詢問任何內容。
engines-model-checking = 正在詢問引擎…
engines-model-found = { $name } · 權重 { $hash }
engines-model-check = 檢查
engines-model-check-again = 再次檢查
engines-model-try-again = 重試
engines-model-check-name = 詢問 { $backend } 提供哪個模型

engines-refused = { $refusal ->
        [disabled] 引擎已關閉，因此沒有詢問任何內容。請啟用它，然後再次檢查。
        [no-token] 未設定權杖，因此沒有詢問任何內容。請設定權杖，然後再次檢查。
        [info-unreadable] 引擎沒有說明它提供哪個模型。
        [unknown-weights] 引擎提供的權重（{ $hash }）此版本應用程式不認識，因此不會向它傳送任何內容。
        [unverified] 引擎提供模型的方式不同於經過驗證的部署，因此不會向它傳送任何內容。
        [unbound-pin] 引擎的證明符合的度量值並不屬於它所提供的權重（{ $hash }），因此不會向它傳送任何內容。
        [wrong-token] 引擎沒有接受該權杖。請取代它，然後再次檢查。
        [weights-mismatch] 引擎提供的權重與它描述的不同。如果再次檢查仍是同樣的結果，表示節點設定有誤。
        [no-model] 引擎不提供它所描述的模型。
        [overloaded] 引擎正忙於處理其他請求。
        [failed] 引擎的回答中途失敗（「{ $error }」）。
        [unresponsive] 引擎沒有及時回應。
        [unreachable] 無法連線到引擎：「{ $error }」
        [attestation] 引擎的證明與用來核對它的度量值不符，因此沒有傳送任何內容：「{ $error }」
       *[other] 「{ $error }」
    }

engines-pins = 受信任的度量值
engines-pins-build = { $count ->
       *[other] { $count } 個度量值，內建於此版本應用程式。
    }
engines-pins-override = { $count ->
       *[other] { $count } 個你自己的度量值，取代此版本內建的。
    }
engines-pin-for = 用於 { $name }（{ $hash }）
engines-pin-any = 用於此版本認識的任何模型
engines-pin-gpus = { $gpus ->
        [0] 無 GPU
       *[other] { $gpus } 個 GPU
    }
engines-pin-not-trusted = 此版本內建——未受信任
engines-pin-copy-name = 複製 { $summary } 的完整 pin
engines-pin-untrust-name = 取消信任度量值 { $summary }
engines-pin-trust-name = 信任此版本的度量值 { $summary }
engines-pins-revert = 還原為此版本內建的
engines-pins-revert-name = 讓引擎還原為此版本的度量值
engines-pins-trust-new = 信任一個度量值…
engines-pins-trust-new-name = 為此引擎信任一個你自己的度量值
engines-pins-add-name = 要信任的度量值，以完整固定值表示
engines-pins-add-hint = 以 JSON 貼上完整固定值：它的啟動身分、機器策略以及它所證明的 GPU。它提供的模型仍必須是此版本應用程式認識的。
engines-pins-add-submit-name = 信任此度量值
engines-pins-add-cancel-name = 取消信任度量值
engines-pins-refused = 該固定值被拒絕：「{ $error }」
engines-warning-name = { $summary }此引擎不再依此版本應用程式內建的度量值核對。
engines-warning-body = 此引擎不再依此版本應用程式內建的度量值核對：由你為該部署擔保，並且會接受它提供的、此版本認識的任何模型。除非你確切知道為何這樣設定，否則請還原。

space-error-engine = { $refusal ->
        [disabled] { $backend } 已關閉，因此沒有向它傳送任何內容。請在 設定 ▸ 後端 ▸ { $backend } 中啟用。
        [no-token] { $backend } 未設定權杖，因此沒有傳送任何內容。請在 設定 ▸ 後端 ▸ { $backend } 中設定。
        [info-unreadable] { $backend } 沒有說明它提供哪個模型，因此沒有傳送任何內容。請在 設定 ▸ 後端 ▸ { $backend } 中檢查。
        [unknown-weights] { $backend } 提供的權重（{ $hash }）此版本應用程式不認識，因此沒有傳送任何內容。
        [unverified] { $backend } 提供模型的方式不同於經過驗證的部署，因此沒有傳送任何內容。
        [unbound-pin] { $backend } 的證明符合的度量值並不屬於它所提供的權重（{ $hash }），因此沒有傳送任何內容。
        [wrong-token] { $backend } 沒有接受它的權杖，因此沒有得到回答。請在 設定 ▸ 後端 ▸ { $backend } 中取代。
        [weights-mismatch] { $backend } 提供的權重與它描述的不同，因此沒有得到回答。請在 設定 ▸ 後端 ▸ { $backend } 中再次檢查。
        [no-model] { $backend } 不提供所請求的模型，因此沒有得到回答。請在 設定 ▸ 後端 ▸ { $backend } 中再次檢查。
        [overloaded] { $backend } 正忙於處理其他請求，因此沒有得到回答。請稍後再試。
        [failed] { $backend } 的回答中途失敗（「{ $error }」），因此沒有保留。請重試。
        [unresponsive] { $backend } 沒有及時回應，因此它的回答沒有保留。請重試，或檢查它是否在執行。
       *[other] { $backend } 拒絕了請求：「{ $error }」
    }
