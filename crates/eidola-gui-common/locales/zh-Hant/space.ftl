# The conversation window (src/space_view/mod.rs), Traditional Chinese.

space-error-archived = 此對話已封存，無法接收新的回覆。
space-error-not-joined = 這是你的助理之間開啟的對話。你可以閱讀全部內容；若要在這裡修改或重新提問，請先發言參與。

space-footnote-delegation-concluded = 已告一段落
space-footnote-delegation-concluded-truncated = 已告一段落，但結束在一則因長度上限而中斷的回覆上
space-footnote-delegation-paused = 已達到回覆上限（{ $depth }/{ $limit }）
space-footnote-delegation-paused-truncated = 已達到回覆上限（{ $depth }/{ $limit }），且停在一則因長度上限而中斷的回覆上
space-footnote-delegation-budget = 已用完全部 { $limit } 個回合
space-footnote-delegation-budget-truncated = 已用完全部 { $limit } 個回合，且停在一則因長度上限而中斷的回覆上
space-footnote-delegation-failed = 已中止：{ $reason ->
        [upstream] 無法連線到模型
        [funding] 無法為該回合付費
        [configuration] 其設定存在問題
       *[other] 有一個回合未能完成
    }

space-regenerating = 正在重新產生…
space-error-model-unavailable = { $model } 所在的後端已不再提供該模型，也不會由其他模型代為作答。沒有傳送任何請求，也沒有產生任何費用——請改選一個模型後重試。
space-error-model-not-serving = { $model } 目前無法使用：沒有任何服務在執行它，也不會由其他模型代為作答。沒有傳送任何請求，也沒有產生任何費用——請稍後重試，或改選一個模型。
space-error-local-model-not-added = { $model } 在這台電腦上執行，但不是這裡已加入的模型，因此沒有傳送任何內容。請在 設定 ▸ 後端 ▸ Local 中加入或下載一個模型，或改選其他模型後重試。
space-error-local-model-missing = { $model } 的檔案已不在原處（{ $path }），因此沒有傳送任何內容。請把它放回去，或在 設定 ▸ 後端 ▸ Local 中忘記該模型並改選其他模型。
space-error-local-model-changed = { $model } 的檔案自加入以來已變更，因此沒有傳送任何內容。如果這是你有意的變更，請在 設定 ▸ 後端 ▸ Local 中接受新檔案；否則請放回原來的檔案。
space-error-hold-exceeds-denomination = 這則回覆的費用可能超出單一請求允許預留的額度，因此該請求沒有傳送，也沒有為它產生任何費用。儲值未必能解決這個問題——請縮短對話或改用其他模型。
space-regenerating-elsewhere = 這則回覆正在重新產生。
space-answer-cut-off = 這則回覆在長度上限處停下。
space-continue-answer = 繼續
space-continue-answer-label = 從停下的地方繼續這則回覆
space-continuing = 正在繼續…

space-highlight-picker-group = 引用這段文字的訊息
space-highlight-picker-group-post = 引用這則訊息部分文字的訊息
space-highlight-picker-heading = 引用者
space-highlight-picker-here = { $byline }：{ $snippet }
space-highlight-picker-elsewhere = { $byline }，在 { $space } 中
space-highlight-picker-elsewhere-untitled = { $byline }，在另一個空間中
space-highlight-picker-unnamed = { $space } 中的一則訊息
space-highlight-picker-unnamed-untitled = 另一個空間中的一則訊息
space-highlight-picker-nth = { $label }（{ $n }）
space-highlight-picker-ordinal = （{ $n }）

space-error-issuer-key-off-calendar = Eidola 伺服器提供的付款金鑰不符合公開的金鑰時程，因此本應用程式沒有使用它。沒有傳送任何請求，也沒有產生任何費用；你已持有的額度仍可正常使用。
space-error-issuer-key-second-for-epoch = Eidola 伺服器提供的付款金鑰與本應用程式已有的同一週期金鑰不同。誠實的伺服器每個週期只使用一把金鑰，因此在伺服器的金鑰恢復一致之前，本應用程式不會領取新的額度。沒有傳送任何請求，也沒有產生任何費用；你已持有的額度仍可正常使用。
space-error-issuer-key-reused = Eidola 伺服器為兩個不同的週期提供了同一把付款金鑰，誠實的伺服器絕不會這樣做，因此本應用程式沒有使用它。沒有傳送任何請求，也沒有產生任何費用；你已持有的額度仍可正常使用。
space-error-uncached-retry-unfunded = Eidola 引擎已不再保留此對話先前的上下文，而本應用程式持有的額度不足以完整地重新傳送。沒有再從你的帳戶兌換任何額度。請重試，以新請求的方式傳送。

space-error-terms-required = { -fixed-terms-of-service } 或 { -fixed-privacy-policy } 已更新。在你接受目前版本之前無法再兌換額度，因此這個請求沒有傳送。請在 設定 ▸ 帳戶 中檢視並接受。
