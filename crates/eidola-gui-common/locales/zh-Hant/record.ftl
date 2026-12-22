# The Record（src/record.rs），繁體中文。

record-title = 紀錄
record-sections = 紀錄的各部分
record-section-attestations = 證明
record-section-requests = 請求
record-section-spending = 花費

record-refresh = 重新整理
record-refresh-new = 有新項目——重新整理

record-loading = 正在載入…
record-load-more = 載入更多…
record-loading-more = 正在載入更多…
record-empty-attestations = 還沒有記錄任何證明。
record-empty-requests = 還沒有記錄任何請求。
record-empty-spending = 還沒有任何花費。

record-no-attestation = 「紀錄」中沒有證明 { $hash }。
record-no-request = 「紀錄」中沒有請求 { $id }。

record-attestation-name = 證明 { $hash }
record-pcr = pcr { $digest }
record-no-pcr = 無 pcr 摘要
record-connections = { $number } 個連線

record-request-name = { $request } — { $outcome }
record-failed = 失敗
record-no-response = 無回應
record-duration = { $ms } 毫秒
record-attempt = 第 { $number } 次嘗試
record-credential = 憑證 { $nonce }
record-attested = 已證明

record-credential-state =
    { $state ->
        [active] 憑證 { $nonce } · 可用
        [spending] 憑證 { $nonce } · 進行中
        [spent] 憑證 { $nonce } · 已花費
        [expired] 憑證 { $nonce } · 已過期
       *[other] 憑證 { $nonce } · { $state }
    }
record-credits = { $credits } 點額度
record-credits-held = 已預留 { $credits } 點額度
record-credits-charged = 已扣除 { $credits } 點額度
record-in-space = 在「{ $title }」中
record-in-untitled-space = 在未命名的空間中

record-detail = 項目詳細資料
record-detail-loading = 正在載入項目
record-back = ‹ { $section }
record-back-name = 返回{ $section }

record-field-hash = 雜湊
record-field-pcr = PCR 摘要
record-field-recorded = 記錄時間
record-field-size = 大小
record-field-request = 請求
record-field-endpoint = 位址
record-field-transport = 傳輸方式
record-field-status = 狀態
record-field-sent = 傳送時間
record-field-attestation = 證明
record-field-credential = 憑證
record-field-retry = 重試
record-field-space = 空間

record-status-error = { $status } — { $error }
record-status-no-response-error = 無回應 — { $error }
record-status-no-response = 未記錄到回應
record-attempt-retry = 第 { $number } 次嘗試 — 重試 { $id }
record-open-attestation = 開啟證明 { $hash }
record-open-space = 開啟空間 { $title }

record-payload =
    { $kind ->
        [request-headers] 請求標頭
        [request-body] 請求本文
        [response-headers] 回應標頭
        [response-body] 回應本文
       *[document] 文件
    }
record-payload-copy = 複製
record-payload-copy-name =
    { $kind ->
        [request-headers] 複製請求標頭
        [request-body] 複製請求本文
        [response-headers] 複製回應標頭
        [response-body] 複製回應本文
       *[document] 複製文件
    }
record-payload-copied =
    { $kind ->
        [request-headers] 已複製請求標頭
        [request-body] 已複製請求本文
        [response-headers] 已複製回應標頭
        [response-body] 已複製回應本文
       *[document] 已複製文件
    }
record-payload-none = （未記錄）
record-payload-empty = （空）
record-payload-capped = 僅顯示 { $size } 中的前 64 KiB——「複製」會包含全部資料。
