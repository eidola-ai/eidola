# 設定 ▸ 後端 —— 後端列表及各後端詳情（src/backends_settings/），繁體中文。

## 列表

backends-title = 後端
backends-lead = 你的助理發出的請求可以前往的地方。選擇一個後端即可檢視和變更。
backends-loading = 正在載入後端…
backends-load-failed = 無法讀取你的後端。
backends-retry = 重試
backends-stale = 無法重新整理——重試
backends-row-name = { $name }
backends-kind-eidola = Eidola 服務
backends-kind-local = 在這台電腦上
backends-kind-openai = OpenAI 相容伺服器
backends-state-on = 已開啟
backends-state-off = 已關閉
backends-state-local = { $count ->
        [0] 尚未加入模型
       *[other] { $count } 個模型
    }{ $loaded ->
        [0] {""}
       *[other] ，{ $loaded } 個已載入
    }
backends-attention-overrides = 信任覆寫已生效
backends-attention-local = { $count } 個需要處理
backends-add = 加入後端…
backends-add-name = 加入一個後端

## 詳情框架

backends-back = ‹ 所有後端
backends-back-name = 返回後端清單
backends-enable = 啟用
backends-disable = 停用
backends-enable-name = 啟用 { $name }
backends-disable-name = 停用 { $name }
backends-remove = 移除
backends-remove-name = 移除 { $name }
backends-disabled-marker = 已停用
backends-save = 儲存
backends-cancel = 取消
backends-copy = 複製
backends-error-about = { $subject }：{ $message }
backends-error-dismiss-name = 忽略關於「{ $subject }」的訊息

## 加入

backends-add-heading = 加入後端
backends-add-kind = 類型
backends-add-kind-name = 加入後端：{ $kind }
backends-add-id = 名稱
backends-add-id-hint = 小寫字母、數字和連字號。模型以 <model>@<name> 的形式指定。
backends-add-url = 基礎 URL
backends-add-key = API 金鑰
backends-add-key-hint = 選填；以 Bearer 權杖傳送。
backends-add-submit = 加入
backends-add-submit-name = 加入此後端
backends-add-cancel-name = 取消加入後端
backends-adding = 正在加入…

## Eidola 服務

backends-eidola-subtitle = 透過 Eidola 服務進行機密推論：經過證明的硬體，匿名額度。停用後即可在沒有帳戶的情況下僅在這台電腦上使用。
backends-eidola-disabled = 沒有帳戶，僅在這台電腦上。啟用 Eidola 即可建立或連結帳戶，並購買機密推論額度。
backends-eidola-loading = 正在載入連線設定…
backends-eidola-warning-title = 信任覆寫已生效
backends-eidola-overridden = 已覆寫：{ $list }。
backends-eidola-overridden-url = 基礎 URL
backends-eidola-overridden-measurements = 受信任的度量值
backends-eidola-overridden-root-ca = 硬體根 CA
backends-eidola-overridden-intermediate-ca = 硬體中繼 CA
backends-eidola-warning-body = 此用戶端不再以內建於此程式的信任根進行驗證。除非你清楚這些設定的原因，否則請還原為固定值。
backends-eidola-warning-name = { $summary }此用戶端不再以內建於此程式的信任根進行驗證。
backends-eidola-url = 基礎 URL
backends-eidola-url-override = 已覆寫——內建固定值為 { $pin }。
backends-eidola-url-pin = 內建固定值——已依此版本的信任根驗證。
backends-eidola-row-status = { $row }：{ $status }
backends-eidola-revert = 還原為固定值
backends-eidola-url-revert-name = 將基礎 URL 還原為固定值
backends-eidola-change = 變更…
backends-eidola-url-change-name = 變更基礎 URL
backends-eidola-measurements = 受信任的度量值
backends-eidola-measurements-override = { $count } 個使用者信任的度量值——覆寫了固定值。
backends-eidola-measurements-pin = 1 個度量值——建置時固定。
backends-eidola-measurements-revert-name = 將受信任的度量值還原為固定值
backends-eidola-trust-new = 信任一個度量值…
backends-eidola-trust-new-name = 信任一個新的度量值
backends-eidola-add-measurement-name = 加入受信任的度量值
backends-eidola-add-measurement-submit-name = 加入這個受信任的度量值
backends-eidola-add-measurement-cancel-name = 取消加入度量值
backends-eidola-open-record = 在「紀錄」中檢視證明證據（{ $chord }）
backends-eidola-open-record-name = 在「紀錄」中檢視證明證據
backends-eidola-pin-not-trusted = 固定值——未受信任
backends-eidola-measurement-copy-name = 複製度量值 { $summary }
backends-eidola-untrust = 取消信任
backends-eidola-untrust-name = 取消信任度量值 { $summary }
backends-eidola-trust = 信任
backends-eidola-trust-pin-name = 信任此版本固定的度量值
backends-eidola-root-ca = 硬體根 CA
backends-eidola-intermediate-ca = 中繼 CA
backends-eidola-ca-override = 自訂憑證——覆寫了 AMD/Intel 廠商憑證鏈。
backends-eidola-ca-pin = 內建的 AMD/Intel 廠商憑證鏈。
backends-eidola-ca-paste-name = 貼上{ $subject } 的 PEM
backends-eidola-ca-set = 設定
backends-eidola-ca-set-name = 設定{ $subject }
backends-eidola-ca-cancel-name = 取消編輯{ $subject }
backends-eidola-ca-copy-name = 複製{ $subject }
backends-eidola-ca-replace = 取代…
backends-eidola-ca-replace-name = 取代{ $subject }
backends-eidola-ca-clear = 清除
backends-eidola-ca-clear-name = 清除{ $subject }
backends-eidola-ca-set-custom = 設定自訂憑證…
backends-eidola-ca-set-custom-name = 設定自訂的{ $subject }
backends-eidola-domain-separator = 域分隔符

## OpenAI 相容伺服器

backends-openai-subtitle = OpenAI 相容伺服器。它的模型以 <model>@{ $backend } 的形式指定。
backends-openai-no-url = 無 URL
backends-openai-key-set = 已設定 API 金鑰，以 Bearer 權杖傳送。
backends-openai-key-unset = 未設定 API 金鑰。
backends-openai-change-name = 變更基礎 URL 或 API 金鑰
backends-openai-key-clear = 清除金鑰
backends-openai-key-clear-name = 忘記此伺服器的 API 金鑰
backends-openai-key-keep-hint = 留空即保留已設定的金鑰，它會傳送到此基礎 URL。
backends-openai-save-name = 儲存基礎 URL 和 API 金鑰
backends-openai-cancel-name = 取消變更基礎 URL 和 API 金鑰
backends-openai-pinned = 固定的模型：{ $models }

## 本機後端

backends-local-subtitle = 這台電腦上的模型，由受管理的 llama.cpp 引擎執行。不收費，無需帳戶。
backends-local-engine = 引擎：llama-server，位於 { $path }
backends-local-no-engine = 此版本未附帶引擎，因此無法在這台電腦上載入模型。（開發版本：執行 `just engine`，或將 `llama_server_path` 設定指向一個 llama-server。）加入和下載模型仍然可用。
backends-local-added = 已加入的模型
backends-local-loading = 正在載入模型…
backends-local-load-failed = 無法讀取這台電腦上的模型。
backends-local-none = 尚未加入模型。加入一個在這台電腦上找到的模型，或從 URL 下載一個。
backends-local-origin = { $source } · { $place }
backends-local-state-available = 可用
backends-local-state-unverified = 可用——檔案在計算雜湊後被改動過；載入時會再次檢查。
backends-local-state-changed = 自加入以來已變更——在你接受新檔案之前不會載入它。
backends-local-state-missing = 遺失——{ $path } 處沒有檔案
backends-local-state-downloading = 正在下載——{ $received }
backends-local-state-downloading-of = 正在下載——{ $received }，共 { $total }
backends-local-state-hashing = 正在讀取檔案以記錄其雜湊——{ $hashed }，共 { $total }
backends-local-state-loading = 正在啟動引擎…
backends-local-state-loaded = 已載入——在 127.0.0.1:{ $port } 上提供服務
backends-local-state-loaded-pinned = 已載入——在 127.0.0.1:{ $port } 上提供服務 · 已固定
backends-local-accepted-hash = 已接受：{ $hash }
backends-local-found-hash = 現在發現：{ $hash }
backends-local-load = 載入
backends-local-load-name = 載入 { $name }
backends-local-unload = 卸載
backends-local-unload-name = 卸載 { $name }
backends-local-pin = 固定
backends-local-pin-name = 固定 { $name }
backends-local-unpin = 取消固定
backends-local-unpin-name = 取消固定 { $name }
backends-local-verify = 驗證
backends-local-verify-name = 驗證 { $name } 的檔案
backends-local-forget = 忘記
backends-local-forget-name = 忘記 { $name }
backends-local-delete = 刪除
backends-local-delete-name = 刪除 { $name } 及其檔案
backends-local-accept = 接受新檔案
backends-local-accept-name = 接受 { $name } 的新檔案
backends-local-cancel-name = 取消下載 { $name }
backends-local-refused-changed = 檔案現在是 { $found }，而不是已接受的 { $accepted }。接受新檔案後才能使用。
backends-local-refused-missing = { $path } 處已經沒有檔案了。
backends-local-refused-not-added = { $model } 不是這裡已加入的模型。

backends-local-failure-download = 無法下載模型。
backends-local-failure-status = 無法下載模型：伺服器回應了 HTTP { $code }。
backends-local-failure-interrupted = 下載中途中斷了。
backends-local-failure-stalled = 下載已停止：{ $seconds } 秒內沒有收到任何資料。
backends-local-failure-part-refused = 無法下載模型：伺服器對 { $file }（該模型的其中一個分割檔）回應了 HTTP { $code }。
backends-local-failure-part-wrong = 無法下載模型：伺服器為 { $file } 傳送的內容不是該模型的這個分割檔。
backends-local-failure-disk-space = 磁碟空間不足：此模型需要 { $needed }，可用空間為 { $available }。
backends-local-failure-save = 無法儲存下載的檔案。
backends-local-failure-name-taken = 下載期間，模型檔案夾中出現了另一個名為 { $file } 的檔案。該檔案保持原樣，下載已放棄。
backends-local-failure-not-added = 模型已下載，但無法加入。
backends-local-failure-start = 無法啟動引擎。
backends-local-failure-exited-loading = 引擎在載入模型時停止了。
backends-local-failure-timeout = 引擎在 { $seconds } 秒後仍未就緒，因此已被停止。
backends-local-failure-exited = 引擎意外停止了。
backends-local-failure-unguarded = 引擎沒有要求金鑰就作出了回應，這台電腦上的其他帳戶本可以使用它，因此已被停止。
backends-local-failure-key = 引擎拒絕了啟動時使用的金鑰，因此已被停止。
backends-local-failure-stopped = 模型載入完成之前，引擎已被停止。

backends-load-refused-unsupported = 此版本的 Eidola 無法在這部裝置上執行模型。
backends-load-refused-no-engine = 此版本的 Eidola 未附帶引擎，因此無法在這台電腦上執行模型。
backends-load-refused-wrong-backend = { $backend } 不在這台電腦上執行模型。
backends-load-refused-backend-changed = 載入模型時 { $backend } 發生了變更。請重試。
backends-load-refused-model-changed = 檢查檔案時 { $model } 發生了變更。請重試。
backends-load-refused-unreadable = 無法讀取模型檔案 { $file }。
backends-load-refused-too-large = 此模型需要約 { $needed } 記憶體，超過了這台電腦上模型可用的 { $budget }。
backends-load-refused-no-room = 此模型需要約 { $needed } 記憶體，但已固定或正在使用的模型佔用了約 { $held }。請在 設定 ▸ 後端 中取消固定或卸載一個模型。
backends-load-refused-no-port = 無法在這台電腦上為引擎分配連接埠。
backends-load-refused-key-file = 無法儲存引擎的金鑰，因此未啟動引擎。
backends-load-refused-quitting = Eidola 正在結束，因此未載入模型。

## 偵測

backends-local-detected = 在這台電腦上
backends-local-detected-lead = Ollama、LM Studio、Hugging Face 快取、llama.cpp 或你的檔案夾在這裡保存的 GGUF 模型。模型加入後才會提供；加入時會讀取整個檔案以記錄其雜湊。
backends-local-find = 尋找模型
backends-local-find-again = 再找一次
backends-local-find-name = 在這台電腦上尋找模型
backends-local-looking = 正在尋找…
backends-local-detected-none = 找不到 GGUF 模型。
backends-local-detect-failed = 無法尋找模型：{ $error }
backends-local-add = 加入
backends-local-add-name = 加入 { $name }
backends-local-adding = 正在加入…
backends-local-added-as = 已加入為 { $model }
backends-local-source-download = 已下載
backends-local-source-store = Eidola 的模型檔案夾
backends-local-source-ollama = Ollama
backends-local-source-lmstudio = LM Studio
backends-local-source-huggingface = Hugging Face 快取
backends-local-source-llamacpp = llama.cpp 快取
backends-local-source-folder = 你的檔案夾
backends-local-source-file = 單一檔案

## 檔案夾

backends-local-folders = 檔案夾
backends-local-folders-lead = 偵測也會尋找你在這裡加入的檔案夾。
backends-local-folder-path = 檔案夾路徑
backends-local-folder-add = 加入檔案夾
backends-local-folder-add-name = 加入此檔案夾
backends-local-folder-saving = 正在儲存…
backends-local-folder-remove-name = 不再尋找 { $path }

## 從 URL

backends-local-url-heading = 從 URL
backends-local-url-lead = 貼上 .gguf 直接連結或 Hugging Face 檔案頁面。
backends-local-url-name = 模型 URL
backends-local-download = 下載
backends-local-download-name = 從該 URL 下載

## 加入的 Eidola 閘道

backends-kind-gateway = Eidola 閘道
backends-add-gateway-url-hint = 選填。留空即使用 Eidola 自己的位址。
backends-add-gateway-note = 其他一切（用於核對的度量值、硬體憑證）都沿用此版本應用程式的設定，直到你在該閘道自己的設定中變更。
backends-add-restore = 還原 { $backend }
backends-gateway-subtitle = 一個 Eidola 閘道，除非在下方另行設定，否則依此版本的度量值核對。它的模型以 <model>@{ $backend } 的形式指定。
backends-gateway-disabled = 此閘道已關閉：不會傳送任何內容給它，連復原請求也不會傳送，它的帳戶和錢包維持不變。重新啟用後，仍在進行中的憑證會復原。
backends-eidola-url-gateway = 此閘道的位址。Eidola 自己的位址是 { $pin }。
backends-holding-account = 一個帳戶
backends-holding-credits = { $credits } 點額度
backends-holding-spending = { $count } 筆進行中的請求或待退回的額度
backends-holding-issuances = { $count } 筆仍在等待答覆的額度購買
backends-holding-history = { $count } 個憑證的歷史紀錄
backends-removal-checking = 正在檢查此閘道持有的內容…
backends-removal-name = 移除 { $name }
backends-removal-title = { $name } 持有移除後仍會保留的內容
backends-removal-body = 移除後，這些內容都會保留在這台電腦上。如果你再次加入名為 { $backend } 的後端，它會原樣回來。
backends-removal-export = 儲存帳戶的復原檔案
backends-removal-export-name = 將此閘道的帳戶儲存到復原檔案
backends-removal-saving = 正在儲存…
backends-removal-saved = 已儲存到 { $path }。請妥善保管：其中包含帳戶的金鑰。
backends-removal-confirm = 移除並保留它們
backends-removal-confirm-name = 移除 { $name }，保留其帳戶和錢包
backends-removal-keep = 保留此閘道
backends-removal-cancel-name = 保留 { $name }
backends-refused-held = { $backend } 現在持有 { $holdings }。進入它的設定並再次選擇「移除」，檢視移除後會保留什麼。
backends-refused-restorable = 一個已移除、名為 { $backend } 的後端仍持有 { $holdings }。還原它即可找回這些內容，或者用其他名稱加入這個後端。
backends-refused-disabled = { $backend } 已關閉，因此沒有傳送任何內容給它。在 設定 ▸ 後端 中啟用它即可使用；它的帳戶和錢包會保留，啟用後仍在進行中的憑證會復原。
backends-models-failed = 無法列出 { $backend } 的模型：{ $reason }
backends-models-retry-name = 重試列出 { $backend } 的模型
