
# Every verified intermediate release is listed, oldest first.
updates-skipped-versions = 已驗證並略過的版本：{ $versions }
updates-checkpoint = 請先安裝此版本，再繼續更新至較新的版本。

updates-check = 立即檢查
updates-check-running = 正在檢查…
updates-this-build = 此版本
updates-checking = 正在檢查更新…
updates-checking-note = 正在連接版本發布來源。
updates-none-yet = 尚未完成過更新檢查。
updates-up-to-date = Eidola 已是最新版本。
updates-latest-release = 最新發布版本：v{ $version }
updates-latest-none = 尚無任何版本被標記為最新版本。
updates-last-checked = { $unit ->
   *[now] 上次檢查：剛剛
    [minutes] 上次檢查：{ $count } 分鐘前
    [hours] 上次檢查：{ $count } 小時前
    [days] 上次檢查：{ $count } 天前
}
updates-check-failed = 無法檢查更新（離線？）。
updates-last-attempt = { $unit ->
   *[now] 上次嘗試：剛剛
    [minutes] 上次嘗試：{ $count } 分鐘前
    [hours] 上次嘗試：{ $count } 小時前
    [days] 上次嘗試：{ $count } 天前
}
updates-reported = 「{ $detail }」

updates-available = Eidola v{ $version } 可供安裝
updates-accepted = 你在檢視警告後接受了此版本的變更。
updates-install = 安裝並重新啟動
updates-downloading = 正在下載…
updates-restart = 重新啟動以更新
updates-installing = 正在安裝…
updates-restarting = 正在重新啟動…
updates-try-again = 重試
updates-view-release = 檢視此版本…
updates-verified = 已驗證 · { $summary }

updates-failed-nothing-offered = 更新未安裝：上次檢查沒有提供已驗證的更新。請重新檢查更新。
updates-failed-offer-changed = 更新未安裝：現在找到的版本（{ $found }）不是上次檢查提供的版本（{ $offered }）。請重新檢查更新。
updates-failed-unreachable = 更新未安裝：無法取得該版本。
updates-failed-rejected = 更新未安裝：無法驗證該版本。
updates-failed-download = 更新未安裝：無法下載。
updates-failed-unsound = 更新未安裝：下載的內容未通過檢查。
updates-failed-storage = 更新未安裝：無法寫入這台電腦。
updates-failed-declined = 更新未安裝：安裝需要管理者密碼，但沒有提供。
updates-failed-no-authorizer = 更新未安裝：安裝套件需要管理者權限，而用於要求授權的 `pkexec` 無法使用。
updates-failed-command = 如需自行安裝，請執行：{ $command }
updates-failed-not-writable = 更新未安裝：此使用者無法寫入 { $directory }。請下載 { $url } 並手動取代該檔案。
updates-failed-not-replaced = 更新未安裝：無法用它取代目前版本。
updates-failed-tor-setup = 更新未安裝：無法在這台電腦上設定 Tor。
updates-failed-no-proxies = 更新未安裝：代理池中沒有代理，請在 設定 ▸ 網路 中加入一個。
updates-failed-setup = 更新未安裝：Eidola 未能做好取得更新的準備。
updates-failed-missing = 更新未安裝：Eidola 已不在 { $path }。
updates-failed-wrong-platform = 更新未安裝：它僅適用於 macOS。
updates-failed-interrupted = 更新在給出結果之前被中斷。請重新檢查更新。
updates-failed-restart = 更新已安裝，但 Eidola 無法重新啟動來執行它。
updates-failed-other = 更新未安裝。

updates-refused-translocated = 由於 Eidola 是在下載位置直接開啟的，macOS 正在從暫時位置執行它。請將它移到「應用程式」並重新開啟，然後再更新。
updates-refused-nix = 此 Eidola 是用 Nix 安裝的。請透過安裝它的 Nix 設定檔來更新。
updates-refused-mobile = 行動應用程式透過自身的外殼更新，而不是透過此安裝程式。
updates-refused-unmanaged = 此 Eidola 是開發版本或解壓縮的封存檔，更新程式不會取代它。請下載發布版本並安裝。
updates-refused-architecture = 沒有為此架構（{ $arch }）發布版本。
updates-refused-unpublished = 版本 { $version } 沒有為這種安裝方式發布任何內容。請從發布頁面手動安裝。
updates-refused-other = 此安裝無法自行更新。

updates-warning = 安全性警告
updates-unverifiable = 無法驗證被標記為最新的版本（v{ $version }）。
updates-unverifiable-consequence = Eidola 已阻止此更新。該版本可能不安全。在採取進一步操作之前，請檢視驗證詳細資訊。
updates-insufficient = 已阻止自行更新到 Eidola v{ $version }。{ $summary }
updates-insufficient-consequence = 簽名已通過驗證。確認全部必要聲明的人數不足。Eidola 無法安裝此版本。
updates-diagnostic = 驗證失敗
updates-review-version = Eidola v{ $version } 需要審查
updates-review-note = 簽名已通過驗證。在允許此更新之前，請審查差異。安裝需要另行操作。
updates-difference-expected = 預期    { $value }
updates-difference-attested = 證明    { $value }
updates-difference-absent = 無
updates-treat-as-update = 視為更新

updates-summary = { $count } 份完整證明 · 需要 { $required } 份
updates-omissions = 有證明人未確認某項聲明
updates-omission = { $name } 未確認 { $claim }
updates-signed-note = 已簽署的說明
updates-no-note = 未提供說明。
updates-attestations = 證明詳細資訊
updates-signing-key = 簽署金鑰 SHA-256
updates-claim-affirmed = ✓ { $name } · 已證明
updates-claim-unaffirmed = ✕ { $name } · 未確認
updates-no-attestation = 此版本中沒有 { $name } 的證明
updates-no-attestation-key = 此版本中沒有以下金鑰的證明
updates-notes = 版本說明
updates-authorization = 版本授權
updates-statement-sha256 = 已簽署的版本聲明 SHA-256
updates-authorizing-key = 授權金鑰 SHA-256
updates-ci = GitHub Actions 簽名
updates-manifest-signer = 資訊清單簽署者
updates-issuer = 簽發者
updates-source-commit = 經認證的原始碼提交
updates-runner = 簽署執行器
updates-manifest-sha256 = 構件資訊清單 SHA-256
updates-run = 簽署執行紀錄
updates-code = 程式碼變更
updates-installed-commit = 已安裝的提交
updates-offered-commit = 提供的提交
updates-compare = 比較提交
updates-source = 檢視原始碼
updates-installed-guarantees = 已安裝版本的保證
updates-offered-guarantees = 所提供版本的保證
updates-privacy = 隱私保證
updates-privacy-changed = 隱私保證 · 文字已變更
updates-privacy-unchanged = 隱私保證 · 未變更
updates-installed-document = 已安裝文件 SHA-256
updates-offered-document = 所提供文件 SHA-256
updates-detail = 詳細資訊

updates-progress-downloading = 正在下載 Eidola v{ $version }。
updates-progress-ready = Eidola v{ $version } 已下載。重新啟動即可安裝。
updates-progress-installing = 正在安裝 Eidola v{ $version }。
updates-progress-installed = Eidola v{ $version } 已安裝。Eidola 正在重新啟動。
