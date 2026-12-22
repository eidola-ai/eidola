# Settings ▸ Wallet（src/wallet.rs），繁體中文。

wallet-pane-name = 錢包
wallet-pane-heading = 憑證
wallet-pane-note = 匿名消費憑證會從你的餘額中自動產生——伺服器無法將它們與你的帳戶關聯。

wallet-pane-recover = 復原進行中的憑證
wallet-pane-refresh = 重新整理
wallet-pane-refresh-name = 重新整理憑證
wallet-pane-recovered =
    { $count ->
        [0] 沒有可以復原的憑證。
       *[other] 已復原 { $count } 個憑證。
    }
wallet-pane-recover-failed = 無法復原進行中的憑證。{ $reason }

wallet-pane-loading = 正在載入…
wallet-pane-empty = 還沒有憑證——開始對話後便會出現。

wallet-pane-credential = 憑證 { $nonce }
wallet-pane-credits = { $credits } 點額度
wallet-pane-active = 可用 · 第 { $generation } 代
wallet-pane-spending = 進行中——已預留 { $credits } 點額度
wallet-pane-spent = 已花費——扣除 { $credits } 點額度
wallet-pane-expired = 已過期
wallet-pane-row-value = { $credits } · { $state }
