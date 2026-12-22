# Settings ▸ Wallet（src/wallet.rs），简体中文。

wallet-pane-name = 钱包
wallet-pane-heading = 凭据
wallet-pane-note = 匿名消费凭据会从你的余额中自动生成——服务器无法将它们与你的账户关联。

wallet-pane-recover = 恢复进行中的凭据
wallet-pane-refresh = 刷新
wallet-pane-refresh-name = 刷新凭据
wallet-pane-recovered =
    { $count ->
        [0] 没有可以恢复的凭据。
       *[other] 已恢复 { $count } 个凭据。
    }
wallet-pane-recover-failed = 无法恢复进行中的凭据。{ $reason }

wallet-pane-loading = 正在加载…
wallet-pane-empty = 还没有凭据——开始对话后便会出现。

wallet-pane-credential = 凭据 { $nonce }
wallet-pane-credits = { $credits } 点额度
wallet-pane-active = 可用 · 第 { $generation } 代
wallet-pane-spending = 进行中——已预留 { $credits } 点额度
wallet-pane-spent = 已花费——扣除 { $credits } 点额度
wallet-pane-expired = 已过期
wallet-pane-row-value = { $credits } · { $state }
