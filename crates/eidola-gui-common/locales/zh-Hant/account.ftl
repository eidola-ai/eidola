# Settings ▸ Account (src/account.rs), Traditional Chinese.

account-heading = 帳戶

account-id-label = 帳戶 ID
account-secret-label = 帳戶金鑰
account-id-copy = 複製帳戶 ID
account-secret-copy = 複製帳戶金鑰
account-id-copied = 已複製帳戶 ID
account-secret-copied = 已複製帳戶金鑰
account-secret-show = 顯示帳戶金鑰
account-secret-hide = 隱藏帳戶金鑰

account-reset = 重設帳戶…
account-reset-warning = 這會在此裝置上忘記帳戶金鑰。剩餘餘額將無法再使用；本機的花費紀錄仍保留在「紀錄」中。
account-reset-confirm = 重設帳戶
account-reset-keep = 保留帳戶

account-none = 還沒有帳戶——新增空間（{ $chord }）會引導你完成設定。
account-set-up = 設定帳戶…

account-balance-heading = 餘額
account-balance-amount = { $credits } 點可用額度
account-balance-unit = 點可用額度
account-pool =
    { $source ->
        [purchase] 購買——{ $credits } 點額度
        [subscription] 訂閱——{ $credits } 點額度
       *[other] 其他——{ $credits } 點額度
    }
account-pool-expiring = { $pool } · { $expiry }
account-expiry =
    { $when ->
        [today] 今天過期
        [tomorrow] 明天過期
        [days] { $amount } 天後過期
        [weeks] { $amount } 週後過期
        [months] { $amount } 個月後過期
        [years] { $amount } 年後過期
       *[past] 已過期
    }
account-pool-name = 額度組成 { $number }
account-loading = 正在載入…
account-not-loaded = 未載入。
account-refresh = 重新整理
account-refresh-name = 重新整理餘額

account-subscription-heading = 訂閱
account-subscription-checking = 正在檢查你的訂閱…
account-subscription-failed = 無法檢查你的訂閱
account-subscription-stale = 無法重新檢查你的訂閱——顯示的是上次的結果。
account-subscription-retry = 重試
account-subscription-check-again = 再次檢查
account-subscription-status =
    { $status ->
        [active] 你的訂閱處於有效狀態。
        [trialing] 你的訂閱處於試用期。
        [past_due] 你的訂閱有效，但有一筆付款未成功。請更新付款方式以保留訂閱。
       *[other] 你的訂閱仍然生效，回報的狀態為「{ $status }」。
    }
account-subscription-in-force = 你的訂閱仍然生效。
account-subscription-period =
    { $when ->
        [today] 目前的計費週期今天結束。
        [tomorrow] 目前的計費週期明天結束。
        [days] 目前的計費週期將在 { $amount } 天後結束。
        [weeks] 目前的計費週期將在 { $amount } 週後結束。
        [months] 目前的計費週期將在 { $amount } 個月後結束。
        [years] 目前的計費週期將在 { $amount } 年後結束。
       *[past] 目前的計費週期已結束。
    }
account-subscription-summary = { $standing }{ $period }
account-subscription-inactive = 你目前沒有訂閱。
account-subscription-none = 此帳戶沒有訂閱。
account-manage = 管理訂閱
account-manage-note = 在瀏覽器中開啟我們支付處理商的帳單入口網站。
account-billing = 帳單與收據
account-billing-note = 在瀏覽器中開啟我們支付處理商的帳單入口網站，你的付款方式、帳單和過往收據都在那裡。
account-opening = 正在開啟…

account-plans-loading = 正在載入方案…
account-plans-none = 未載入任何方案。
account-plans-none-topups = 目前沒有可用的一次性儲值。

account-terms-outstanding = { -fixed-terms-of-service } 或 { -fixed-privacy-policy } 已更新。你已持有的額度仍可使用，但在你檢視並接受目前版本之前，無法再兌換或購買額度。
account-terms-loading = 正在檢查目前文件…
account-terms-accepting = 正在記錄你的同意…
account-terms-upcoming = 你已接受的某份文件發布了新版本。在其日期之前，你的帳戶不受任何影響；你現在就可以檢視並接受。
account-terms-upcoming-document = { $name }（版本 { $version }）：自{ $date }起需要接受
