# Settings ▸ Account (src/account.rs), Simplified Chinese.

account-heading = 账户

account-id-label = 账户 ID
account-secret-label = 账户密钥
account-id-copy = 复制账户 ID
account-secret-copy = 复制账户密钥
account-id-copied = 已复制账户 ID
account-secret-copied = 已复制账户密钥
account-secret-show = 显示账户密钥
account-secret-hide = 隐藏账户密钥

account-reset = 重置账户…
account-reset-warning = 这会在此设备上忘记账户密钥。剩余余额将无法再使用；本地的花费记录仍保留在“记录”中。
account-reset-confirm = 重置账户
account-reset-keep = 保留账户

account-none = 还没有账户——新建空间（{ $chord }）会引导你完成设置。
account-set-up = 设置账户…

account-balance-heading = 余额
account-balance-amount = { $credits } 点可用额度
account-balance-unit = 点可用额度
account-pool =
    { $source ->
        [purchase] 购买——{ $credits } 点额度
        [subscription] 订阅——{ $credits } 点额度
       *[other] 其他——{ $credits } 点额度
    }
account-pool-expiring = { $pool } · { $expiry }
account-expiry =
    { $when ->
        [today] 今天过期
        [tomorrow] 明天过期
        [days] { $amount } 天后过期
        [weeks] { $amount } 周后过期
        [months] { $amount } 个月后过期
        [years] { $amount } 年后过期
       *[past] 已过期
    }
account-pool-name = 额度组成 { $number }
account-loading = 正在加载…
account-not-loaded = 未加载。
account-refresh = 刷新
account-refresh-name = 刷新余额

account-subscription-heading = 订阅
account-subscription-checking = 正在检查你的订阅…
account-subscription-failed = 无法检查你的订阅
account-subscription-stale = 无法重新检查你的订阅——显示的是上次的结果。
account-subscription-retry = 重试
account-subscription-check-again = 再次检查
account-subscription-status =
    { $status ->
        [active] 你的订阅处于有效状态。
        [trialing] 你的订阅处于试用期。
        [past_due] 你的订阅有效，但有一笔付款未成功。请更新付款方式以保留订阅。
       *[other] 你的订阅仍然生效，报告的状态为“{ $status }”。
    }
account-subscription-in-force = 你的订阅仍然生效。
account-subscription-period =
    { $when ->
        [today] 当前计费周期今天结束。
        [tomorrow] 当前计费周期明天结束。
        [days] 当前计费周期将在 { $amount } 天后结束。
        [weeks] 当前计费周期将在 { $amount } 周后结束。
        [months] 当前计费周期将在 { $amount } 个月后结束。
        [years] 当前计费周期将在 { $amount } 年后结束。
       *[past] 当前计费周期已结束。
    }
account-subscription-summary = { $standing }{ $period }
account-subscription-inactive = 你目前没有订阅。
account-subscription-none = 此账户没有订阅。
account-manage = 管理订阅
account-manage-note = 在浏览器中打开我们支付处理商的账单门户。
account-billing = 账单与收据
account-billing-note = 在浏览器中打开我们支付处理商的账单门户，你的付款方式、账单和以往收据都在那里。
account-opening = 正在打开…

account-plans-loading = 正在加载方案…
account-plans-none = 未加载任何方案。
account-plans-none-topups = 目前没有可用的一次性充值。

account-terms-outstanding = { -fixed-terms-of-service } 或 { -fixed-privacy-policy } 已更新。你已持有的额度仍可使用，但在你查看并接受当前版本之前，无法再兑换或购买额度。
account-terms-loading = 正在检查当前文件…
account-terms-accepting = 正在记录你的同意…
account-terms-upcoming = 你已接受的某份文件发布了新版本。在其日期之前，你的账户不受任何影响；你现在就可以查看并接受。
account-terms-upcoming-document = { $name }（版本 { $version }）：自{ $date }起需要接受
