# The first run on a phone (src/ui/onboarding.rs), Simplified Chinese: the
# desktop app's onboarding translations where the words are the same.

# The screen's title.
onboarding-title = 欢迎

# The two published document titles and the id placeholder are deliberately
# absent, as on the desktop: they fall back to the English source.

onboarding-get-started-body =
    ## 开始使用

    你需要一些额度才能运行模型。

    你的账户只是一个随机标识——购买额度是唯一会触及付款方式的步骤，即便如此，我们在结构上也无法把你的请求与它关联起来。

onboarding-link-unlinkability = 你的请求如何与付款保持互不关联
onboarding-cta-skip-account = 不使用账户继续。
onboarding-cta-plans = 选择方案…
onboarding-create-failed = 无法创建账户。{ $reason }
onboarding-verify-failed = 无法查询该账户。{ $reason }

onboarding-accept-terms-body =
    ## 同意条款

    请阅读现行的 { -fixed-terms-of-service } 和 { -fixed-privacy-policy }。你的同意会记录在此账户上。
onboarding-cta-review-terms = 查看并同意条款…
onboarding-cta-record-agreement = 记录我的同意。
onboarding-cta-record-agreement-pending = 正在记录你的同意…
onboarding-terms-recorded = 你的同意已记录。
onboarding-cta-continue = 继续。
onboarding-accept-failed = 无法记录同意。{ $reason }
onboarding-terms-outstanding = 此账户对 { $documents } 的同意尚未记录，因此在记录之前，它的购买会被拒绝。
onboarding-terms-unknown = 无法确认此账户对条款的同意是否已记录，因此购买可能会被拒绝。{ $reason }
