# The first run on a phone (src/ui/onboarding.rs), Traditional Chinese: the
# desktop app's onboarding translations where the words are the same.

# The screen's title.
onboarding-title = 歡迎

# The two published document titles and the id placeholder are deliberately
# absent, as on the desktop: they fall back to the English source.

onboarding-get-started-body =
    ## 開始使用

    你需要一些額度才能執行模型。

    你的帳戶只是一個隨機識別碼——購買額度是唯一會觸及付款方式的步驟，即使如此，我們在結構上也無法把你的請求與它關聯起來。

onboarding-link-unlinkability = 你的請求如何與付款保持互不關聯
onboarding-cta-skip-account = 不使用帳戶繼續。
onboarding-cta-plans = 選擇方案…
onboarding-create-failed = 無法建立帳戶。{ $reason }
onboarding-verify-failed = 無法查詢該帳戶。{ $reason }

onboarding-accept-terms-body =
    ## 同意條款

    請閱讀現行的 { -fixed-terms-of-service } 與 { -fixed-privacy-policy }。你的同意會記錄在此帳戶上。
onboarding-cta-review-terms = 檢視並同意條款…
onboarding-cta-record-agreement = 記錄我的同意。
onboarding-cta-record-agreement-pending = 正在記錄你的同意…
onboarding-terms-recorded = 你的同意已記錄。
onboarding-cta-continue = 繼續。
onboarding-accept-failed = 無法記錄同意。{ $reason }
onboarding-terms-outstanding = 此帳戶對 { $documents } 的同意尚未記錄，因此在記錄之前，它的購買會被拒絕。
onboarding-terms-unknown = 無法確認此帳戶對條款的同意是否已記錄，因此購買可能會被拒絕。{ $reason }
