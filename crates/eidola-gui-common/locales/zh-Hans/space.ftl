# The conversation window (src/space_view/mod.rs), Simplified Chinese.

space-error-archived = 此对话已归档，无法接收新的回复。
space-error-not-joined = 这是你的助理之间开启的对话。你可以阅读全部内容；若要在这里修改或重新提问，请先发言参与。

space-footnote-delegation-concluded = 已告一段落
space-footnote-delegation-concluded-truncated = 已告一段落，但结束在一条因长度上限而中断的回复上
space-footnote-delegation-paused = 已达到回复上限（{ $depth }/{ $limit }）
space-footnote-delegation-paused-truncated = 已达到回复上限（{ $depth }/{ $limit }），且停在一条因长度上限而中断的回复上
space-footnote-delegation-budget = 已用完全部 { $limit } 个回合
space-footnote-delegation-budget-truncated = 已用完全部 { $limit } 个回合，且停在一条因长度上限而中断的回复上
space-footnote-delegation-failed = 已中止：{ $reason ->
        [upstream] 无法连接到模型
        [funding] 无法为该回合付费
        [configuration] 其设置存在问题
       *[other] 有一个回合未能完成
    }

space-regenerating = 正在重新生成…
space-error-model-unavailable = { $model } 所在的后端已不再提供该模型，也不会由其他模型代为作答。没有发送任何请求，也没有产生任何费用——请改选一个模型后重试。
space-error-model-not-serving = { $model } 目前不可用：没有任何服务在运行它，也不会由其他模型代为作答。没有发送任何请求，也没有产生任何费用——请稍后重试，或改选一个模型。
space-error-local-model-not-added = { $model } 在这台电脑上运行，但不是这里已添加的模型，因此没有发送任何内容。请在 设置 ▸ 后端 ▸ Local 中添加或下载一个模型，或改选其他模型后重试。
space-error-local-model-missing = { $model } 的文件已不在原处（{ $path }），因此没有发送任何内容。请把它放回去，或在 设置 ▸ 后端 ▸ Local 中忘记该模型并改选其他模型。
space-error-local-model-changed = { $model } 的文件自添加以来已更改，因此没有发送任何内容。如果这是你有意的更改，请在 设置 ▸ 后端 ▸ Local 中接受新文件；否则请放回原来的文件。
space-error-hold-exceeds-denomination = 这条回复的费用可能超出单个请求允许预留的额度，因此该请求没有发送，也没有为它产生任何费用。充值未必能解决这个问题——请缩短对话或改用其他模型。
space-regenerating-elsewhere = 这条回复正在重新生成。
space-answer-cut-off = 这条回复在长度上限处停下。
space-continue-answer = 继续
space-continue-answer-label = 从停下的地方继续这条回复
space-continuing = 正在继续…

space-highlight-picker-group = 引用这段文字的消息
space-highlight-picker-group-post = 引用这条消息部分文字的消息
space-highlight-picker-heading = 引用者
space-highlight-picker-here = { $byline }：{ $snippet }
space-highlight-picker-elsewhere = { $byline }，在 { $space } 中
space-highlight-picker-elsewhere-untitled = { $byline }，在另一个空间中
space-highlight-picker-unnamed = { $space } 中的一条消息
space-highlight-picker-unnamed-untitled = 另一个空间中的一条消息
space-highlight-picker-nth = { $label }（{ $n }）
space-highlight-picker-ordinal = （{ $n }）

space-error-issuer-key-off-calendar = Eidola 服务器提供的支付密钥不符合公开的密钥日程，因此本应用没有使用它。没有发送任何请求，也没有产生任何费用；你已持有的额度仍可正常使用。
space-error-issuer-key-second-for-epoch = Eidola 服务器提供的支付密钥与本应用已有的同一周期密钥不同。诚实的服务器每个周期只使用一个密钥，因此在服务器的密钥恢复一致之前，本应用不会领取新的额度。没有发送任何请求，也没有产生任何费用；你已持有的额度仍可正常使用。
space-error-issuer-key-reused = Eidola 服务器为两个不同的周期提供了同一个支付密钥，诚实的服务器绝不会这样做，因此本应用没有使用它。没有发送任何请求，也没有产生任何费用；你已持有的额度仍可正常使用。
space-error-uncached-retry-unfunded = Eidola 引擎已不再保留此对话之前的上下文，而本应用持有的额度不足以完整地重新发送。没有再从你的账户兑换任何额度。请重试，以新请求的方式发送。

space-error-terms-required = { -fixed-terms-of-service } 或 { -fixed-privacy-policy } 已更新。在你接受当前版本之前无法再兑换额度，因此这个请求没有发送。请在 设置 ▸ 账户 中查看并接受。
