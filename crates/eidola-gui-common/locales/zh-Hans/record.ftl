# The Record（src/record.rs），简体中文。

record-title = 记录
record-sections = 记录的各部分
record-section-attestations = 证明
record-section-requests = 请求
record-section-spending = 花费

record-refresh = 刷新
record-refresh-new = 有新条目——刷新

record-loading = 正在加载…
record-load-more = 加载更多…
record-loading-more = 正在加载更多…
record-empty-attestations = 还没有记录任何证明。
record-empty-requests = 还没有记录任何请求。
record-empty-spending = 还没有任何花费。

record-no-attestation = “记录”中没有证明 { $hash }。
record-no-request = “记录”中没有请求 { $id }。

record-attestation-name = 证明 { $hash }
record-pcr = pcr { $digest }
record-no-pcr = 无 pcr 摘要
record-connections = { $number } 个连接

record-request-name = { $request } — { $outcome }
record-failed = 失败
record-no-response = 无响应
record-duration = { $ms } 毫秒
record-attempt = 第 { $number } 次尝试
record-credential = 凭据 { $nonce }
record-attested = 已证明

record-credential-state =
    { $state ->
        [active] 凭据 { $nonce } · 可用
        [spending] 凭据 { $nonce } · 进行中
        [spent] 凭据 { $nonce } · 已花费
        [expired] 凭据 { $nonce } · 已过期
       *[other] 凭据 { $nonce } · { $state }
    }
record-credits = { $credits } 点额度
record-credits-held = 已预留 { $credits } 点额度
record-credits-charged = 已扣除 { $credits } 点额度
record-in-space = 在“{ $title }”中
record-in-untitled-space = 在未命名的空间中

record-detail = 条目详情
record-detail-loading = 正在加载条目
record-back = ‹ { $section }
record-back-name = 返回{ $section }

record-field-hash = 哈希
record-field-pcr = PCR 摘要
record-field-recorded = 记录时间
record-field-size = 大小
record-field-request = 请求
record-field-endpoint = 地址
record-field-transport = 传输方式
record-field-status = 状态
record-field-sent = 发送时间
record-field-attestation = 证明
record-field-credential = 凭据
record-field-retry = 重试
record-field-space = 空间

record-status-error = { $status } — { $error }
record-status-no-response-error = 无响应 — { $error }
record-status-no-response = 未记录到响应
record-attempt-retry = 第 { $number } 次尝试 — 重试 { $id }
record-open-attestation = 打开证明 { $hash }
record-open-space = 打开空间 { $title }

record-payload =
    { $kind ->
        [request-headers] 请求标头
        [request-body] 请求正文
        [response-headers] 响应标头
        [response-body] 响应正文
       *[document] 文档
    }
record-payload-copy = 复制
record-payload-copy-name =
    { $kind ->
        [request-headers] 复制请求标头
        [request-body] 复制请求正文
        [response-headers] 复制响应标头
        [response-body] 复制响应正文
       *[document] 复制文档
    }
record-payload-copied =
    { $kind ->
        [request-headers] 已复制请求标头
        [request-body] 已复制请求正文
        [response-headers] 已复制响应标头
        [response-body] 已复制响应正文
       *[document] 已复制文档
    }
record-payload-none = （未记录）
record-payload-empty = （空）
record-payload-capped = 仅显示 { $size } 中的前 64 KiB——“复制”会包含全部数据。
