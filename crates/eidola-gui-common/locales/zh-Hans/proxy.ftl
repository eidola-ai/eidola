# 设置 ▸ 代理 —— 本地推理代理（src/proxy_settings.rs），简体中文。

proxy-lead = 让这台电脑上的其他工具使用你通过 Eidola 访问的模型。它们使用 OpenAI 或 Anthropic 的 API，请求的每次补全都会写入“记录”。其余取决于请求去往哪里：Eidola 托管服务经过证明，由你的钱包付费；设备端模型在这台电脑上运行，不产生费用；你自己添加的服务器会被直接访问，没有证明，适用该服务器自己的条款。

proxy-serve = 处理请求
proxy-serve-name = 通过 Eidola 处理本地请求

proxy-listening = 正在监听 { $address }
proxy-stopped = 未监听
proxy-listen-failed = 无法监听该地址——“{ $reason }”

proxy-exposed-warning = 该地址可从你的网络访问，而代理尚未加密。经由它传输的一切——你的提示词与回答——都是明文。

proxy-address = 地址
proxy-address-name = 代理监听的 IP 地址
proxy-port-name = 代理监听的端口
proxy-binding-change = 更改…
proxy-binding-save = 保存
proxy-binding-cancel = 取消

proxy-backends = 后端
proxy-backends-note = 只有你在这里勾选的才可访问。工具指定其他任何内容都会被告知该模型不存在。请求模型列表也会写入“记录”；对于你自己添加的服务器，它会用该服务器的密钥向其索取模型目录。
proxy-backend-name = 通过代理提供 { $backend }
proxy-backends-empty = 尚未配置任何后端。

proxy-exposure = 设备端模型
proxy-exposure-loaded = 仅已加载
proxy-exposure-downloaded = 全部已下载
proxy-exposure-note = “全部已下载”会在第一个指定该模型的请求到来时启动引擎，这需要一段时间并占用内存。“仅已加载”只提供正在运行的模型。

proxy-keys = API 密钥
proxy-keys-note = 工具以 Bearer 令牌或 x-api-key 发送密钥。Eidola 只保存它的哈希，因此密钥只显示一次，之后无法再次显示。
proxy-keys-cache-note = 指明缓存（prompt_cache_key 或 Claude Code 的会话）的请求会以 Eidola 自己的密钥缓存，绝不使用工具的，该密钥按 Eidola 的时间表更换。“自动缓存”也会缓存工具的其他请求，按每个提示词的开头分组。作答的服务器能看出同一密钥下的请求属于一组。
proxy-keys-empty = 尚无密钥——在你创建之前，任何东西都无法访问代理。
proxy-key-label-placeholder = 什么将使用这个密钥？
proxy-key-create = 生成密钥
proxy-key-creating = 正在生成…
proxy-key-show-first = 请先复制上面的密钥并按“完成”。
proxy-key-revoked = 已吊销
proxy-key-unused = 从未使用
proxy-key-used = 已使用
proxy-key-revoke = 吊销
proxy-key-revoke-name = 吊销名为 { $label } 的密钥
proxy-key-auto-cache = 自动缓存
proxy-key-auto-cache-name = 缓存来自 { $label } 且未指明缓存密钥的请求
proxy-key-strict-fields = 拒绝未知字段
proxy-key-strict-fields-name = 拒绝来自 { $label } 且含有 Eidola 不接受的字段的请求

proxy-key-minted = 现在就复制。Eidola 只保存了它的哈希，无法再次显示。
proxy-key-copy = 复制
proxy-key-done = 完成

proxy-failed = 无法读取代理的设置。
proxy-retry = 重试
proxy-keys-failed = 无法列出 API 密钥。
proxy-backends-failed = 无法读取后端列表。
proxy-loading = 正在加载…
proxy-stale = 无法刷新——显示的是上次的结果。

proxy-error-not-an-address = { $value } 不是 IP 地址。代理监听的是地址，而不是名称。
proxy-error-no-port = 代理需要一个端口。端口 0 会随便占用一个空闲端口，那不是能告诉工具的地址。
proxy-error-not-a-port = { $value } 不是端口。端口是 1 到 65535 之间的整数。
proxy-error-key-needs-name = 密钥需要一个名称，以便你日后分辨是哪个工具持有它。
proxy-error-cannot-listen = 无法在 { $address } 上监听——“{ $reason }”
proxy-error-stopped-accepting = 代理已停止接受连接——“{ $reason }”
proxy-error-about = { $subject }：{ $message }
proxy-error-dismiss-name = 忽略关于“{ $subject }”的消息
