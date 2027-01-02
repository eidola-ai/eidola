# 设置 ▸ 后端 —— 后端列表及各后端详情（src/backends_settings/），简体中文。

## 列表

backends-title = 后端
backends-lead = 你的助理发出的请求可以去往的地方。打开一个后端即可查看和更改。
backends-loading = 正在加载后端…
backends-load-failed = 无法读取你的后端。
backends-retry = 重试
backends-stale = 无法刷新——重试
backends-row-name = { $name }
backends-kind-eidola = Eidola 服务
backends-kind-local = 在这台电脑上
backends-kind-openai = OpenAI 兼容服务器
backends-state-on = 已开启
backends-state-off = 已关闭
backends-state-local = { $count ->
        [0] 尚未添加模型
       *[other] { $count } 个模型
    }{ $loaded ->
        [0] {""}
       *[other] ，{ $loaded } 个已加载
    }
backends-attention-overrides = 信任覆盖已生效
backends-attention-local = { $count } 个需要处理
backends-add = 添加后端…
backends-add-name = 添加一个后端

## 详情框架

backends-back = ‹ 所有后端
backends-back-name = 返回后端列表
backends-enable = 启用
backends-disable = 停用
backends-enable-name = 启用 { $name }
backends-disable-name = 停用 { $name }
backends-remove = 移除
backends-remove-name = 移除 { $name }
backends-disabled-marker = 已停用
backends-save = 保存
backends-cancel = 取消
backends-copy = 复制
backends-error-about = { $subject }：{ $message }
backends-error-dismiss-name = 忽略关于“{ $subject }”的消息

## 添加

backends-add-heading = 添加后端
backends-add-kind = 类型
backends-add-kind-name = 添加后端：{ $kind }
backends-add-id = 名称
backends-add-id-hint = 小写字母、数字和连字符。模型以 <model>@<name> 的形式指定。
backends-add-url = 基础 URL
backends-add-key = API 密钥
backends-add-key-hint = 可选；以 Bearer 令牌发送。
backends-add-submit = 添加
backends-add-submit-name = 添加此后端
backends-add-cancel-name = 取消添加后端
backends-adding = 正在添加…

## Eidola 服务

backends-eidola-subtitle = 通过 Eidola 服务进行机密推理：经过证明的硬件，匿名额度。停用后即可在没有账户的情况下仅在这台电脑上使用。
backends-eidola-disabled = 没有账户，仅在这台电脑上。启用 Eidola 即可创建或关联账户，并购买机密推理额度。
backends-eidola-loading = 正在加载连接设置…
backends-eidola-warning-title = 信任覆盖已生效
backends-eidola-overridden = 已覆盖：{ $list }。
backends-eidola-overridden-url = 基础 URL
backends-eidola-overridden-measurements = 受信任的度量值
backends-eidola-overridden-root-ca = 硬件根 CA
backends-eidola-overridden-intermediate-ca = 硬件中间 CA
backends-eidola-warning-body = 此客户端不再以内置于此程序的信任根进行验证。除非你清楚这些设置的原因，否则请恢复为固定值。
backends-eidola-warning-name = { $summary }此客户端不再以内置于此程序的信任根进行验证。
backends-eidola-url = 基础 URL
backends-eidola-url-override = 已覆盖——内置固定值为 { $pin }。
backends-eidola-url-pin = 内置固定值——已按此版本的信任根验证。
backends-eidola-row-status = { $row }：{ $status }
backends-eidola-revert = 恢复为固定值
backends-eidola-url-revert-name = 将基础 URL 恢复为固定值
backends-eidola-change = 更改…
backends-eidola-url-change-name = 更改基础 URL
backends-eidola-measurements = 受信任的度量值
backends-eidola-measurements-override = { $count } 个用户信任的度量值——覆盖了固定值。
backends-eidola-measurements-pin = 1 个度量值——构建时固定。
backends-eidola-measurements-revert-name = 将受信任的度量值恢复为固定值
backends-eidola-trust-new = 信任一个度量值…
backends-eidola-trust-new-name = 信任一个新的度量值
backends-eidola-add-measurement-name = 添加受信任的度量值
backends-eidola-add-measurement-submit-name = 添加这个受信任的度量值
backends-eidola-add-measurement-cancel-name = 取消添加度量值
backends-eidola-open-record = 在“记录”中查看证明证据（{ $chord }）
backends-eidola-open-record-name = 在“记录”中查看证明证据
backends-eidola-pin-not-trusted = 固定值——未受信任
backends-eidola-measurement-copy-name = 复制度量值 { $summary }
backends-eidola-untrust = 取消信任
backends-eidola-untrust-name = 取消信任度量值 { $summary }
backends-eidola-trust = 信任
backends-eidola-trust-pin-name = 信任此版本固定的度量值
backends-eidola-root-ca = 硬件根 CA
backends-eidola-intermediate-ca = 中间 CA
backends-eidola-ca-override = 自定义证书——覆盖了 AMD/Intel 厂商证书链。
backends-eidola-ca-pin = 内置的 AMD/Intel 厂商证书链。
backends-eidola-ca-paste-name = 粘贴{ $subject } 的 PEM
backends-eidola-ca-set = 设置
backends-eidola-ca-set-name = 设置{ $subject }
backends-eidola-ca-cancel-name = 取消编辑{ $subject }
backends-eidola-ca-copy-name = 复制{ $subject }
backends-eidola-ca-replace = 替换…
backends-eidola-ca-replace-name = 替换{ $subject }
backends-eidola-ca-clear = 清除
backends-eidola-ca-clear-name = 清除{ $subject }
backends-eidola-ca-set-custom = 设置自定义证书…
backends-eidola-ca-set-custom-name = 设置自定义的{ $subject }
backends-eidola-domain-separator = 域分隔符

## OpenAI 兼容服务器

backends-openai-subtitle = OpenAI 兼容服务器。它的模型以 <model>@{ $backend } 的形式指定。
backends-openai-no-url = 无 URL
backends-openai-key-set = 已设置 API 密钥，以 Bearer 令牌发送。
backends-openai-key-unset = 未设置 API 密钥。
backends-openai-change-name = 更改基础 URL 或 API 密钥
backends-openai-key-clear = 清除密钥
backends-openai-key-clear-name = 忘记此服务器的 API 密钥
backends-openai-key-keep-hint = 留空即保留已设置的密钥，它会发送到此基础 URL。
backends-openai-save-name = 保存基础 URL 和 API 密钥
backends-openai-cancel-name = 取消更改基础 URL 和 API 密钥
backends-openai-pinned = 固定的模型：{ $models }

## 本地后端

backends-local-subtitle = 这台电脑上的模型，由受管理的 llama.cpp 引擎运行。不收费，无需账户。
backends-local-engine = 引擎：llama-server，位于 { $path }
backends-local-no-engine = 此版本未附带引擎，因此无法在这台电脑上加载模型。（开发版本：运行 `just engine`，或将 `llama_server_path` 设置指向一个 llama-server。）添加和下载模型仍然可用。
backends-local-added = 已添加的模型
backends-local-loading = 正在加载模型…
backends-local-load-failed = 无法读取这台电脑上的模型。
backends-local-none = 尚未添加模型。添加一个在这台电脑上找到的模型，或从 URL 下载一个。
backends-local-origin = { $source } · { $place }
backends-local-state-available = 可用
backends-local-state-unverified = 可用——文件在计算哈希后被改动过；加载时会再次检查。
backends-local-state-changed = 自添加以来已更改——在你接受新文件之前不会加载它。
backends-local-state-missing = 缺失——{ $path } 处没有文件
backends-local-state-downloading = 正在下载——{ $received }
backends-local-state-downloading-of = 正在下载——{ $received }，共 { $total }
backends-local-state-hashing = 正在读取文件以记录其哈希——{ $hashed }，共 { $total }
backends-local-state-loading = 正在启动引擎…
backends-local-state-loaded = 已加载——在 127.0.0.1:{ $port } 上提供服务
backends-local-state-loaded-pinned = 已加载——在 127.0.0.1:{ $port } 上提供服务 · 已固定
backends-local-accepted-hash = 已接受：{ $hash }
backends-local-found-hash = 现在发现：{ $hash }
backends-local-load = 加载
backends-local-load-name = 加载 { $name }
backends-local-unload = 卸载
backends-local-unload-name = 卸载 { $name }
backends-local-pin = 固定
backends-local-pin-name = 固定 { $name }
backends-local-unpin = 取消固定
backends-local-unpin-name = 取消固定 { $name }
backends-local-verify = 校验
backends-local-verify-name = 校验 { $name } 的文件
backends-local-forget = 忘记
backends-local-forget-name = 忘记 { $name }
backends-local-delete = 删除
backends-local-delete-name = 删除 { $name } 及其文件
backends-local-accept = 接受新文件
backends-local-accept-name = 接受 { $name } 的新文件
backends-local-cancel-name = 取消下载 { $name }
backends-local-refused-changed = 文件现在是 { $found }，而不是已接受的 { $accepted }。接受新文件后才能使用。
backends-local-refused-missing = { $path } 处已经没有文件了。
backends-local-refused-not-added = { $model } 不是这里已添加的模型。

backends-local-failure-download = 无法下载模型。
backends-local-failure-status = 无法下载模型：服务器返回了 HTTP { $code }。
backends-local-failure-interrupted = 下载中途断开了。
backends-local-failure-stalled = 下载已停止：{ $seconds } 秒内没有收到任何数据。
backends-local-failure-part-refused = 无法下载模型：服务器对 { $file }（该模型的一个分卷）返回了 HTTP { $code }。
backends-local-failure-part-wrong = 无法下载模型：服务器为 { $file } 发送的内容不是该模型的这个分卷。
backends-local-failure-disk-space = 磁盘空间不足：此模型需要 { $needed }，可用空间为 { $available }。
backends-local-failure-save = 无法保存下载的文件。
backends-local-failure-name-taken = 下载期间，模型文件夹中出现了另一个名为 { $file } 的文件。该文件保持原样，下载已放弃。
backends-local-failure-not-added = 模型已下载，但无法添加。
backends-local-failure-start = 无法启动引擎。
backends-local-failure-exited-loading = 引擎在加载模型时停止了。
backends-local-failure-timeout = 引擎在 { $seconds } 秒后仍未就绪，因此已被停止。
backends-local-failure-exited = 引擎意外停止了。
backends-local-failure-unguarded = 引擎没有要求密钥就作出了回应，这台电脑上的其他账户本可以使用它，因此已被停止。
backends-local-failure-key = 引擎拒绝了启动时使用的密钥，因此已被停止。
backends-local-failure-stopped = 模型加载完成之前，引擎已被停止。

backends-load-refused-unsupported = 此版本的 Eidola 无法在这台设备上运行模型。
backends-load-refused-no-engine = 此版本的 Eidola 未附带引擎，因此无法在这台电脑上运行模型。
backends-load-refused-wrong-backend = { $backend } 不在这台电脑上运行模型。
backends-load-refused-backend-changed = 加载模型时 { $backend } 发生了更改。请重试。
backends-load-refused-model-changed = 检查文件时 { $model } 发生了更改。请重试。
backends-load-refused-unreadable = 无法读取模型文件 { $file }。
backends-load-refused-too-large = 此模型需要约 { $needed } 内存，超过了这台电脑上模型可用的 { $budget }。
backends-load-refused-no-room = 此模型需要约 { $needed } 内存，但已固定或正在使用的模型占用了约 { $held }。请在 设置 ▸ 后端 中取消固定或卸载一个模型。
backends-load-refused-no-port = 无法在这台电脑上为引擎分配端口。
backends-load-refused-key-file = 无法保存引擎的密钥，因此未启动引擎。
backends-load-refused-quitting = Eidola 正在退出，因此未加载模型。

## 检测

backends-local-detected = 在这台电脑上
backends-local-detected-lead = Ollama、LM Studio、Hugging Face 缓存、llama.cpp 或你的文件夹在这里保存的 GGUF 模型。模型添加后才会提供；添加时会读取整个文件以记录其哈希。
backends-local-find = 查找模型
backends-local-find-again = 再找一次
backends-local-find-name = 在这台电脑上查找模型
backends-local-looking = 正在查找…
backends-local-detected-none = 未找到 GGUF 模型。
backends-local-detect-failed = 无法查找模型：{ $error }
backends-local-add = 添加
backends-local-add-name = 添加 { $name }
backends-local-adding = 正在添加…
backends-local-added-as = 已添加为 { $model }
backends-local-source-download = 已下载
backends-local-source-store = Eidola 的模型文件夹
backends-local-source-ollama = Ollama
backends-local-source-lmstudio = LM Studio
backends-local-source-huggingface = Hugging Face 缓存
backends-local-source-llamacpp = llama.cpp 缓存
backends-local-source-folder = 你的文件夹
backends-local-source-file = 单个文件

## 文件夹

backends-local-folders = 文件夹
backends-local-folders-lead = 检测也会查找你在这里添加的文件夹。
backends-local-folder-path = 文件夹路径
backends-local-folder-add = 添加文件夹
backends-local-folder-add-name = 添加此文件夹
backends-local-folder-saving = 正在保存…
backends-local-folder-remove-name = 不再查找 { $path }

## 从 URL

backends-local-url-heading = 从 URL
backends-local-url-lead = 粘贴 .gguf 直链或 Hugging Face 文件页面。
backends-local-url-name = 模型 URL
backends-local-download = 下载
backends-local-download-name = 从该 URL 下载

## 添加的 Eidola 网关

backends-kind-gateway = Eidola 网关
backends-add-gateway-url-hint = 可选。留空即使用 Eidola 自己的地址。
backends-add-gateway-note = 其他一切（用于核对的度量值、硬件证书）都沿用此版本应用的设置，直到你在该网关自己的设置中更改。
backends-add-restore = 恢复 { $backend }
backends-gateway-subtitle = 一个 Eidola 网关，除非在下方另行设置，否则按此版本的度量值核对。它的模型以 <model>@{ $backend } 的形式指定。
backends-gateway-disabled = 此网关已关闭：不会向它发送任何内容，连恢复请求也不会发送，它的账户和钱包保持不变。重新启用后，仍在进行中的凭据会恢复。
backends-eidola-url-gateway = 此网关的地址。Eidola 自己的地址是 { $pin }。
backends-holding-account = 一个账户
backends-holding-credits = { $credits } 点额度
backends-holding-spending = { $count } 笔进行中的请求或待退回的额度
backends-holding-issuances = { $count } 笔仍在等待答复的额度购买
backends-holding-history = { $count } 个凭据的历史记录
backends-removal-checking = 正在检查此网关持有的内容…
backends-removal-name = 移除 { $name }
backends-removal-title = { $name } 持有移除后仍会保留的内容
backends-removal-body = 移除后，这些内容都会保留在这台电脑上。如果你再次添加名为 { $backend } 的后端，它会原样回来。
backends-removal-export = 保存账户的恢复文件
backends-removal-export-name = 将此网关的账户保存到恢复文件
backends-removal-saving = 正在保存…
backends-removal-saved = 已保存到 { $path }。请妥善保管：其中包含账户的密钥。
backends-removal-confirm = 移除并保留它们
backends-removal-confirm-name = 移除 { $name }，保留其账户和钱包
backends-removal-keep = 保留此网关
backends-removal-cancel-name = 保留 { $name }
backends-refused-held = { $backend } 现在持有 { $holdings }。打开它并再次选择“移除”，查看移除后会保留什么。
backends-refused-restorable = 一个已移除、名为 { $backend } 的后端仍持有 { $holdings }。恢复它即可找回这些内容，或者用其他名称添加这个后端。
backends-refused-disabled = { $backend } 已关闭，因此没有向它发送任何内容。在 设置 ▸ 后端 中启用它即可使用；它的账户和钱包会保留，启用后仍在进行中的凭据会恢复。
backends-models-failed = 无法列出 { $backend } 的模型：{ $reason }
backends-models-retry-name = 重试列出 { $backend } 的模型
