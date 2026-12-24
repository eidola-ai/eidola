# 应用核心每种失败的说明（src/error_copy.rs），简体中文。

error-with-detail = { $message }详情：“{ $reason }”
error-about = { $subject }：{ $message }

error-not-configured = 缺少所需的内容，或尚未设置。
error-driven-conversation = 此对话会自行安排回合，因此这里不接受同时要求回复的消息。
error-wrong-post-kind = 无法对这条消息执行该操作。
error-network = 网络请求失败。
error-attestation = 证明验证失败。
error-attestation-untrusted = 证明验证失败：服务器的飞地度量值不在你的 trusted_measurements 列表中。此客户端不信任正在运行的服务器版本。
error-attestation-certificate = 证明验证失败：TLS 证书与经过证明的飞地不符。
error-no-transport = 此版本的 Eidola 无法访问网络。
error-server = 服务器返回了错误（HTTP { $code }）。
error-credential = 钱包中的一个凭据出现了问题。
error-no-account = 还没有账户——创建一个即可开始对话。
error-insufficient-balance = 额度不足，无法发送。请充值后继续。
error-provisioning-timeout = 所需的额度没有及时就绪，因为之前的请求或兑换尚未完成。请过几分钟再试。
error-not-a-participant = 该消息所属的对话并没有这位参与者。
error-database = 本地数据库报告了错误。
error-database-in-use = 另一个 Eidola 已打开本地数据库，因此当前这个无法使用它。
error-config = 某项设置或某个值存在问题。
error-account-not-saved = 账户 { $name } 已创建，但此配置文件无法保存它。
error-backend-held = { $backend } 仍持有账户或额度，因此没有移除。
error-backend-restorable = 一个已移除、名为 { $backend } 的后端仍持有账户或额度。请恢复它，或者用其他名称添加这个后端。
error-model-notice-stale = 关于该模型的提示已不再适用，因此没有做任何更改。
error-internal = Eidola 内部出现了问题。
error-local-model = 设备端模型出现了问题。
error-update = 更新出现了问题。
error-update-check-unreachable = 获取最新版本的请求失败。
error-update-check-silent = 服务器在 { $seconds } 秒内没有发送任何数据。
error-update-check-status = 服务器返回了 HTTP { $code }。
error-update-check-unreadable = 无法将服务器的回应读作一个版本。
error-update-check-tor-setup = 无法在这台电脑上设置 Tor。
error-update-check-no-proxies = 代理池中没有代理，请在 设置 ▸ 网络 中添加一个。
error-update-check-setup = Eidola 未能做好检查的准备。
error-tool-loop = 模型的工具请求未能完成，因此没有最终回答。

error-request-refused = { $kind ->
    [invalid] 请求中含有无效的值，因此没有发送。
    [too-large] 请求过大，因此没有发送。
   *[unsupported] 请求要求了不受支持的内容，因此没有发送。
}

error-delegation = { $kind ->
    [empty-brief] 委派的对话需要一段工作说明。
    [unknown-parent] 作为委派来源的对话不存在。
    [parent-archived] 此对话已归档，因此无法从中委派工作。
    [spawner] { $name } 不是参与此对话的共享助理，因此不能自行开启对话。
    [too-deep] 委派层级过深：第 { $count } 层，上限为 { $limit }。
    [too-many-open] 该助理开启的委派对话过多：{ $count } 个，上限为 { $limit }。
    [too-many-agents] 一个委派对话容纳不下这么多参与者：{ $count } 位，上限为 { $limit }。
    [no-model] { $name } 没有自己的模型，因此在委派的对话中永远不会回答。
    [capability] 此对话没有 { $name }，因此无法把它交给委派的对话。
    [not-eligible] { $name } 不是可以受邀加入其他对话的共享助理。
    [has-left] { $name } 已不再参与此对话，因此无法受邀加入从中开启的对话。
    [anchor] 作为委派来源的消息不是此对话当前显示的消息，因此结果无处回报。
    [nothing-to-report-to] 此对话中没有可以回复的内容，因此委派的工作永远无法回报。
   *[other] 委派的对话没有开启。
}

error-space-create = 无法创建空间。{ $message }
error-space-rename = 无法重命名此空间。{ $message }
error-space-archive = 无法归档此空间。{ $message }
error-space-already-archived = 无法归档此空间——它已不在你的资料库中。

error-space-discarded = 此对话是空的，也从未使用过，因此在最后一个窗口关闭时已被丢弃。

error-record-no-attestation = “记录”中没有证明 { $hash }。
error-record-no-request = “记录”中没有请求 { $name }。
