
# Every verified intermediate release is listed, oldest first.
updates-skipped-versions = 已验证并跳过的版本：{ $versions }
updates-checkpoint = 请先安装此版本，再继续更新到较新的版本。

updates-check = 立即检查
updates-check-running = 正在检查…
updates-this-build = 此版本
updates-checking = 正在检查更新…
updates-checking-note = 正在连接版本发布源。
updates-none-yet = 尚未完成过更新检查。
updates-up-to-date = Eidola 已是最新版本。
updates-latest-release = 最新发布版本：v{ $version }
updates-latest-none = 尚无任何版本被标记为最新版本。
updates-last-checked = { $unit ->
   *[now] 上次检查：刚刚
    [minutes] 上次检查：{ $count } 分钟前
    [hours] 上次检查：{ $count } 小时前
    [days] 上次检查：{ $count } 天前
}
updates-check-failed = 无法检查更新（离线？）。
updates-last-attempt = { $unit ->
   *[now] 上次尝试：刚刚
    [minutes] 上次尝试：{ $count } 分钟前
    [hours] 上次尝试：{ $count } 小时前
    [days] 上次尝试：{ $count } 天前
}
updates-reported = “{ $detail }”

updates-available = Eidola v{ $version } 可供安装
updates-accepted = 你在查看警告后接受了此版本的变更。
updates-install = 安装并重新启动
updates-downloading = 正在下载…
updates-restart = 重新启动以更新
updates-installing = 正在安装…
updates-restarting = 正在重新启动…
updates-try-again = 重试
updates-view-release = 查看此版本…
updates-verified = 已验证 · { $summary }

updates-failed-nothing-offered = 更新未安装：上次检查没有提供已验证的更新。请重新检查更新。
updates-failed-offer-changed = 更新未安装：现在找到的版本（{ $found }）不是上次检查提供的版本（{ $offered }）。请重新检查更新。
updates-failed-unreachable = 更新未安装：无法获取该版本。
updates-failed-rejected = 更新未安装：无法验证该版本。
updates-failed-download = 更新未安装：无法下载。
updates-failed-unsound = 更新未安装：下载的内容未通过检查。
updates-failed-storage = 更新未安装：无法写入这台电脑。
updates-failed-declined = 更新未安装：安装需要管理员密码，但没有提供。
updates-failed-no-authorizer = 更新未安装：安装软件包需要管理员权限，而用于请求授权的 `pkexec` 不可用。
updates-failed-command = 如需自行安装，请运行：{ $command }
updates-failed-not-writable = 更新未安装：此用户无法写入 { $directory }。请下载 { $url } 并手动替换该文件。
updates-failed-not-replaced = 更新未安装：无法用它替换当前版本。
updates-failed-tor-setup = 更新未安装：无法在这台电脑上设置 Tor。
updates-failed-no-proxies = 更新未安装：代理池中没有代理，请在 设置 ▸ 网络 中添加一个。
updates-failed-setup = 更新未安装：Eidola 未能做好获取更新的准备。
updates-failed-missing = 更新未安装：Eidola 已不在 { $path }。
updates-failed-wrong-platform = 更新未安装：它仅适用于 macOS。
updates-failed-interrupted = 更新在给出结果之前被中断。请重新检查更新。
updates-failed-restart = 更新已安装，但 Eidola 无法重新启动来运行它。
updates-failed-other = 更新未安装。

updates-refused-translocated = 由于 Eidola 是在下载位置直接打开的，macOS 正在从临时位置运行它。请将它移到“应用程序”并重新打开，然后再更新。
updates-refused-nix = 此 Eidola 是用 Nix 安装的。请通过安装它的 Nix 配置文件来更新。
updates-refused-mobile = 移动应用通过自身的外壳更新，而不是通过此安装程序。
updates-refused-unmanaged = 此 Eidola 是开发版本或解压的归档文件，更新程序不会替换它。请下载发布版本并安装。
updates-refused-architecture = 没有为此架构（{ $arch }）发布版本。
updates-refused-unpublished = 版本 { $version } 没有为这种安装方式发布任何内容。请从发布页面手动安装。
updates-refused-other = 此安装无法自行更新。

updates-warning = 安全警告
updates-unverifiable = 无法验证被标记为最新的版本（v{ $version }）。
updates-unverifiable-consequence = Eidola 已阻止此更新。该版本可能不安全。在采取进一步操作之前，请查看验证详情。
updates-insufficient = 已阻止自行更新到 Eidola v{ $version }。{ $summary }
updates-insufficient-consequence = 签名已通过验证。确认全部必需声明的人数不足。Eidola 无法安装此版本。
updates-diagnostic = 验证失败
updates-review-version = Eidola v{ $version } 需要审查
updates-review-note = 签名已通过验证。在允许此更新之前，请审查差异。安装需要另行操作。
updates-difference-expected = 预期    { $value }
updates-difference-attested = 证明    { $value }
updates-difference-absent = 无
updates-treat-as-update = 视为更新

updates-summary = { $count } 份完整证明 · 需要 { $required } 份
updates-omissions = 有证明人未确认某项声明
updates-omission = { $name } 未确认 { $claim }
updates-signed-note = 已签名的说明
updates-no-note = 未提供说明。
updates-attestations = 证明详情
updates-signing-key = 签名密钥 SHA-256
updates-claim-affirmed = ✓ { $name } · 已证明
updates-claim-unaffirmed = ✕ { $name } · 未确认
updates-no-attestation = 此版本中没有 { $name } 的证明
updates-no-attestation-key = 此版本中没有以下密钥的证明
updates-notes = 版本说明
updates-authorization = 版本授权
updates-statement-sha256 = 已签名的版本声明 SHA-256
updates-authorizing-key = 授权密钥 SHA-256
updates-ci = GitHub Actions 签名
updates-manifest-signer = 清单签名者
updates-issuer = 颁发者
updates-source-commit = 经认证的源代码提交
updates-runner = 签名运行器
updates-manifest-sha256 = 构件清单 SHA-256
updates-run = 签名运行记录
updates-code = 代码变更
updates-installed-commit = 已安装的提交
updates-offered-commit = 提供的提交
updates-compare = 比较提交
updates-source = 查看源代码
updates-installed-guarantees = 已安装版本的保证
updates-offered-guarantees = 所提供版本的保证
updates-privacy = 隐私保证
updates-privacy-changed = 隐私保证 · 文本已更改
updates-privacy-unchanged = 隐私保证 · 未更改
updates-installed-document = 已安装文档 SHA-256
updates-offered-document = 所提供文档 SHA-256
updates-detail = 详情

updates-progress-downloading = 正在下载 Eidola v{ $version }。
updates-progress-ready = Eidola v{ $version } 已下载。重新启动即可安装。
updates-progress-installing = 正在安装 Eidola v{ $version }。
updates-progress-installed = Eidola v{ $version } 已安装。Eidola 正在重新启动。
