# 设置 ▸ 网络（src/network_settings.rs），以及请求如何到达网络的用语（src/network_copy.rs），简体中文。

network-title = 网络
network-lead = Eidola 的请求如何到达互联网。默认设置适用于 Eidola 服务（除非你在 Backends 里为它单独指定传输方式），也适用于检查和下载更新。你自己添加的服务器会被直接访问，除非你把它设为跟随默认设置。设备端模型及其下载始终直接连接。

network-default = 默认
network-default-name = 默认传输方式：{ $via }
network-name = { $transport ->
    [tor] Tor
    [socks5h] SOCKS 代理
   *[direct] 直接连接
}
network-route = { $route ->
    [tor] 经由 Tor
    [socks5h] 经由你的 SOCKS 代理
   *[direct] 直接
}
network-note-direct = 请求从这台电脑自己的地址发出。
network-note-tor = 请求经由 Tor 传输，Tor 会向 Eidola 和你访问的服务器隐藏你的地址。只有本来就相关联的请求（例如同一对话的各轮）才会共用一条线路。Tor 隐藏的是你在哪里，而不是你何时发送请求或请求有多大。如果 Tor 无法传送某个请求，该请求就会失败；它绝不会通过其他方式发送。
network-note-socks = 请求经由下方的某个 SOCKS5 代理传输，通常是你的 VPN 服务商的代理。如果某个代理无法传送请求，该请求就会失败；它绝不会改用另一个代理重试，也不会直接发送。

network-follows = 使用它的有
network-follows-default = { $backend } 跟随默认设置，所以它的请求{ $how }发送。
network-follows-own = { $backend } 有自己的设置：它的请求{ $how }发送。
network-follows-updates = 检查和下载更新跟随默认设置，所以它们{ $how }进行。
network-follows-note = 在 Settings ▸ Backends 中为某个后端单独指定传输方式。

network-tor = Tor
network-tor-status = { $kind ->
    [off] 目前没有任何内容使用 Tor。
    [not-started] Tor 尚未运行。它会在第一个需要它的请求时启动。
    [starting] Tor 正在启动（{ $progress }%）。
    [ready] Tor 已连接。
    [failed] Tor 无法启动。下一个需要它的请求会再试一次。
    [update-required] Tor 网络已不再支持这个版本的 Eidola。请更新 Eidola 以使用 Tor。
   *[loading] 正在检查 Tor…
}
network-tor-blocked = { $reason ->
    [offline] Tor 没有进展（{ $progress }%）：似乎没有任何互联网连接可用。它会继续尝试。
    [filtered] Tor 没有进展（{ $progress }%）：这个网络似乎屏蔽了与 Tor 的连接。它会继续尝试。
    [cant-reach] Tor 没有进展（{ $progress }%）：无法访问 Tor 网络。它会继续尝试。
    [clock] Tor 没有进展（{ $progress }%）：这台电脑的时钟似乎不准，而 Tor 需要准确的时间。它会继续尝试。
    [directory] Tor 没有进展（{ $progress }%）：无法获取 Tor 网络的目录。它会继续尝试。
    [cache-in-use] Tor 没有进展（{ $progress }%）：另一个使用此配置文件的 Eidola 占用着 Tor 的目录。它会继续尝试。
   *[other] Tor 没有进展（{ $progress }%）。它会继续尝试。
}
network-tor-start = 立即启动
network-tor-start-name = 立即启动 Tor
network-tor-try-again = 重试
network-tor-try-again-name = 再次尝试启动 Tor

network-error-tor = Tor 无法传送这个请求：{ $why }。它没有被发送，无论经由 Tor 还是其他任何方式。
network-tor-why = { $kind ->
    [update-required] Tor 网络已不再支持这个版本的 Eidola，请更新 Eidola 以使用 Tor
    [not-started] Tor 无法启动
    [starting] Tor 仍在启动（{ $progress }%），请稍后再试
    [blocked] Tor 在这个网络上没有进展
    [timed-out] 经由 Tor 的连接耗时过长
    [refused] 连接在 Tor 线路的出口处被拒绝
    [host-not-found] Tor 线路的出口找不到该服务器
    [invalid-target] Tor 不会连接到那个地址
    [setup] 无法在这台电脑上设置 Tor
   *[network] 经由 Tor 的连接失败
}
network-error-socks = SOCKS 代理无法传送这个请求：{ $why }。它没有被发送，无论经由另一个代理还是其他任何方式。
network-socks-why = { $kind ->
    [empty] 代理池中没有代理，请在 Settings ▸ Network 中添加一个
    [unreachable] 无法访问 { $proxy }；如果它是你的 VPN 的代理，请确认 VPN 已连接
    [auth] { $proxy } 拒绝了用户名和密码
    [refused] { $proxy } 拒绝了连接（回复 { $code }）
    [timed-out] 经由代理的连接耗时过长
    [protocol] { $proxy } 的回复不是 SOCKS5 代理的回复
   *[invalid-target] 服务器的名称对 SOCKS 代理来说太长了
}
network-error-unsupported = 这个版本的 Eidola 无法{ $how }发送请求。
network-error-target = { $refusal ->
    [not-https] 只有地址以 https:// 开头的服务器，请求才能{ $how }发送过去。否则，传送请求的一方可能读到你的提示词和该服务器的密钥。
    [local-host] 请求无法{ $how }发送到这个服务器：它在这台电脑或你的本地网络上，只能直接访问。
   *[no-url] 请求无法{ $how }发送到这个服务器：它没有有效的地址。
}
network-error-setup = 无法在这台电脑上设置 Tor — { $reason }

network-socks = SOCKS 代理
network-socks-note = 一组 SOCKS5 代理，通常来自你的 VPN 服务商：Mullvad 和 IVPN 在它们的每台服务器上都运行一个代理，只有在你连接时才能访问。每类请求会被分配代理池中的一个代理，请求会分散到它们的各个出口。Mullvad 的列表可以帮你填充代理池。IVPN 不公布其代理列表，所以请手动输入其服务器的代理（socks5.<服务器>.wg.ivpn.net:1080）。
network-socks-vpn-note = VPN 关闭时无法访问它的代理，所以请求会失败，而不是从你自己的地址发出。这能防止你忘记连接 VPN。它不会核实是谁在代理的地址上应答：你本地网络上冒充代理的设备会传送你的请求，并看到它们去往哪里。
network-socks-empty = 没有手动输入的代理。
network-socks-empty-warning = 已选择 SOCKS 代理，但代理池是空的：在你添加代理之前，所有使用它们的请求都会失败。
network-socks-row = { $proxy } · { $credentials ->
    [set] 用户名 { $username }
   *[none] 无用户名
}
network-socks-remove = 移除
network-socks-remove-name = 移除代理 { $proxy }
network-socks-add-heading = 添加代理
network-socks-add-address = 主机:端口
network-socks-add-address-name = 代理的地址，格式为 主机:端口
network-socks-add-username = 用户名（可选）
network-socks-add-password = 密码（可选）
network-socks-add = 添加
network-socks-add-name = 将这个代理添加到代理池

network-mullvad = Mullvad 的列表
network-mullvad-use-name = 用 Mullvad 的服务器列表填充代理池
network-mullvad-note = 无论默认设置是什么，Eidola 都直接从 Mullvad 获取其服务器列表，并添加每台服务器的代理，但不包括你正在连接的那台。代理池在使用期间，它大约每天重新获取一次列表。
network-mullvad-count = { $count ->
   *[other] 来自 Mullvad 列表的 { $count } 个代理。
}
network-mullvad-countries = 国家
network-mullvad-countries-name = 要使用其 Mullvad 代理的国家，以两个字母的代码表示
network-mullvad-countries-placeholder = 例如 se, nl — 留空表示所有国家
network-mullvad-countries-apply = 应用
network-mullvad-countries-apply-name = 使用这些国家的 Mullvad 代理
network-mullvad-fetched = { $unit ->
    [never] 尚未获取。
    [now] 刚刚获取。
    [minutes] { $count } 分钟前获取。
    [hours] { $count } 小时前获取。
   *[days] { $count } 天前获取。
}
network-mullvad-refresh = 重新获取
network-mullvad-refresh-name = 重新获取 Mullvad 的服务器列表
network-mullvad-refreshing = 正在获取…

network-error-not-an-address = { $value } 不是代理地址。请按 主机:端口 的格式填写。
network-error-half-credentials = 请同时填写用户名和密码，或者都不填。
network-error-credential-too-long = 用户名或密码最多 255 个字节。
network-error-not-a-country = { $value } 不是两个字母的国家代码。

network-backend-row = 网络
network-backend-follow = 使用默认设置（{ $via }）
network-backend-follow-name = 为 { $backend } 使用默认传输方式，当前为 { $via }
network-backend-choice-name = { $how }访问 { $backend }
network-backend-resolves = 发往 { $backend } 的请求{ $how }发送。

network-loading = 加载中…
network-failed = 无法读取网络设置。
network-pool-failed = 无法读取 SOCKS 代理池。
network-follows-failed = 无法读取哪些后端在使用它。
network-tor-failed = 无法读取 Tor 的状态。
network-retry = 重试
network-stale = 无法刷新 — 显示的是上次的结果。

network-error-about = { $subject }：{ $message }
network-error-dismiss-name = 关闭关于“{ $subject }”的消息
