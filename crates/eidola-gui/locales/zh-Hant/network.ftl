# 設定 ▸ 網路（src/network_settings.rs），以及請求如何到達網路的用語（src/network_copy.rs），繁體中文。

network-title = 網路
network-lead = Eidola 的請求如何到達網際網路。預設設定適用於 Eidola 服務（除非你在 Backends 裡為它單獨指定傳輸方式），也適用於檢查和下載更新。你自己新增的伺服器會被直接存取，除非你把它設為跟隨預設設定。裝置端模型及其下載一律直接連線。

network-default = 預設
network-default-name = 預設傳輸方式：{ $via }
network-name = { $transport ->
    [tor] Tor
    [socks5h] SOCKS 代理
   *[direct] 直接連線
}
network-route = { $route ->
    [tor] 經由 Tor
    [socks5h] 經由你的 SOCKS 代理
   *[direct] 直接
}
network-note-direct = 請求從這台電腦自己的位址發出。
network-note-tor = 請求經由 Tor 傳輸，Tor 會向 Eidola 和你存取的伺服器隱藏你的位址。只有本來就相關聯的請求（例如同一對話的各輪）才會共用一條線路。Tor 隱藏的是你在哪裡，而不是你何時傳送請求或請求有多大。如果 Tor 無法傳送某個請求，該請求就會失敗；它絕不會透過其他方式傳送。
network-note-socks = 請求經由下方的某個 SOCKS5 代理傳輸，通常是你的 VPN 服務商的代理。如果某個代理無法傳送請求，該請求就會失敗；它絕不會改用另一個代理重試，也不會直接傳送。

network-follows = 使用它的有
network-follows-default = { $backend } 跟隨預設設定，所以它的請求{ $how }傳送。
network-follows-own = { $backend } 有自己的設定：它的請求{ $how }傳送。
network-follows-updates = 檢查和下載更新跟隨預設設定，所以它們{ $how }進行。
network-follows-note = 在 Settings ▸ Backends 中為某個後端單獨指定傳輸方式。

network-tor = Tor
network-tor-status = { $kind ->
    [off] 目前沒有任何內容使用 Tor。
    [not-started] Tor 尚未執行。它會在第一個需要它的請求時啟動。
    [starting] Tor 正在啟動（{ $progress }%）。
    [ready] Tor 已連線。
    [failed] Tor 無法啟動。下一個需要它的請求會再試一次。
    [update-required] Tor 網路已不再支援這個版本的 Eidola。請更新 Eidola 以使用 Tor。
   *[loading] 正在檢查 Tor…
}
network-tor-blocked = { $reason ->
    [offline] Tor 沒有進展（{ $progress }%）：似乎沒有任何網際網路連線可用。它會繼續嘗試。
    [filtered] Tor 沒有進展（{ $progress }%）：這個網路似乎封鎖了與 Tor 的連線。它會繼續嘗試。
    [cant-reach] Tor 沒有進展（{ $progress }%）：無法存取 Tor 網路。它會繼續嘗試。
    [clock] Tor 沒有進展（{ $progress }%）：這台電腦的時鐘似乎不準，而 Tor 需要準確的時間。它會繼續嘗試。
    [directory] Tor 沒有進展（{ $progress }%）：無法取得 Tor 網路的目錄。它會繼續嘗試。
    [cache-in-use] Tor 沒有進展（{ $progress }%）：另一個使用此設定檔的 Eidola 占用著 Tor 的目錄。它會繼續嘗試。
   *[other] Tor 沒有進展（{ $progress }%）。它會繼續嘗試。
}
network-tor-start = 立即啟動
network-tor-start-name = 立即啟動 Tor
network-tor-try-again = 重試
network-tor-try-again-name = 再次嘗試啟動 Tor

network-error-tor = Tor 無法傳送這個請求：{ $why }。它沒有被傳送，無論經由 Tor 還是其他任何方式。
network-tor-why = { $kind ->
    [update-required] Tor 網路已不再支援這個版本的 Eidola，請更新 Eidola 以使用 Tor
    [not-started] Tor 無法啟動
    [starting] Tor 仍在啟動（{ $progress }%），請稍後再試
    [blocked] Tor 在這個網路上沒有進展
    [timed-out] 經由 Tor 的連線耗時過長
    [refused] 連線在 Tor 線路的出口處被拒絕
    [host-not-found] Tor 線路的出口找不到該伺服器
    [invalid-target] Tor 不會連線到那個位址
    [setup] 無法在這台電腦上設定 Tor
   *[network] 經由 Tor 的連線失敗
}
network-error-socks = SOCKS 代理無法傳送這個請求：{ $why }。它沒有被傳送，無論經由另一個代理還是其他任何方式。
network-socks-why = { $kind ->
    [empty] 代理池中沒有代理，請在 Settings ▸ Network 中新增一個
    [unreachable] 無法存取 { $proxy }；如果它是你的 VPN 的代理，請確認 VPN 已連線
    [auth] { $proxy } 拒絕了使用者名稱和密碼
    [refused] { $proxy } 拒絕了連線（回覆 { $code }）
    [timed-out] 經由代理的連線耗時過長
    [protocol] { $proxy } 的回覆不是 SOCKS5 代理的回覆
   *[invalid-target] 伺服器的名稱對 SOCKS 代理來說太長了
}
network-error-unsupported = 這個版本的 Eidola 無法{ $how }傳送請求。
network-error-target = { $refusal ->
    [not-https] 只有位址以 https:// 開頭的伺服器，請求才能{ $how }傳送過去。否則，傳送請求的一方可能讀到你的提示詞和該伺服器的金鑰。
    [local-host] 請求無法{ $how }傳送到這個伺服器：它在這台電腦或你的區域網路上，只能直接存取。
   *[no-url] 請求無法{ $how }傳送到這個伺服器：它沒有有效的位址。
}
network-error-setup = 無法在這台電腦上設定 Tor — { $reason }

network-socks = SOCKS 代理
network-socks-note = 一組 SOCKS5 代理，通常來自你的 VPN 服務商：Mullvad 和 IVPN 在它們的每台伺服器上都執行一個代理，只有在你連線時才能存取。每類請求會被分配代理池中的一個代理，請求會分散到它們的各個出口。Mullvad 的清單可以幫你填充代理池。IVPN 不公布其代理清單，所以請手動輸入其伺服器的代理（socks5.<伺服器>.wg.ivpn.net:1080）。
network-socks-vpn-note = VPN 關閉時無法存取它的代理，所以請求會失敗，而不是從你自己的位址發出。這能防止你忘記連線 VPN。它不會核實是誰在代理的位址上應答：你區域網路上冒充代理的裝置會傳送你的請求，並看到它們前往哪裡。
network-socks-empty = 沒有手動輸入的代理。
network-socks-empty-warning = 已選擇 SOCKS 代理，但代理池是空的：在你新增代理之前，所有使用它們的請求都會失敗。
network-socks-row = { $proxy } · { $credentials ->
    [set] 使用者名稱 { $username }
   *[none] 無使用者名稱
}
network-socks-remove = 移除
network-socks-remove-name = 移除代理 { $proxy }
network-socks-add-heading = 新增代理
network-socks-add-address = 主機:連接埠
network-socks-add-address-name = 代理的位址，格式為 主機:連接埠
network-socks-add-username = 使用者名稱（選填）
network-socks-add-password = 密碼（選填）
network-socks-add = 新增
network-socks-add-name = 將這個代理新增到代理池

network-mullvad = Mullvad 的清單
network-mullvad-use-name = 用 Mullvad 的伺服器清單填充代理池
network-mullvad-note = 無論預設設定是什麼，Eidola 都直接從 Mullvad 取得其伺服器清單，並新增每台伺服器的代理，但不包括你正在連線的那台。代理池在使用期間，它大約每天重新取得一次清單。
network-mullvad-count = { $count ->
   *[other] 來自 Mullvad 清單的 { $count } 個代理。
}
network-mullvad-countries = 國家
network-mullvad-countries-name = 要使用其 Mullvad 代理的國家，以兩個字母的代碼表示
network-mullvad-countries-placeholder = 例如 se, nl — 留空表示所有國家
network-mullvad-countries-apply = 套用
network-mullvad-countries-apply-name = 使用這些國家的 Mullvad 代理
network-mullvad-fetched = { $unit ->
    [never] 尚未取得。
    [now] 剛剛取得。
    [minutes] { $count } 分鐘前取得。
    [hours] { $count } 小時前取得。
   *[days] { $count } 天前取得。
}
network-mullvad-refresh = 重新取得
network-mullvad-refresh-name = 重新取得 Mullvad 的伺服器清單
network-mullvad-refreshing = 正在取得…

network-error-not-an-address = { $value } 不是代理位址。請按 主機:連接埠 的格式填寫。
network-error-half-credentials = 請同時填寫使用者名稱和密碼，或者都不填。
network-error-credential-too-long = 使用者名稱或密碼最多 255 個位元組。
network-error-not-a-country = { $value } 不是兩個字母的國家代碼。

network-backend-row = 網路
network-backend-follow = 使用預設設定（{ $via }）
network-backend-follow-name = 為 { $backend } 使用預設傳輸方式，目前為 { $via }
network-backend-choice-name = { $how }存取 { $backend }
network-backend-resolves = 傳往 { $backend } 的請求{ $how }傳送。

network-loading = 載入中…
network-failed = 無法讀取網路設定。
network-pool-failed = 無法讀取 SOCKS 代理池。
network-follows-failed = 無法讀取哪些後端在使用它。
network-tor-failed = 無法讀取 Tor 的狀態。
network-retry = 重試
network-stale = 無法重新整理 — 顯示的是上次的結果。

network-error-about = { $subject }：{ $message }
network-error-dismiss-name = 關閉關於「{ $subject }」的訊息
