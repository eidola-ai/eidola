app-starting = 正在打开…
app-start-failed = Eidola 无法打开此设备上的数据。
app-start-failed-detail = { $reason }

nav-back = 返回
nav-copy = 复制
nav-copy-label = 复制{ $label }
app-confirm-failed = 包裹本应用的外壳没有确认这个版本，因此你现在所做的一切都不会保留。{ $reason }
nav-copied = 已复制
nav-labelled = { $label }：{ $value }
nav-unavailable = 目前不可用
shell-refused =
    { $kind ->
        [io] 外壳无法读取或写入其文件。
        [not-found] 外壳找不到所请求的内容。
        [unknown] 外壳不支持此操作。
       *[other] 外壳拒绝了请求。
    }
shell-unreachable = 包裹本应用的外壳没有响应。
shell-unreadable = 外壳给出了本应用无法读取的响应。
shell-contract = 本应用需要更新的外壳：当前外壳使用契约版本 { $contract }，而本应用需要版本 { $needed } 或更高。
