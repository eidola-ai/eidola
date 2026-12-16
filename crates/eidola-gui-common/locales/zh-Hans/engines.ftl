# 设置 ▸ Backends — 直连引擎：你自己的 Eidola 推理节点，本应用凭其令牌直接连接。

engines-kind = Eidola 引擎
engines-add-lead = 你自己的 Eidola 推理节点，直接连接：没有网关，没有账户，不计费。
engines-add-url-hint = 必填：你的节点提供服务的地址。
engines-add-token = 令牌
engines-add-token-hint = 你的节点启动时使用的令牌。可以先留空，稍后在该引擎自己的设置里填写。它不会再次显示。
engines-add-note = 其余的一切（用来核对它的度量值、硬件证书）都沿用此版本应用的设置，直到你在该引擎自己的设置里更改。
engines-token-refused-shape = 这不是 Eidola 节点启动时使用的令牌：令牌由 16 到 1024 个可见 ASCII 字符组成，不含逗号。未保存任何内容。
engines-attention-no-token = 未设置令牌
engines-named = { $name }（你的引擎）

engines-subtitle = 你自己的 Eidola 推理节点，直接连接：没有网关，没有账户，不计费。它的模型写作 <model>@{ $backend }。
engines-disabled = 此引擎已关闭：不会向它发送任何内容。
engines-loading = 正在加载此引擎的设置…
engines-url = 地址
engines-url-status = 你的节点的地址。每次连接都会先核对它的证明。
engines-url-change-name = 更改引擎的地址

engines-token = 令牌
engines-token-set = 已设置。它从不显示，移除引擎时会一并忘记。
engines-token-unset = 未设置：设置之前不会向引擎发送任何内容。
engines-token-set-verb = 设置…
engines-token-replace = 替换…
engines-token-set-name = 设置引擎的令牌
engines-token-replace-name = 替换引擎的令牌
engines-token-clear = 清除
engines-token-clear-name = 忘记引擎的令牌
engines-token-field = 引擎的令牌
engines-token-save-name = 保存令牌
engines-token-cancel-name = 取消设置令牌

engines-model = 模型
engines-model-unchecked = 尚未检查。“检查”会询问引擎提供哪个模型；你不点它，就不会询问任何内容。
engines-model-checking = 正在询问引擎…
engines-model-found = { $name } · 权重 { $hash }
engines-model-check = 检查
engines-model-check-again = 再次检查
engines-model-try-again = 重试
engines-model-check-name = 询问 { $backend } 提供哪个模型

engines-refused = { $refusal ->
        [disabled] 引擎已关闭，因此没有询问任何内容。请开启它，然后再次检查。
        [no-token] 未设置令牌，因此没有询问任何内容。请设置令牌，然后再次检查。
        [info-unreadable] 引擎没有说明它提供哪个模型。
        [unknown-weights] 引擎提供的权重（{ $hash }）此版本应用不认识，因此不会向它发送任何内容。
        [unverified] 引擎提供模型的方式不同于经过验证的部署，因此不会向它发送任何内容。
        [unbound-pin] 引擎的证明匹配的度量值并不属于它所提供的权重（{ $hash }），因此不会向它发送任何内容。
        [wrong-token] 引擎没有接受该令牌。请替换它，然后再次检查。
        [weights-mismatch] 引擎提供的权重与它描述的不同。如果再次检查仍是同样的结果，说明节点配置有误。
        [no-model] 引擎不提供它所描述的模型。
        [overloaded] 引擎正忙于处理其他请求。
        [failed] 引擎的回答中途失败（{ $error }）。
        [unresponsive] 引擎没有及时回应。
        [unreachable] 无法连接到引擎：{ $error }
        [attestation] 引擎的证明与用来核对它的度量值不符，因此没有发送任何内容：{ $error }
       *[other] { $error }
    }

engines-pins = 受信任的度量值
engines-pins-build = { $count ->
       *[other] { $count } 个度量值，内置于此版本应用。
    }
engines-pins-override = { $count ->
       *[other] { $count } 个你自己的度量值，取代此版本内置的。
    }
engines-pin-for = 用于 { $name }（{ $hash }）
engines-pin-any = 用于此版本认识的任何模型
engines-pin-gpus = { $gpus ->
        [0] 无 GPU
       *[other] { $gpus } 个 GPU
    }
engines-pin-not-trusted = 此版本内置 — 未受信任
engines-pin-copy-name = 复制 { $summary } 的完整 pin
engines-pin-untrust-name = 取消信任度量值 { $summary }
engines-pin-trust-name = 信任此版本的度量值 { $summary }
engines-pins-revert = 恢复为此版本内置的
engines-pins-revert-name = 让引擎恢复使用此版本的度量值
engines-pins-trust-new = 信任一个度量值…
engines-pins-trust-new-name = 为此引擎信任一个你自己的度量值
engines-pins-add-name = 要信任的度量值，以完整的 pin 表示
engines-pins-add-hint = 以 JSON 粘贴完整的 pin：它的启动身份、机器策略以及它所证明的 GPU。它提供的模型仍必须是此版本应用认识的。
engines-pins-add-submit-name = 信任此度量值
engines-pins-add-cancel-name = 取消信任度量值
engines-pins-refused = 该 pin 被拒绝：{ $error }
engines-warning-name = { $summary } 此引擎不再按此版本应用内置的度量值核对。
engines-warning-body = 此引擎不再按此版本应用内置的度量值核对：由你为该部署担保，并且会接受它提供的、此版本认识的任何模型。除非你确切知道为何这样设置，否则请恢复。

space-error-engine = { $refusal ->
        [disabled] { $backend } 已关闭，因此没有向它发送任何内容。请在 Settings ▸ Backends ▸ { $backend } 中开启。
        [no-token] { $backend } 未设置令牌，因此没有发送任何内容。请在 Settings ▸ Backends ▸ { $backend } 中设置。
        [info-unreadable] { $backend } 没有说明它提供哪个模型，因此没有发送任何内容。请在 Settings ▸ Backends ▸ { $backend } 中检查。
        [unknown-weights] { $backend } 提供的权重（{ $hash }）此版本应用不认识，因此没有发送任何内容。
        [unverified] { $backend } 提供模型的方式不同于经过验证的部署，因此没有发送任何内容。
        [unbound-pin] { $backend } 的证明匹配的度量值并不属于它所提供的权重（{ $hash }），因此没有发送任何内容。
        [wrong-token] { $backend } 没有接受它的令牌，因此没有得到回答。请在 Settings ▸ Backends ▸ { $backend } 中替换。
        [weights-mismatch] { $backend } 提供的权重与它描述的不同，因此没有得到回答。请在 Settings ▸ Backends ▸ { $backend } 中再次检查。
        [no-model] { $backend } 不提供所请求的模型，因此没有得到回答。请在 Settings ▸ Backends ▸ { $backend } 中再次检查。
        [overloaded] { $backend } 正忙于处理其他请求，因此没有得到回答。请稍后再试。
        [failed] { $backend } 的回答中途失败（{ $error }），因此没有保留。请重试。
        [unresponsive] { $backend } 没有及时回应，因此它的回答没有保留。请重试，或检查它是否在运行。
       *[other] { $backend } 拒绝了请求：{ $error }
    }
