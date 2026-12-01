# Shared GUI

The space view and observable stores follow the [GUI instructions](../eidola-gui/AGENTS.md) and [state ownership doctrine](../eidola-gui/STATE.md). Read both before changing them. For wasm behavior, also read the [mobile instructions](../eidola-mobile/AGENTS.md). These remain one implementation shared by both hosts; navigation and platform services enter through `host.rs` and `bridge.rs`.
