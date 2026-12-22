# Choosing which Eidola gateway's account or wallet a pane shows
# (src/gateway_switch.rs), drawn only while more than one gateway is enabled.

# Stands beside the choices, and names the group of them to a screen reader.
gateway-switcher-label = Gateway
# A choice's accessible name. $name is the gateway's own name.
gateway-switcher-account-name = Show the account on { $name }
gateway-switcher-wallet-name = Show the wallet of { $name }
# An added gateway with no account. $name is its name, $backend the name the
# command line knows it by; leave the commands as they are.
gateway-no-account = No account on { $name } yet. Create one with `eidola account create --backend { $backend }`, or link one with `eidola account configure --backend { $backend }`.
