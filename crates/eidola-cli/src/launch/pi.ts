// Written by `eidola launch pi`, which replaces any change made here.
//
// Adds the model a session was launched on, as the launcher describes it in
// EIDOLA_LAUNCH_PI. The key is not in that: pi reads EIDOLA_PROXY_KEY itself.
export default function (pi: any) {
  const { provider, config } = JSON.parse(process.env.EIDOLA_LAUNCH_PI ?? "{}");
  if (!provider) throw new Error("start this session with `eidola launch pi`");
  pi.registerProvider(provider, config);
}
