# capture_proto v1 golden fixtures

Frames written by the Go encoder (`sensor/internal/proto`) and the spec they pin: [docs/design/capture-proto.md](../../../docs/design/capture-proto.md), "Golden fixtures".

- `<name>.bin` holds one frame: the 8-byte header plus the body. `<name>.json` holds its JSON rendering, one line.
- `mixed.bin` is a whole capture-to-agent stream, and `mixed.jsonl` has one line per frame.
- A decoder in any language must decode each `.bin` into a value equal to its parsed `.json` line: same keys and values, in the same key order. It must also re-encode each record to identical bytes. Compare parsed JSON, not text: Go escapes `<`, `>` and `&` as `\u003c` and so on.
- Regenerate them with `sensor/scripts/toolchain.sh go test ./internal/proto -update`, only together with a protocol change.
