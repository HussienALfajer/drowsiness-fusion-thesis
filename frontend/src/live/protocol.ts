import type { Schemas } from "../api/client";

export type LiveMessage = Schemas["LiveMessage"];
export type LiveTick = Schemas["LiveTick"];
export type LiveCommand = Partial<Schemas["LiveCommand"]> & Pick<Schemas["LiveCommand"], "action">;
export type LiveReply = Schemas["LiveReply"];

/** 4 bytes big-endian length, that many bytes of JSON, then a JPEG. */
export function decode(data: ArrayBuffer): { message: LiveMessage; jpeg: Blob | null } {
  const length = new DataView(data).getUint32(0);
  const message = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, length))) as LiveMessage;
  const image =
    data.byteLength > 4 + length ? new Blob([new Uint8Array(data, 4 + length)], { type: "image/jpeg" }) : null;
  return { message, jpeg: image };
}
