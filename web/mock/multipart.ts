// A small multipart/form-data parser for the mock server (binary safe).

import type { IncomingMessage } from "node:http";

export interface Part {
  name: string;
  filename: string | null;
  type: string | null;
  data: Buffer;
}

export function readRaw(req: IncomingMessage): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => resolve(Buffer.concat(chunks)));
    req.on("error", reject);
  });
}

export function parseMultipart(body: Buffer, contentType: string): Part[] | null {
  const m = /boundary=(?:"([^"]+)"|([^;]+))/i.exec(contentType);
  const boundary = m?.[1] ?? m?.[2];
  if (!boundary) return null;
  const delim = Buffer.from(`--${boundary}`);
  const parts: Part[] = [];
  let pos = body.indexOf(delim);
  if (pos < 0) return null;
  for (;;) {
    pos += delim.length;
    if (body.subarray(pos, pos + 2).toString() === "--") break; // closing delimiter
    pos += 2; // CRLF
    const headEnd = body.indexOf("\r\n\r\n", pos);
    if (headEnd < 0) return null;
    const head = body.subarray(pos, headEnd).toString("utf8");
    const next = body.indexOf(delim, headEnd + 4);
    if (next < 0) return null;
    const data = body.subarray(headEnd + 4, next - 2); // strip CRLF before the delimiter
    const disp = /content-disposition:([^\r\n]*)/i.exec(head)?.[1] ?? "";
    const name = /\bname="([^"]*)"/i.exec(disp)?.[1] ?? "";
    const filename = /\bfilename="([^"]*)"/i.exec(disp)?.[1] ?? null;
    const type = /content-type:\s*([^\r\n]*)/i.exec(head)?.[1]?.trim() ?? null;
    parts.push({ name, filename, type, data });
    pos = next;
  }
  return parts;
}
