// Line diff for prompt versions (the contract leaves it to the app,
// frontend.md §8). LCS over lines; prompts are short, so O(n·m) is fine.

export type DiffLine = { op: "same" | "add" | "del"; text: string; a?: number; b?: number };

export function lineDiff(a: string, b: string): DiffLine[] {
  const x = a.split("\n");
  const y = b.split("\n");
  const n = x.length, m = y.length;
  const L = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) L[i]![j] = x[i] === y[j] ? L[i + 1]![j + 1]! + 1 : Math.max(L[i + 1]![j]!, L[i]![j + 1]!);
  const out: DiffLine[] = [];
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (x[i] === y[j]) { out.push({ op: "same", text: x[i]!, a: i + 1, b: j + 1 }); i++; j++; }
    else if (L[i + 1]![j]! >= L[i]![j + 1]!) { out.push({ op: "del", text: x[i]!, a: i + 1 }); i++; }
    else { out.push({ op: "add", text: y[j]!, b: j + 1 }); j++; }
  }
  while (i < n) { out.push({ op: "del", text: x[i]!, a: i + 1 }); i++; }
  while (j < m) { out.push({ op: "add", text: y[j]!, b: j + 1 }); j++; }
  return out;
}

export function diffStats(d: DiffLine[]) {
  return { added: d.filter((l) => l.op === "add").length, removed: d.filter((l) => l.op === "del").length };
}
