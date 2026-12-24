// Pixel layout of grouped columns, shared by drawing and hit-testing so the
// cell under the mouse is always the cell drawn there.

export interface Column { col: number; x0: number; x1: number }

/** `groups` are column counts left to right, separated by `gap` pixels. */
export function columnLayout(width: number, groups: number[], gap: number): Column[] {
  const n = groups.reduce((a, b) => a + b, 0);
  const cw = Math.max(0, (width - gap * (groups.length - 1)) / n);
  const out: Column[] = [];
  let x = 0;
  let col = 0;
  for (const g of groups) {
    for (let i = 0; i < g; i++, col++) {
      out.push({ col, x0: x, x1: x + cw });
      x += cw;
    }
    x += gap;
  }
  return out;
}

export function columnAt(layout: Column[], x: number): number | null {
  // Columns are sorted; binary search.
  let lo = 0, hi = layout.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const c = layout[mid]!;
    if (x < c.x0) hi = mid - 1;
    else if (x >= c.x1) lo = mid + 1;
    else return c.col;
  }
  return null;
}

/** The routing grid's column groups: prefix 0–5, the loop's three passes, suffix 42–47. */
export const VISIT_GROUPS = [6, 12, 12, 12, 6];

/**
 * Column groups for a model's visits: Inkling's prefix, loop passes and
 * suffix; Qwen4's 40 layers in blocks of 4 (each block ends in a QSA layer).
 */
export function visitGroups(visits: number, loop: boolean): number[] {
  if (loop && visits === 48) return VISIT_GROUPS;
  if (visits % 4 === 0) return Array.from({ length: visits / 4 }, () => 4);
  return [visits];
}
