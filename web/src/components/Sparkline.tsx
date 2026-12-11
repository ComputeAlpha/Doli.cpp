/** A small SVG line of recent values; `max` fixes the scale (else the data's own maximum). */
export function Sparkline({ values, max, width = 120, height = 24, color = "var(--accent)", label }: {
  values: number[]; max?: number; width?: number; height?: number; color?: string; label: string;
}) {
  const top = max ?? Math.max(1, ...values);
  const n = values.length;
  const pts = values.map((v, i) => `${n < 2 ? width : (i / (n - 1)) * width},${height - 1 - (Math.min(v, top) / top) * (height - 2)}`).join(" ");
  return (
    <svg className="sparkline" width={width} height={height} role="img" aria-label={label} viewBox={`0 0 ${width} ${height}`}>
      <line x1="0" x2={width} y1={height - 0.5} y2={height - 0.5} stroke="var(--hairline)" />
      {n ? <polyline points={pts} fill="none" stroke={color} strokeWidth="1.25" vectorEffect="non-scaling-stroke" /> : null}
    </svg>
  );
}
