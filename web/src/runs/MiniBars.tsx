/** Small bar charts for per-layer and per-visit aggregates. Series share a scale. */
export function MiniBars({ series, labels, height = 64, label, format = (v) => v.toFixed(2) }: {
  series: { name: string; values: number[]; color: string }[];
  labels: (i: number) => string;
  height?: number;
  label: string;
  format?: (v: number) => string;
}) {
  const n = Math.max(0, ...series.map((s) => s.values.length));
  const max = Math.max(1e-9, ...series.flatMap((s) => s.values));
  const groupW = 14 * series.length + 4;
  const width = n * groupW;
  return (
    <figure className="minibars">
      <svg width={width} height={height + 14} role="img" aria-label={label} viewBox={`0 0 ${width} ${height + 14}`}>
        {Array.from({ length: n }, (_, i) => (
          <g key={i} transform={`translate(${i * groupW},0)`}>
            {series.map((s, k) => {
              const v = s.values[i] ?? 0;
              const h = (v / max) * height;
              return (
                <rect key={s.name} x={2 + k * 14} y={height - h} width={12} height={h} fill={s.color}>
                  <title>{`${labels(i)} · ${s.name}: ${format(v)}`}</title>
                </rect>
              );
            })}
            {n <= 24 || i % 4 === 0 ? <text x={groupW / 2} y={height + 11} textAnchor="middle" className="minibars-label">{labels(i)}</text> : null}
          </g>
        ))}
      </svg>
      {series.length > 1 ? (
        <figcaption className="small muted">
          {series.map((s) => <span key={s.name}><i style={{ background: s.color }} />{s.name}</span>)}
        </figcaption>
      ) : null}
    </figure>
  );
}
