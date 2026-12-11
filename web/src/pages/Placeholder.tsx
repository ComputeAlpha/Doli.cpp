/** A screen that a later milestone builds. Lists what it will hold (spec 9.3). */
export function Placeholder({ title, milestone, items, endpoints }: { title: string; milestone: string; items: string[]; endpoints: string[] }) {
  return (
    <section className="page">
      <div className="page-head">
        <h1>{title}</h1>
        <span className="badge">{milestone}</span>
      </div>
      <div className="grid cols-2">
        <div className="panel card">
          <h3>Planned</h3>
          <ul className="list">{items.map((i) => <li key={i}>{i}</li>)}</ul>
        </div>
        <div className="panel card">
          <h3>Contract</h3>
          <ul className="list mono muted" style={{ fontSize: 12 }}>{endpoints.map((e) => <li key={e}>{e}</li>)}</ul>
        </div>
      </div>
    </section>
  );
}
