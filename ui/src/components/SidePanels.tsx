import type { GoalView, TestConditions, ViewFrame } from "../data/view";
import { STATUS, dist, findObj, objLabel } from "../data/world";

function stepText(v: ViewFrame, g: GoalView): string {
  const name = objLabel(v.world, g.target);
  switch (g.kind) {
    case "observe":
      return `${name} gözlemlenecek`;
    case "return":
      return `${name}ne dönülecek`;
    default:
      return `${name} üzerinden geçilecek`;
  }
}

export function Steps({ v }: { v: ViewFrame }) {
  return (
    <div className="card sec">
      <h2>Görev adımları</h2>
      <ul className="steps">
        {!v.goals.length && (
          <li className="empty">Görev adımları bekleniyor.</li>
        )}
        {v.goals.map((g, i) => {
          const targetObj = findObj(v.world, g.target);
          return (
            <li key={g.id} className={g.status}>
              <span className="num">
                {g.status === "done" ? "✓" : g.status === "skipped" ? "!" : i + 1}
              </span>
              <div>
                <div className="t">{stepText(v, g)}</div>
                <div className="s">
                  {g.status === "done" && "Tamamlandı"}
                  {g.status === "skipped" && "Atlandı"}
                  {g.status === "pending" && "Sırada"}
                  {g.status === "active" &&
                    (g.kind === "observe" && v.observed > 0 ? (
                      <>
                        Gözlemleniyor ({v.observed.toFixed(1)} / 4 s)
                        <div className="bar">
                          <i style={{ width: `${(v.observed / 4) * 100}%` }} />
                        </div>
                      </>
                    ) : targetObj ? (
                      `Yolda, ${Math.round(dist(v, targetObj))} m kaldı`
                    ) : (
                      "Yolda"
                    ))}
                </div>
              </div>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

export function NowPanel({
  v,
  cond,
  live,
}: {
  v: ViewFrame;
  cond: TestConditions;
  live: boolean;
}) {
  const g = v.goals.find((x) => x.status === "active");
  const skipped = v.goals.filter((x) => x.status === "skipped");
  let body: React.ReactNode;

  if (v.done && live && v.timedOut) {
    body = (
      <>
        <p className="now">Süre doldu</p>
        <p className="why">
          Görev {v.t.toFixed(0)} saniyede bitirilemedi. Kayıt sekmesinden inceleyebilirsin.
        </p>
      </>
    );
  } else if (v.done && live) {
    body = (
      <>
        <p className="now">{skipped.length ? "Görev kısmen tamamlandı" : "Görev tamamlandı"}</p>
        <p className="why">
          {v.t.toFixed(0)} saniye uçuldu, {v.energy.toFixed(1)} Wh enerji harcandı
          {v.fallbacks
            ? `, ${v.fallbacks} adım bekleme moduna geçildi.`
            : ", hiç bekleme moduna geçilmedi."}
        </p>
      </>
    );
  } else if (v.mode === "fallback") {
    body = (
      <>
        <p className="now">Güvenli bekleme: daire çiziyor</p>
        <p className="why">
          Kontrolcü geçerli komut üretemedi, CommandGate uçağı güvenli loiter turuna aldı.
        </p>
      </>
    );
  } else if (g) {
    const name = objLabel(v.world, g.target);
    const rej = v.evals.filter((e) => !e.feasible);
    const verb =
      g.kind === "observe"
        ? v.observed > 0
          ? `${name} gözlemleniyor`
          : `${name} gözlemlenmeye gidiliyor`
        : g.kind === "return"
          ? `${name}ne dönülüyor`
          : `${name} yönüne gidiliyor`;
    const contra = v.grounded.find((x) => x.status === "contradicted");
    const firstRej = rej[0]?.violation;
    body = (
      <>
        <p className="now">{verb}</p>
        <p className="why">
          {v.selectionReason
            ? v.selectionReason.endsWith(".")
              ? v.selectionReason
              : `${v.selectionReason}.`
            : "Fizibilite kontrolünden geçen adaylar arasından en düşük riskli rota seçildi."}
          {firstRej ? ` Elenen örnek: ${firstRej}.` : ""}
        </p>
        {contra && cond.grounding && (
          <div className="note warn">
            {objLabel(v.world, contra.subject)} iddiası kamera görüntüsüyle çelişiyor, yüksek riskli
            işaretlendi.
          </div>
        )}
      </>
    );
  } else {
    body = <p className="now">Uçuş verisi hazır</p>;
  }

  return (
    <div className="card sec">
      <h2>Şu an</h2>
      {body}
    </div>
  );
}

export function Claims({ v }: { v: ViewFrame }) {
  return (
    <div className="card sec">
      <h2>Doğrulanan iddialar</h2>
      <ul className="claims">
        {!v.claims.length && <li className="empty">Bu karede aktif iddia yok.</li>}
        {v.claims.map((c) => {
          const g = v.grounded.find((x) => x.id === c.id);
          const st = STATUS[g?.status ?? "unknown"];
          return (
            <li key={c.id}>
              <div>
                <div className="c1">{c.text}</div>
                <div className="c2">
                  {g?.reason || st.explain} (güven %{Math.round((g ? g.conf : c.conf) * 100)})
                </div>
              </div>
              <span className="chip" style={{ color: st.color, background: `${st.color}14` }}>
                {st.tr}
              </span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
