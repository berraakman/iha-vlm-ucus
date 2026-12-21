import type { GoalView, TestConditions, ViewFrame } from "../data/view";
import { STATUS, dist, obj } from "../data/world";
import { shortName } from "../data/mockSim";

function stepText(g: GoalView): string {
  const name = shortName(g.target);
  switch (g.kind) {
    case "observe": return `${name} gözlemlenecek`;
    case "return": return `${name}ne dönülecek`;
    default: return `${name} üzerinden geçilecek`;
  }
}

export function Steps({ v }: { v: ViewFrame }) {
  return (
    <div className="card sec">
      <h2>Görev adımları</h2>
      <ul className="steps">
        {!v.goals.length && <li className="empty">Görev metninde haritada bilinen bir yer bulunamadı.</li>}
        {v.goals.map((g, i) => (
          <li key={g.id} className={g.status}>
            <span className="num">{g.status === "done" ? "✓" : g.status === "skipped" ? "!" : i + 1}</span>
            <div>
              <div className="t">{stepText(g)}</div>
              <div className="s">
                {g.status === "done" && "Tamamlandı"}
                {g.status === "skipped" && "Görülemedi, atlandı"}
                {g.status === "pending" && "Sırada"}
                {g.status === "active" && (g.kind === "observe" && v.observed > 0 ? (
                  <>
                    Gözlemleniyor · {v.observed.toFixed(1)} / 4 s
                    <div className="bar"><i style={{ width: `${(v.observed / 4) * 100}%` }} /></div>
                  </>
                ) : `Yolda · ${Math.round(dist(v, obj(g.target)))} m kaldı`)}
              </div>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function NowPanel({ v, cond, live }: { v: ViewFrame; cond: TestConditions; live: boolean }) {
  const g = v.goals.find((x) => x.status === "active");
  let body: React.ReactNode;
  const skipped = v.goals.filter((x) => x.status === "skipped");
  if (v.done && live && v.timedOut) {
    body = <><p className="now">Süre doldu</p><p className="why">Görev {v.t.toFixed(0)} saniyede bitirilemedi. Kayıt sekmesinden nedenine bakabilirsin.</p></>;
  } else if (v.done && live) {
    body = (
      <>
        <p className="now">{skipped.length ? "Görev kısmen tamamlandı" : "Görev tamamlandı"}</p>
        <p className="why">
          {v.t.toFixed(0)} saniye uçuldu, {v.energy.toFixed(1)} Wh enerji harcandı
          {v.fallbacks ? `, ${v.fallbacks} adım bekleme moduna geçildi.` : ", hiç bekleme moduna geçilmedi."}
        </p>
        {skipped.length > 0 && (
          <div className="note warn">{skipped.map((x) => shortName(x.target)).join(", ")} net görülemediği için atlandı (bulut veya yanlış iddia olabilir).</div>
        )}
      </>
    );
  } else if (!v.vlm) {
    body = <><p className="now">Görev bekleniyor</p><p className="why">Görevi yazıp Başlat'a bas.</p></>;
  } else if (v.mode === "fallback") {
    body = <><p className="now">Güvenli bekleme: daire çiziyor</p><p className="why">Kontrolcü zamanında komut üretemedi, uçak yeni komut gelene kadar olduğu yerde dönüyor.</p></>;
  } else if (g) {
    const name = shortName(g.target);
    const sel = v.evals.find((e) => e.id === v.sel);
    const rej = v.evals.filter((e) => !e.feasible);
    const verb = g.kind === "observe" ? (v.observed > 0 ? `${name} gözlemleniyor` : `${name} gözlemlenmeye gidiliyor`) : g.kind === "return" ? `${name}ne dönülüyor` : `${name} yönüne gidiliyor`;
    const reasons: string[] = [];
    if (sel) {
      reasons.push(sel.risk < 0.15 ? "yasak bölgeden uzak duruyor" : "yasak bölgeye en uzak güvenli seçenek");
      reasons.push(g.kind === "observe" && sel.obsQ > 0 ? `hedefi ${sel.obsQ.toFixed(0)} saniye kamerada tutuyor` : "hedefe en hızlı yaklaşıyor");
    }
    const rejKinds = [...new Set(rej.map((r) => (r.violation?.startsWith("yasak") ? "yasak bölgeye giriyor" : "fazla keskin dönüş gerekiyor")))];
    const contra = v.grounded.find((x) => x.status === "contradicted");
    body = (
      <>
        <p className="now">{verb}</p>
        <p className="why">
          Bu rota seçildi çünkü {reasons.join(" ve ")}.{rej.length ? ` ${rej.length} seçenek elendi: ${rejKinds.join(", ")}.` : ""}
        </p>
        {v.cf && !v.cf.same && (
          <div className="note">Model “{v.cf.subj}” hakkında bir şey söylemeseydi farklı bir rota seçilecekti. Bu karar modelin gözlemine dayanıyor.</div>
        )}
        {contra && cond.grounding && (
          <div className="note warn">Model {shortName(contra.subject).toLocaleLowerCase("tr")} için yanlış bir konum söyledi. Kamera bunu doğrulamadığı için o tahmin kullanılmıyor.</div>
        )}
        {!cond.grounding && <div className="note warn">İddia doğrulama kapalı: uçak modelin söylediğine kontrol etmeden güveniyor.</div>}
      </>
    );
  } else body = <p className="now">–</p>;

  return <div className="card sec"><h2>Şu an</h2>{body}</div>;
}

export function Claims({ v }: { v: ViewFrame }) {
  return (
    <div className="card sec">
      <h2>Gördükleri</h2>
      <ul className="claims">
        {!v.claims.length && <li className="empty">Model henüz bir şey söylemedi.</li>}
        {v.claims.map((c) => {
          const g = v.grounded.find((x) => x.id === c.id);
          const st = STATUS[g?.status ?? "unknown"];
          return (
            <li key={c.id}>
              <div>
                <div className="c1">{c.text}</div>
                <div className="c2">{g ? st.explain : ""} · güven %{Math.round((g ? g.conf : c.conf) * 100)}</div>
              </div>
              <span className="chip" style={{ color: st.color, background: `${st.color}14` }}>{st.tr}</span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
