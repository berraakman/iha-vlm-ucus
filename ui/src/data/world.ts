import type { ClaimStatus } from "../types/interfaces";
import type { MapObject, NE } from "./view";

export const D2R = Math.PI / 180;
export const G = 9.81;

export const DEFAULT_WORLD: MapObject[] = [
  { id: "home", name: "iniş bölgesi", label: "İniş bölgesi", kind: "home", n: 0, e: 0, r: 22 },
  { id: "depot", name: "depo", label: "Depo", kind: "building", n: 620, e: 280, r: 18 },
  { id: "bridge", name: "köprü", label: "Köprü", kind: "bridge", n: 180, e: -478, r: 30 },
  { id: "tower", name: "kule", label: "Kule (yasak)", kind: "nofly", n: 330, e: 130, r: 75 },
];

export const RIVER: NE[] = [
  [880, -580],
  [600, -520],
  [380, -500],
  [180, -478],
  [-60, -440],
  [-300, -470],
].map(([n, e]) => ({ n, e }));

export const dist = (a: NE, b: NE): number => Math.hypot(a.n - b.n, a.e - b.e);

export function findObj(world: MapObject[], id: string): MapObject | undefined {
  return world.find((x) => x.id === id);
}

export function objLabel(world: MapObject[], id: string): string {
  const o = findObj(world, id);
  if (!o) return id;
  return o.label.split(" (")[0];
}

export const TREES: (NE & { r: number })[] = Array.from({ length: 140 }, (_, i) => ({
  n: -280 + ((i * 337) % 1150),
  e: -720 + ((i * 523) % 1330),
  r: 6 + (i % 5) * 2,
})).filter((t) => DEFAULT_WORLD.every((o) => dist(t, o) > o.r + 40));

export interface StatusStyle {
  tr: string;
  color: string;
  explain: string;
}

export const STATUS: Record<ClaimStatus, StatusStyle> = {
  supported: { tr: "Doğrulandı", color: "#2f7d4a", explain: "Kamerada görüldü, haritayla uyuşuyor" },
  contradicted: { tr: "Çelişiyor", color: "#b8402f", explain: "Kamerada başka bir yerde görüldü" },
  unknown: { tr: "Bilinmiyor", color: "#6b6f76", explain: "Henüz kamerada net görülmedi" },
  conflict: { tr: "Çatışmalı", color: "#7a5a9e", explain: "Harita ve görüntü uyuşmuyor" },
  stale: { tr: "Eskimiş", color: "#a8661a", explain: "Bir süredir görülmüyor, bilgi eski" },
};
