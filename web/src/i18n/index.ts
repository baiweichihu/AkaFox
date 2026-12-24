/** Internationalization runtime (zh-CN / zh-TW / en / ja) with compile-time key checking. */

import {
  locActionKind,
  locBackendActionLabel,
  locCalcError,
  locCallBurst,
  type Locale,
  locFu,
  locKyokuLabel,
  locLevel,
  locRoundShort,
  locRuleSetLabel,
  locSeatName,
  locShantenLabel,
  locSpeed,
  locTile,
  locWindRound,
  locWindShort,
  locYaku,
} from "./domain";
import { en } from "./locales/en";
import { ja } from "./locales/ja";
import { type MessageDict, type MessageKey, zhCN } from "./locales/zh-CN";
import { zhTW } from "./locales/zh-TW";

export type { Locale, MessageKey };

export const LOCALE_OPTIONS: readonly { value: Locale; label: string }[] = [
  { value: "zh-CN", label: "简体中文" },
  { value: "zh-TW", label: "繁體中文" },
  { value: "en", label: "English" },
  { value: "ja", label: "日本語" },
];

export const LOCALE_DICTS: Record<Locale, MessageDict> = {
  "zh-CN": zhCN,
  "zh-TW": zhTW,
  en,
  ja,
};

const STORAGE_KEY = "akafox.locale";

function isLocale(value: string | null): value is Locale {
  return value === "zh-CN" || value === "zh-TW" || value === "en" || value === "ja";
}

function loadSavedLocale(): Locale {
  try {
    if (typeof localStorage !== "undefined") {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (isLocale(saved)) return saved;
    }
  } catch {
    /* ignore storage errors */
  }
  return "zh-CN";
}

let currentLocale: Locale = loadSavedLocale();
if (typeof document !== "undefined" && document.documentElement) {
  document.documentElement.lang = currentLocale;
}

export function getLocale(): Locale {
  return currentLocale;
}

export function setLocale(next: Locale): void {
  if (!isLocale(next)) return;
  currentLocale = next;
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(STORAGE_KEY, next);
    }
  } catch {
    /* ignore */
  }
  if (typeof document !== "undefined" && document.documentElement) {
    document.documentElement.lang = next;
  }
}

export function t(key: MessageKey, params?: Record<string, string | number>): string {
  let text = LOCALE_DICTS[currentLocale][key] ?? zhCN[key] ?? key;
  if (params) {
    for (const [k, v] of Object.entries(params)) {
      text = text.replaceAll(`{${k}}`, String(v));
    }
  }
  return text;
}

// Convenience wrappers bound to `currentLocale`
export const windShort = (windOrIdx: string | number): string => locWindShort(windOrIdx, currentLocale);
export const windRound = (bakaze: string): string => locWindRound(bakaze, currentLocale);
export const roundShort = (bakaze: string, kyoku1: number): string => locRoundShort(bakaze, kyoku1, currentLocale);
export const kyokuLabel = (raw: string): string => locKyokuLabel(raw, currentLocale);
export const tileLabel = (tile: string): string => locTile(tile, currentLocale);
export const yakuLabel = (name: string): string => locYaku(name, currentLocale);
export const fuLabel = (name: string): string => locFu(name, currentLocale);
export const levelLabel = (level: string): string => locLevel(level, currentLocale);
export const calcErrorLabel = (err: string): string => locCalcError(err, currentLocale);
export const shantenLabel = (label: string): string => locShantenLabel(label, currentLocale);
export const speedLabel = (speed: string): string => locSpeed(speed, currentLocale);
export const callBurstLabel = (kind: string): string => locCallBurst(kind, currentLocale);
export const actionKindLabel = (kind: string): string => locActionKind(kind, currentLocale);
export const backendActionLabel = (label: string): string => locBackendActionLabel(label, currentLocale);
export const seatNameLabel = (label: string): string => locSeatName(label, currentLocale);
export const ruleSetLabel = (label: string): string => locRuleSetLabel(label, currentLocale);
