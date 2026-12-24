import { describe, expect, it } from "vitest";
import {
  backendActionLabel,
  calcErrorLabel,
  callBurstLabel,
  fuLabel,
  getLocale,
  kyokuLabel,
  levelLabel,
  LOCALE_DICTS,
  type Locale,
  setLocale,
  shantenLabel,
  t,
  tileLabel,
  yakuLabel,
} from "./index";

const LOCALES: Locale[] = ["zh-CN", "zh-TW", "en", "ja"];

function extractPlaceholders(str: string): string[] {
  return Array.from(str.matchAll(/\{([a-zA-Z0-9_]+)\}/g), (m) => m[1]).sort();
}

describe("i18n message catalogs", () => {
  const baseKeys = Object.keys(LOCALE_DICTS["zh-CN"]) as (keyof (typeof LOCALE_DICTS)["zh-CN"])[];

  it("all 4 locales have identical non-empty keys and matching interpolation placeholders", () => {
    for (const loc of LOCALES) {
      const dict = LOCALE_DICTS[loc];
      expect(Object.keys(dict).sort()).toEqual([...baseKeys].sort());
      for (const key of baseKeys) {
        expect(dict[key].length, `${loc}:${key} should be non-empty`).toBeGreaterThan(0);
        expect(
          extractPlaceholders(dict[key]),
          `${loc}:${key} placeholders mismatch`,
        ).toEqual(extractPlaceholders(LOCALE_DICTS["zh-CN"][key]));
      }
    }
  });

  it("switches locales cleanly and interpolates params", () => {
    setLocale("en");
    expect(getLocale()).toBe("en");
    expect(t("welcome.startHero")).toBe("New Match");
    expect(t("game.leftTiles", { n: 42 })).toBe("Left 42");

    setLocale("ja");
    expect(t("welcome.startHero")).toBe("新規対局");
    expect(t("game.callChi")).toBe("チー");

    setLocale("zh-TW");
    expect(t("welcome.startHero")).toBe("開始新對局");

    setLocale("zh-CN");
    expect(t("welcome.startHero")).toBe("开始新对局");
  });

  it("localizes Mahjong domain terms (Romaji in English, native in CJK)", () => {
    setLocale("en");
    expect(yakuLabel("断幺九")).toBe("Tanyao");
    expect(yakuLabel("平和")).toBe("Pinfu");
    expect(yakuLabel("赤宝牌")).toBe("Aka Dora");
    expect(fuLabel("副露平和形")).toBe("Open Pinfu");
    expect(levelLabel("跳满")).toBe("Haneman");
    expect(tileLabel("5mr")).toBe("r5m");
    expect(tileLabel("P")).toBe("Haku");
    expect(kyokuLabel("東2局 1本場")).toBe("East 2 · 1H");
    expect(callBurstLabel("ron")).toBe("Ron");
    expect(backendActionLabel("打 赤5筒")).toBe("Cut r5p");
    expect(shantenLabel("两向听")).toBe("2-Shanten");
    expect(calcErrorLabel("无役（不能和牌）")).toBe("No yaku (cannot win)");

    setLocale("ja");
    expect(yakuLabel("断幺九")).toBe("断么九");
    expect(yakuLabel("对对和")).toBe("対々和");
    expect(yakuLabel("宝牌")).toBe("ドラ");
    expect(callBurstLabel("chi")).toBe("チー");
    expect(levelLabel("满贯")).toBe("満貫");
    expect(kyokuLabel("南4局 2本場")).toBe("南4局 2本場");

    setLocale("zh-TW");
    expect(yakuLabel("岭上开花")).toBe("嶺上開花");
    expect(callBurstLabel("ron")).toBe("榮和");

    setLocale("zh-CN");
    expect(kyokuLabel("東1局 0本場")).toBe("东1局 0本场");
    expect(callBurstLabel("ron")).toBe("荣和");
  });
});
