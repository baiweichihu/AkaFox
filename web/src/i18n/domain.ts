/** Riichi Mahjong domain localization (yaku, fu, limit tiers, tiles, winds, actions, errors). */

export type Locale = "zh-CN" | "zh-TW" | "en" | "ja";

type Quad = readonly [string, string, string, string]; // [zh-CN, zh-TW, en (Romaji), ja]

function pick(quad: Quad, locale: Locale): string {
  switch (locale) {
    case "zh-CN":
      return quad[0];
    case "zh-TW":
      return quad[1];
    case "en":
      return quad[2];
    case "ja":
      return quad[3];
  }
}

const YAKU_MAP: Record<string, Quad> = {
  "门前清自摸和": ["门前清自摸和", "門前清自摸和", "Menzen Tsumo", "門前清自摸和"],
  "立直": ["立直", "立直", "Riichi", "立直"],
  "开立直": ["开立直", "開立直", "Open Riichi", "オープン立直"],
  "一发": ["一发", "一發", "Ippatsu", "一発"],
  "抢杠": ["抢杠", "搶槓", "Chankan", "槍槓"],
  "岭上开花": ["岭上开花", "嶺上開花", "Rinshan Kaihou", "嶺上開花"],
  "海底摸月": ["海底摸月", "海底摸月", "Haitei Raoyue", "海底摸月"],
  "河底捞鱼": ["河底捞鱼", "河底撈魚", "Houtei Raoyui", "河底撈魚"],
  "两立直": ["两立直", "兩立直", "Daburu Riichi", "ダブル立直"],
  "两开立直": ["两开立直", "兩開立直", "Daburu Open Riichi", "ダブルオープン立直"],
  "流局满贯": ["流局满贯", "流局滿貫", "Nagashi Mangan", "流し満貫"],
  "人和": ["人和", "人和", "Renhou", "人和"],
  "平和": ["平和", "平和", "Pinfu", "平和"],
  "断幺九": ["断幺九", "斷么九", "Tanyao", "断么九"],
  "一杯口": ["一杯口", "一盃口", "Iipeikou", "一盃口"],
  "役牌 白": ["役牌 白", "役牌 白", "Yakuhai (Haku)", "役牌 白"],
  "役牌 发": ["役牌 发", "役牌 發", "Yakuhai (Hatsu)", "役牌 發"],
  "役牌 中": ["役牌 中", "役牌 中", "Yakuhai (Chun)", "役牌 中"],
  "自风 东": ["自风 东", "自風 東", "Jikaze (Ton)", "自風 東"],
  "自风 南": ["自风 南", "自風 南", "Jikaze (Nan)", "自風 南"],
  "自风 西": ["自风 西", "自風 西", "Jikaze (Sha)", "自風 西"],
  "自风 北": ["自风 北", "自風 北", "Jikaze (Pei)", "自風 北"],
  "场风 东": ["场风 东", "場風 東", "Bakaze (Ton)", "場風 東"],
  "场风 南": ["场风 南", "場風 南", "Bakaze (Nan)", "場風 南"],
  "场风 西": ["场风 西", "場風 西", "Bakaze (Sha)", "場風 西"],
  "场风 北": ["场风 北", "場風 北", "Bakaze (Pei)", "場風 北"],
  "三色同顺": ["三色同顺", "三色同順", "Sanshoku Doujun", "三色同順"],
  "一气通贯": ["一气通贯", "一氣通貫", "Ittsu", "一気通貫"],
  "混全带幺九": ["混全带幺九", "混全帶么九", "Chanta", "混全帯么九"],
  "混老头": ["混老头", "混老頭", "Honroutou", "混老頭"],
  "对对和": ["对对和", "對對和", "Toitoi", "対々和"],
  "三暗刻": ["三暗刻", "三暗刻", "Sanankou", "三暗刻"],
  "三杠子": ["三杠子", "三槓子", "Sankantsu", "三槓子"],
  "三色同刻": ["三色同刻", "三色同刻", "Sanshoku Doukou", "三色同刻"],
  "七对子": ["七对子", "七對子", "Chiitoitsu", "七対子"],
  "小三元": ["小三元", "小三元", "Shousangen", "小三元"],
  "混一色": ["混一色", "混一色", "Honitsu", "混一色"],
  "纯全带幺九": ["纯全带幺九", "純全帶么九", "Junchan", "純全帯么九"],
  "二杯口": ["二杯口", "二盃口", "Ryanpeikou", "二盃口"],
  "清一色": ["清一色", "清一色", "Chinitsu", "清一色"],
  "国士无双": ["国士无双", "國士無雙", "Kokushi Musou", "国士無双"],
  "九莲宝灯": ["九莲宝灯", "九蓮寶燈", "Chuuren Poutou", "九蓮宝燈"],
  "四暗刻": ["四暗刻", "四暗刻", "Suuankou", "四暗刻"],
  "大三元": ["大三元", "大三元", "Daisangen", "大三元"],
  "小四喜": ["小四喜", "小四喜", "Shousuushii", "小四喜"],
  "绿一色": ["绿一色", "綠一色", "Ryuuiisou", "緑一色"],
  "四杠子": ["四杠子", "四槓子", "Suukantsu", "四槓子"],
  "字一色": ["字一色", "字一色", "Tsuuiisou", "字一色"],
  "清老头": ["清老头", "清老頭", "Chinroutou", "清老頭"],
  "大车轮": ["大车轮", "大車輪", "Daisharin", "大車輪"],
  "大七星": ["大七星", "大七星", "Daichisei", "大七星"],
  "大四喜": ["大四喜", "大四喜", "Daisuushii", "大四喜"],
  "国士无双十三面": ["国士无双十三面", "國士無雙十三面", "Kokushi 13-Wait", "国士無双十三面待ち"],
  "四暗刻单骑": ["四暗刻单骑", "四暗刻單騎", "Suuankou Tanki", "四暗刻単騎"],
  "纯正九莲宝灯": ["纯正九莲宝灯", "純正九蓮寶燈", "Junsei Chuuren", "純正九蓮宝燈"],
  "天和": ["天和", "天和", "Tenhou", "天和"],
  "地和": ["地和", "地和", "Chiihou", "地和"],
  "诈和": ["诈和", "詐和", "Chombo", "錯和"],
  "八连庄": ["八连庄", "八連莊", "Paarenchan", "八連荘"],
  "宝牌": ["宝牌", "寶牌", "Dora", "ドラ"],
  "赤宝牌": ["赤宝牌", "赤寶牌", "Aka Dora", "赤ドラ"],
  "里宝牌": ["里宝牌", "裡寶牌", "Ura Dora", "裏ドラ"],
};

const FU_MAP: Record<string, Quad> = {
  "底符": ["底符", "底符", "Base Fu", "副底"],
  "边张": ["边张", "邊張", "Penchan", "辺張待ち"],
  "嵌张": ["嵌张", "嵌張", "Kanchan", "嵌張待ち"],
  "役牌雀头": ["役牌雀头", "役牌雀頭", "Yakuhai Pair", "役牌雀頭"],
  "连风雀头": ["连风雀头", "連風雀頭", "Double Wind Pair", "連風雀頭"],
  "单骑": ["单骑", "單騎", "Tanki", "単騎待ち"],
  "自摸": ["自摸", "自摸", "Tsumo", "ツモ"],
  "副露平和形": ["副露平和形", "副露平和形", "Open Pinfu", "鳴き平和形"],
  "中张暗刻": ["中张暗刻", "中張暗刻", "Simple Ankou", "中張暗刻"],
  "中张明刻": ["中张明刻", "中張明刻", "Simple Minkou", "中張明刻"],
  "幺九暗刻": ["幺九暗刻", "么九暗刻", "Terminal/Honor Ankou", "么九暗刻"],
  "幺九明刻": ["幺九明刻", "么九明刻", "Terminal/Honor Minkou", "么九明刻"],
  "中张暗杠": ["中张暗杠", "中張暗槓", "Simple Ankan", "中張暗槓"],
  "中张明杠": ["中张明杠", "中張明槓", "Simple Minkan", "中張明槓"],
  "幺九暗杠": ["幺九暗杠", "么九暗槓", "Terminal/Honor Ankan", "么九暗槓"],
  "幺九明杠": ["幺九明杠", "么九明槓", "Terminal/Honor Minkan", "么九明槓"],
  "门清荣和": ["门清荣和", "門清榮和", "Menzen Ron", "門前加符"],
};

const LEVEL_MAP: Record<string, Quad> = {
  "满贯": ["满贯", "滿貫", "Mangan", "満貫"],
  "跳满": ["跳满", "跳滿", "Haneman", "跳満"],
  "倍满": ["倍满", "倍滿", "Baiman", "倍満"],
  "三倍满": ["三倍满", "三倍滿", "Sanbaiman", "三倍満"],
  "役满": ["役满", "役滿", "Yakuman", "役満"],
  "累计役满": ["累计役满", "累計役滿", "Kazoe Yakuman", "数え役満"],
  "两倍役满": ["两倍役满", "兩倍役滿", "2x Yakuman", "ダブル役満"],
  "三倍役满": ["三倍役满", "三倍役滿", "3x Yakuman", "トリプル役満"],
  "四倍役满": ["四倍役满", "四倍役滿", "4x Yakuman", "4倍役満"],
  "五倍役满": ["五倍役满", "五倍役滿", "5x Yakuman", "5倍役満"],
  "六倍役满": ["六倍役满", "六倍役滿", "6x Yakuman", "6倍役満"],
  "切上满贯": ["切上满贯", "切上滿貫", "Kiriage Mangan", "切り上げ満貫"],
  "流局满贯": ["流局满贯", "流局滿貫", "Nagashi Mangan", "流し満貫"],
  "累计三倍满": ["累计三倍满", "累計三倍滿", "Kazoe Sanbaiman", "数え三倍満"],
};

const CALC_ERROR_MAP: Record<string, Quad> = {
  "手牌未和牌": ["手牌未和牌", "手牌未和牌", "Hand is not winning", "和了形になっていません"],
  "无役（不能和牌）": ["无役（不能和牌）", "無役（不能和牌）", "No yaku (cannot win)", "役なし（和了不可）"],
  "找不到和牌张": ["找不到和牌张", "找不到和牌張", "Winning tile not in hand", "和了牌が見つかりません"],
  "一发必须先宣言立直": ["一发必须先宣言立直", "一發必須先宣言立直", "Ippatsu requires Riichi", "一発には立直が必要です"],
  "岭上开花不能同时算一发": ["岭上开花不能同时算一发", "嶺上開花不能同時算一發", "Rinshan cannot combine with Ippatsu", "嶺上開花と一発は複合しません"],
  "岭上开花需要有杠副露": ["岭上开花需要有杠副露", "嶺上開花需要有槓副露", "Rinshan requires a Kan meld", "嶺上開花には槓が必要です"],
  "岭上开花必须是自摸": ["岭上开花必须是自摸", "嶺上開花必須是自摸", "Rinshan must be Tsumo", "嶺上開花はツモのみ有効です"],
  "抢杠不能同时勾选自摸": ["抢杠不能同时勾选自摸", "搶槓不能同時勾選自摸", "Chankan cannot be Tsumo", "槍槓はツモと併用できません"],
  "海底摸月必须是自摸": ["海底摸月必须是自摸", "海底摸月必須是自摸", "Haitei must be Tsumo", "海底摸月はツモのみ有効です"],
  "海底摸月不能与岭上开花共存": ["海底摸月不能与岭上开花共存", "海底摸月不能與嶺上開花共存", "Haitei cannot combine with Rinshan", "海底摸月と嶺上開花は複合しません"],
  "河底捞鱼必须是荣和（取消自摸）": ["河底捞鱼必须是荣和（取消自摸）", "河底撈魚必須是榮和（取消自摸）", "Houtei must be Ron (uncheck Tsumo)", "河底撈魚はロンのみ有効です"],
  "河底捞鱼不能与抢杠共存": ["河底捞鱼不能与抢杠共存", "河底撈魚不能與搶槓共存", "Houtei cannot combine with Chankan", "河底撈魚と槍槓は複合しません"],
  "天和必须是自摸": ["天和必须是自摸", "天和必須是自摸", "Tenhou must be Tsumo", "天和はツモのみ有効です"],
  "天和必须是亲家（自风东）": ["天和必须是亲家（自风东）", "天和必須是親家（自風東）", "Tenhou requires Dealer (East)", "天和は親（東家）のみ有効です"],
  "天和不能有副露": ["天和不能有副露", "天和不能有副露", "Tenhou cannot have melds", "天和に副露は不可です"],
  "地和必须是自摸": ["地和必须是自摸", "地和必須是自摸", "Chiihou must be Tsumo", "地和はツモのみ有効です"],
  "地和必须是子家（非东家）": ["地和必须是子家（非东家）", "地和必須是子家（非東家）", "Chiihou requires non-dealer", "地和は子のみ有効です"],
  "地和不能有副露": ["地和不能有副露", "地和不能有副露", "Chiihou cannot have melds", "地和に副露は不可です"],
  "副露后不能立直": ["副露后不能立直", "副露後不能立直", "Cannot Riichi with open melds", "副露後は立直できません"],
  "副露后不能双立直": ["副露后不能双立直", "副露後不能雙立直", "Cannot Daburu Riichi with open melds", "副露後はダブル立直できません"],
};

const SHANTEN_LABEL_MAP: Record<string, Quad> = {
  "已和牌": ["已和牌", "已和牌", "Agari", "和了形"],
  "听牌": ["听牌", "聽牌", "Tenpai", "聴牌"],
  "一向听": ["一向听", "一向聽", "1-Shanten", "1向聴"],
  "两向听": ["两向听", "兩向聽", "2-Shanten", "2向聴"],
  "三向听": ["三向听", "三向聽", "3-Shanten", "3向聴"],
  "四向听": ["四向听", "四向聽", "4-Shanten", "4向聴"],
  "五向听": ["五向听", "五向聽", "5-Shanten", "5向聴"],
  "六向听": ["六向听", "六向聽", "6-Shanten", "6向聴"],
};

const SPEED_MAP: Record<string, Quad> = {
  instant: ["即时", "即時", "Instant", "最速"],
  fast: ["快速", "快速", "Fast", "速い"],
  normal: ["正常", "正常", "Normal", "標準"],
  slow: ["慢速", "慢速", "Slow", "遅い"],
};

const CALL_BURST_MAP: Record<string, Quad> = {
  chi: ["吃", "吃", "Chi", "チー"],
  pon: ["碰", "碰", "Pon", "ポン"],
  kan: ["杠", "槓", "Kan", "カン"],
  riichi: ["立直", "立直", "Riichi", "リーチ"],
  ron: ["荣和", "榮和", "Ron", "ロン"],
  tsumo: ["自摸", "自摸", "Tsumo", "ツモ"],
  ryukyoku: ["流局", "流局", "Draw", "流局"],
};

const ACTION_KIND_MAP: Record<string, Quad> = {
  discard: ["打牌", "打牌", "Discard", "打牌"],
  discard_aka: ["打赤", "打赤", "Discard Red", "赤切り"],
  riichi: ["立直", "立直", "Riichi", "リーチ"],
  chi_low: ["吃", "吃", "Chi", "チー"],
  chi_mid: ["吃", "吃", "Chi", "チー"],
  chi_high: ["吃", "吃", "Chi", "チー"],
  pon: ["碰", "碰", "Pon", "ポン"],
  kan: ["杠", "槓", "Kan", "カン"],
  agari: ["和了", "和了", "Agari", "和了"],
  ryukyoku: ["九种九牌", "九種九牌", "Kyuushu", "九種九牌"],
  pass: ["过", "過", "Pass", "パス"],
};

const WIND_SHORT_MAP: Record<string, Quad> = {
  E: ["东", "東", "E", "東"],
  S: ["南", "南", "S", "南"],
  W: ["西", "西", "W", "西"],
  N: ["北", "北", "N", "北"],
};

const WIND_ROUND_MAP: Record<string, Quad> = {
  E: ["东", "東", "East", "東"],
  S: ["南", "南", "South", "南"],
  W: ["西", "西", "West", "西"],
  N: ["北", "北", "North", "北"],
};

const WIND_INDEX_KEYS = ["E", "S", "W", "N"] as const;

export function locWindShort(windOrIdx: string | number, locale: Locale): string {
  const key = typeof windOrIdx === "number" ? (WIND_INDEX_KEYS[((windOrIdx % 4) + 4) % 4] ?? "E") : windOrIdx;
  const quad = WIND_SHORT_MAP[key];
  return quad ? pick(quad, locale) : String(windOrIdx);
}

export function locWindRound(bakaze: string, locale: Locale): string {
  const quad = WIND_ROUND_MAP[bakaze];
  return quad ? pick(quad, locale) : bakaze;
}

export function locRoundShort(bakaze: string, kyokuNum1Based: number, locale: Locale): string {
  if (locale === "en") return `${locWindRound(bakaze, locale)} ${kyokuNum1Based}`;
  return `${locWindRound(bakaze, locale)}${kyokuNum1Based}局`;
}

export function locKyokuLabel(raw: string, locale: Locale): string {
  const match = raw.match(/^\s*([東南西北东南西北])\s*(\d+)\s*局(?:\s*(\d+)\s*本[場场])?\s*$/);
  if (!match) return raw;
  const windChar = match[1];
  const bakaze =
    windChar === "南" ? "S" : windChar === "西" ? "W" : windChar === "北" ? "N" : "E";
  const num = Number(match[2]);
  const honba = match[3] !== undefined ? Number(match[3]) : null;
  if (locale === "en") {
    return honba !== null ? `${locWindRound(bakaze, locale)} ${num} · ${honba}H` : `${locWindRound(bakaze, locale)} ${num}`;
  }
  const base = `${locWindRound(bakaze, locale)}${num}局`;
  if (honba === null) return base;
  return locale === "zh-CN" ? `${base} ${honba}本场` : `${base} ${honba}本場`;
}

const HONOUR_BY_LOCALE: Record<string, Quad> = {
  E: ["东", "東", "East", "東"],
  S: ["南", "南", "South", "南"],
  W: ["西", "西", "West", "西"],
  N: ["北", "北", "North", "北"],
  P: ["白", "白", "Haku", "白"],
  F: ["发", "發", "Hatsu", "發"],
  C: ["中", "中", "Chun", "中"],
};

const SUIT_BY_LOCALE: Record<string, Quad> = {
  m: ["万", "萬", "m", "萬"],
  p: ["筒", "筒", "p", "筒"],
  s: ["索", "索", "s", "索"],
};

export function locTile(tile: string, locale: Locale): string {
  if (!tile) return "";
  if (tile.length === 1 && HONOUR_BY_LOCALE[tile]) {
    return pick(HONOUR_BY_LOCALE[tile], locale);
  }
  if (tile.endsWith("r") && tile.length === 3) {
    const suit = tile[1];
    if (locale === "en") return `r${tile[0]}${suit}`;
    const s = SUIT_BY_LOCALE[suit] ? pick(SUIT_BY_LOCALE[suit], locale) : suit;
    return `赤${tile[0]}${s}`;
  }
  if (tile.length === 2 && SUIT_BY_LOCALE[tile[1]]) {
    return `${tile[0]}${pick(SUIT_BY_LOCALE[tile[1]], locale)}`;
  }
  return tile;
}

export function locYaku(name: string, locale: Locale): string {
  const q = YAKU_MAP[name];
  return q ? pick(q, locale) : name;
}

export function locFu(name: string, locale: Locale): string {
  const q = FU_MAP[name];
  return q ? pick(q, locale) : name;
}

export function locLevel(level: string, locale: Locale): string {
  if (!level) return "";
  const q = LEVEL_MAP[level];
  return q ? pick(q, locale) : level;
}

export function locCalcError(err: string, locale: Locale): string {
  const q = CALC_ERROR_MAP[err];
  return q ? pick(q, locale) : err;
}

export function locShantenLabel(label: string, locale: Locale): string {
  const q = SHANTEN_LABEL_MAP[label];
  return q ? pick(q, locale) : label;
}

export function locSpeed(speed: string, locale: Locale): string {
  const q = SPEED_MAP[speed];
  return q ? pick(q, locale) : speed;
}

export function locCallBurst(kind: string, locale: Locale): string {
  const q = CALL_BURST_MAP[kind];
  return q ? pick(q, locale) : kind;
}

export function locActionKind(kind: string, locale: Locale): string {
  const q = ACTION_KIND_MAP[kind];
  return q ? pick(q, locale) : kind;
}

/** Localizes a backend-supplied action label (e.g. "打 4索", "立直", "吃(低)") cleanly. */
export function locBackendActionLabel(label: string, locale: Locale): string {
  if (!label) return "";
  const trimmed = label.trim();
  // Direct action match
  const directMap: Record<string, Quad> = {
    "立直": ["立直", "立直", "Riichi", "リーチ"],
    "碰": ["碰", "碰", "Pon", "ポン"],
    "杠": ["杠", "槓", "Kan", "カン"],
    "槓": ["杠", "槓", "Kan", "カン"],
    "和了": ["和了", "和了", "Agari", "和了"],
    "九种九牌": ["九种九牌", "九種九牌", "Kyuushu", "九種九牌"],
    "九種九牌": ["九种九牌", "九種九牌", "Kyuushu", "九種九牌"],
    "过": ["过", "過", "Pass", "パス"],
    "過": ["过", "過", "Pass", "パス"],
    "吃": ["吃", "吃", "Chi", "チー"],
    "吃(低)": ["吃", "吃", "Chi", "チー"],
    "吃(中)": ["吃", "吃", "Chi", "チー"],
    "吃(高)": ["吃", "吃", "Chi", "チー"],
  };
  if (directMap[trimmed]) return pick(directMap[trimmed], locale);

  // "打 <tile>" e.g. "打 5萬", "打 赤5筒", "打 東"
  const discardMatch = trimmed.match(/^打\s*(.+)$/);
  if (discardMatch) {
    const rawTile = discardMatch[1].trim();
    const mjai = cnTileToMjai(rawTile);
    const tileText = mjai ? locTile(mjai, locale) : rawTile;
    if (locale === "en") return `Cut ${tileText}`;
    return `打 ${tileText}`;
  }
  return label;
}

function cnTileToMjai(raw: string): string | null {
  const honorRev: Record<string, string> = {
    "东": "E", "東": "E", "南": "S", "西": "W", "北": "N",
    "白": "P", "发": "F", "發": "F", "中": "C",
  };
  if (honorRev[raw]) return honorRev[raw];
  const aka = raw.match(/^赤5([万萬筒索])$/);
  if (aka) {
    const s = aka[1] === "筒" ? "p" : aka[1] === "索" ? "s" : "m";
    return `5${s}r`;
  }
  const num = raw.match(/^([1-9])([万萬筒索])$/);
  if (num) {
    const s = num[2] === "筒" ? "p" : num[2] === "索" ? "s" : "m";
    return `${num[1]}${s}`;
  }
  return null;
}

export function locSeatName(label: string, locale: Locale): string {
  if (label === "人类" || label === "人類") {
    return pick(["人类", "人類", "Human", "人間"], locale);
  }
  if (label === "牌效启发式" || label === "牌效啟發式") {
    return pick(["牌效启发式", "牌效啟發式", "Tile Efficiency", "牌効率"], locale);
  }
  if (label === "自动摸切" || label === "自動摸切" || label === "摸切") {
    return pick(["自动摸切", "自動摸切", "Tsumogiri", "ツモ切り"], locale);
  }
  return label;
}

export function locRuleSetLabel(label: string, locale: Locale): string {
  if (!label) return "";
  if (/天[凤鳳]/.test(label)) {
    return pick(["天凤规则", "天鳳規則", "Tenhou Rules", "天鳳ルール"], locale);
  }
  return label;
}
