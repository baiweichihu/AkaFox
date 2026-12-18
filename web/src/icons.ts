/** Small inline SVG emblems: tenbou sticks, seat avatars and edge icons.
 *
 * Keeping them here means no image requests and no icon font, and the colour of
 * an avatar can follow the seat kind instead of being a static asset.
 */

export type SeatKind = "human" | "akafox" | "mortal" | "heuristic" | "tsumogiri" | "other";

/** 1,000-point riichi stick: ivory rod with a single crimson centre dot. */
export function riichiStickSvg(width = 34): string {
  return `<svg viewBox="0 0 40 9" width="${width}" height="${Math.round((width * 9) / 40)}" xmlns="http://www.w3.org/2000/svg">
    <rect x="0.8" y="0.8" width="38.4" height="7.4" rx="3.7" fill="url(#stickIvory)" stroke="#b9a87e" stroke-width="0.7"/>
    <circle cx="20" cy="4.5" r="2.15" fill="#c0242b"/>
    <circle cx="19.3" cy="3.8" r="0.6" fill="#f08a90" opacity="0.8"/>
  </svg>`;
}

/** 100-point honba stick: ivory rod with eight black dots in a 4x2 grid. */
export function honbaStickSvg(width = 34): string {
  let dots = "";
  for (let row = 0; row < 2; row += 1) {
    for (let col = 0; col < 4; col += 1) {
      dots += `<circle cx="${9 + col * 7.4}" cy="${3.1 + row * 2.8}" r="0.85" fill="#1d242b"/>`;
    }
  }
  return `<svg viewBox="0 0 40 9" width="${width}" height="${Math.round((width * 9) / 40)}" xmlns="http://www.w3.org/2000/svg">
    <rect x="0.8" y="0.8" width="38.4" height="7.4" rx="3.7" fill="url(#stickIvory)" stroke="#b9a87e" stroke-width="0.7"/>
    ${dots}
  </svg>`;
}

/** Portal door emblem: line art so it matches the gear instead of a colour emoji. */
export function doorIconSvg(size = 19): string {
  return `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" xmlns="http://www.w3.org/2000/svg">
    <path d="M4.4 20.6h15.2"/>
    <path d="M6.9 20.6V5.1a.9.9 0 0 1 1.1-.88l8 1.6a.9.9 0 0 1 .72.88v13.9"/>
    <circle cx="13.7" cy="13" r="1" fill="currentColor" stroke="none"/>
  </svg>`;
}

export function helpIconSvg(size = 18): string {
  return `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" xmlns="http://www.w3.org/2000/svg">
    <circle cx="12" cy="12" r="9"/>
    <path d="M9.4 9.5a2.6 2.6 0 0 1 5 .8c0 1.8-2.4 2.3-2.4 3.8"/>
    <circle cx="12" cy="17.2" r="0.9" fill="currentColor" stroke="none"/>
  </svg>`;
}

export function trashIconSvg(size = 16): string {
  return `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" xmlns="http://www.w3.org/2000/svg">
    <path d="M4 7h16"/>
    <path d="M9 7V4.6a.6.6 0 0 1 .6-.6h4.8a.6.6 0 0 1 .6.6V7"/>
    <path d="M6.5 7l1 12.2a1.2 1.2 0 0 0 1.2 1.1h6.6a1.2 1.2 0 0 0 1.2-1.1L17.5 7"/>
  </svg>`;
}

export function gearIconSvg(size = 18): string {
  return `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" xmlns="http://www.w3.org/2000/svg">
    <circle cx="12" cy="12" r="3.1"/>
    <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.78 1 1.51 1H21a2 2 0 1 1 0 4h-.09c-.73 0-1.25.4-1.51 1z"/>
  </svg>`;
}

export function pauseIconSvg(size = 18): string {
  return `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" xmlns="http://www.w3.org/2000/svg">
    <rect x="6" y="4" width="4" height="16" rx="1"/>
    <rect x="14" y="4" width="4" height="16" rx="1"/>
  </svg>`;
}

export function playIconSvg(size = 18): string {
  return `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" xmlns="http://www.w3.org/2000/svg">
    <polygon points="6 4 20 12 6 20 6 4"/>
  </svg>`;
}

export function logOutIconSvg(size = 18): string {
  return `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" xmlns="http://www.w3.org/2000/svg">
    <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/>
    <polyline points="16 17 21 12 16 7"/>
    <line x1="21" y1="12" x2="9" y2="12"/>
  </svg>`;
}

export function arrowLeftIconSvg(size = 18): string {
  return `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" xmlns="http://www.w3.org/2000/svg">
    <line x1="19" y1="12" x2="5" y2="12"/>
    <polyline points="12 19 5 12 12 5"/>
  </svg>`;
}

const STICK_DEFS =
  `<svg width="0" height="0" aria-hidden="true" style="position:absolute"><defs>` +
  `<linearGradient id="stickIvory" x1="0" y1="0" x2="0" y2="1">` +
  `<stop offset="0" stop-color="#fffdf4"/><stop offset="0.5" stop-color="#f2ead2"/><stop offset="1" stop-color="#d9cfae"/>` +
  `</linearGradient></defs></svg>`;

export function mountIconDefs(root: HTMLElement): void {
  const holder = document.createElement("div");
  holder.className = "icon-defs";
  holder.innerHTML = STICK_DEFS;
  root.append(holder);
}

const AVATAR_ART: Record<SeatKind, string> = {
  human:
    `<circle cx="32" cy="32" r="30" fill="url(#avHuman)"/>` +
    `<path d="M13 26 L17 10 L27 20 Z" fill="#8fe3ff"/>` +
    `<path d="M51 26 L47 10 L37 20 Z" fill="#8fe3ff"/>` +
    `<path d="M32 17 C45 17 51 27 51 36 C51 47 43 54 32 54 C21 54 13 47 13 36 C13 27 19 17 32 17 Z" fill="#d8f6ff"/>` +
    `<circle cx="25" cy="33" r="3" fill="#0d3348"/><circle cx="39" cy="33" r="3" fill="#0d3348"/>` +
    `<path d="M27 44 Q32 48 37 44" stroke="#0d3348" stroke-width="2" fill="none" stroke-linecap="round"/>` +
    `<circle cx="32" cy="40" r="2.1" fill="#1d6d92"/>`,
  akafox:
    `<circle cx="32" cy="32" r="30" fill="url(#avAka)"/>` +
    `<path d="M13 26 L17 9 L28 19 Z" fill="#e8563c"/>` +
    `<path d="M51 26 L47 9 L36 19 Z" fill="#e8563c"/>` +
    `<path d="M32 16 C45 16 52 27 52 36 C52 47 43 55 32 55 C21 55 12 47 12 36 C12 27 19 16 32 16 Z" fill="#ffd9b8"/>` +
    `<circle cx="25" cy="33" r="3" fill="#3d130a"/><circle cx="39" cy="33" r="3" fill="#3d130a"/>` +
    `<path d="M27 44 Q32 48 37 44" stroke="#3d130a" stroke-width="2" fill="none" stroke-linecap="round"/>` +
    `<circle cx="32" cy="40" r="2.1" fill="#c0242b"/>`,
  mortal:
    `<circle cx="32" cy="32" r="30" fill="url(#avMortal)"/>` +
    `<path d="M32 12 C46 12 52 24 52 35 C52 48 43 55 32 55 C21 55 12 48 12 35 C12 24 18 12 32 12 Z" fill="#c9c6dd"/>` +
    `<circle cx="23" cy="32" r="8.5" fill="#2a2340"/><circle cx="41" cy="32" r="8.5" fill="#2a2340"/>` +
    `<circle cx="23" cy="32" r="3.4" fill="#c0b6ff"/><circle cx="41" cy="32" r="3.4" fill="#c0b6ff"/>` +
    `<path d="M32 35 L28 45 L32 43 L36 45 Z" fill="#6f63a8"/>`,
  heuristic:
    `<circle cx="32" cy="32" r="30" fill="url(#avHeur)"/>` +
    `<path d="M32 11 L49 20 V39 L32 53 L15 39 V20 Z" fill="#e3f2e4" stroke="#2b6b45" stroke-width="2.4" stroke-linejoin="round"/>` +
    `<path d="M21 33 H30 V22 H34 V33 H43 V37 H34 V46 H30 V37 H21 Z" fill="#2b6b45"/>`,
  tsumogiri:
    `<circle cx="32" cy="32" r="30" fill="url(#avWood)"/>` +
    `<rect x="16" y="18" width="32" height="28" rx="6" fill="#d8bd8e" stroke="#8a6c44" stroke-width="2"/>` +
    `<circle cx="25" cy="30" r="3.2" fill="#5c4326"/><circle cx="39" cy="30" r="3.2" fill="#5c4326"/>` +
    `<rect x="25" y="38" width="14" height="2.6" rx="1.3" fill="#8a6c44"/>` +
    `<path d="M32 18 L32 10" stroke="#8a6c44" stroke-width="2.4" stroke-linecap="round"/>` +
    `<circle cx="32" cy="8.5" r="2.4" fill="#c0242b"/>`,
  other:
    `<circle cx="32" cy="32" r="30" fill="#2c3949"/>` +
    `<circle cx="32" cy="26" r="10" fill="#93a4b8"/>` +
    `<path d="M12 56 C14 43 23 38 32 38 C41 38 50 43 52 56 Z" fill="#93a4b8"/>`,
};

const AVATAR_DEFS =
  `<svg width="0" height="0" aria-hidden="true" style="position:absolute"><defs>` +
  `<linearGradient id="avHuman" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#1d5b7a"/><stop offset="1" stop-color="#0a2634"/></linearGradient>` +
  `<linearGradient id="avAka" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#6d2018"/><stop offset="1" stop-color="#2b0d0a"/></linearGradient>` +
  `<linearGradient id="avMortal" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#3a3358"/><stop offset="1" stop-color="#16131f"/></linearGradient>` +
  `<linearGradient id="avHeur" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#2f7d54"/><stop offset="1" stop-color="#123422"/></linearGradient>` +
  `<linearGradient id="avWood" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#4a3a24"/><stop offset="1" stop-color="#241a10"/></linearGradient>` +
  `</defs></svg>`;

export function mountAvatarDefs(root: HTMLElement): void {
  const holder = document.createElement("div");
  holder.className = "icon-defs";
  holder.innerHTML = AVATAR_DEFS;
  root.append(holder);
}

/** The avatar emblem for a seat kind, as an `<svg>` markup string. */
export function avatarMarkup(kind: SeatKind): string {
  const art = AVATAR_ART[kind] ?? AVATAR_ART.other;
  return `<svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">${art}</svg>`;
}
