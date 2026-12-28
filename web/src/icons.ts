/** Icons and tenbou emblems.
 *
 * UI icons are rendered strictly via the official `lucide` package (no
 * hand-drawn inline SVG paths). Tenbou sticks (riichi / honba) remain small
 * domain graphics for the mahjong table.
 */

import {
  ArrowLeft,
  ArrowRight,
  BarChart3,
  Bot,
  Box,
  Calculator,
  Check,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  Cpu,
  ExternalLink,
  Eye,
  History,
  LogOut,
  PanelRight,
  Pause,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  Scale,
  Search,
  Settings,
  Shield,
  SkipBack,
  SkipForward,
  Sparkles,
  Star,
  Swords,
  Trash2,
  TrendingUp,
  Trophy,
  Upload,
  User,
  X,
  Zap,
  createElement,
  type IconNode,
} from "lucide";

export type SeatKind = "human" | "akafox" | "mortal" | "heuristic" | "tsumogiri" | "other";

export function lucideEl(icon: IconNode, size = 18, strokeWidth = 1.9, className?: string): SVGElement {
  const attrs: Record<string, string | number> = {
    width: size,
    height: size,
    "stroke-width": strokeWidth,
    "aria-hidden": "true",
  };
  if (className) attrs.class = className;
  return createElement(icon, attrs);
}

export function lucideSvg(icon: IconNode, size = 18, strokeWidth = 1.9): string {
  return lucideEl(icon, size, strokeWidth).outerHTML;
}

// Re-export icons used by views and the shared shell.
export {
  ArrowLeft,
  ArrowRight,
  BarChart3,
  Bot,
  Box,
  Calculator,
  Check,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  Cpu,
  ExternalLink,
  Eye,
  History,
  LogOut,
  PanelRight,
  Pause,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  Scale,
  Search,
  Settings,
  Shield,
  SkipBack,
  SkipForward,
  Sparkles,
  Star,
  Swords,
  Trash2,
  TrendingUp,
  Trophy,
  Upload,
  User,
  X,
  Zap,
};

// Backwards-compatible string helpers backed by Lucide.
export const doorIconSvg = (size = 19): string => lucideSvg(LogOut, size, 1.8);
export const helpIconSvg = (size = 18): string => lucideSvg(CircleHelp, size, 1.8);
export const trashIconSvg = (size = 16): string => lucideSvg(Trash2, size, 1.8);
export const gearIconSvg = (size = 18): string => lucideSvg(Settings, size, 1.8);
export const pauseIconSvg = (size = 18): string => lucideSvg(Pause, size, 1.9);
export const playIconSvg = (size = 18): string => lucideSvg(Play, size, 1.9);
export const logOutIconSvg = (size = 18): string => lucideSvg(LogOut, size, 1.8);
export const arrowLeftIconSvg = (size = 18): string => lucideSvg(ArrowLeft, size, 2);

/** 1,000-point riichi stick: ivory rod with a single crimson centre dot. */
export function riichiStickSvg(width = 40): string {
  const height = Math.round((width * 10) / 44);
  return `<svg viewBox="0 0 44 10" width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg">
    <rect x="0.6" y="1.4" width="42.8" height="8" rx="4" fill="#b7ae9c"/>
    <rect x="0.6" y="0.6" width="42.8" height="7.6" rx="3.8" fill="#faf7f0" stroke="#c8bfa9" stroke-width="0.6"/>
    <rect x="3" y="1.4" width="38" height="2" rx="1" fill="#ffffff" opacity="0.9"/>
    <circle cx="22" cy="4.4" r="2.25" fill="#d92626"/>
    <circle cx="21.25" cy="3.65" r="0.65" fill="#ff9e9e" opacity="0.85"/>
  </svg>`;
}

/** 100-point honba stick: opaque ivory rod with eight black dots in a compact 4x2 grid. */
export function honbaStickSvg(width = 34): string {
  const height = Math.round((width * 10) / 44);
  let dots = "";
  for (let row = 0; row < 2; row += 1) {
    for (let col = 0; col < 4; col += 1) {
      dots += `<circle cx="${17.5 + col * 3.0}" cy="${3.2 + row * 2.4}" r="0.85" fill="#182028"/>`;
    }
  }
  return `<svg viewBox="0 0 44 10" width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg">
    <rect x="0.6" y="1.4" width="42.8" height="8" rx="4" fill="#b7ae9c"/>
    <rect x="0.6" y="0.6" width="42.8" height="7.6" rx="3.8" fill="#faf7f0" stroke="#c8bfa9" stroke-width="0.6"/>
    <rect x="3" y="1.4" width="38" height="2" rx="1" fill="#ffffff" opacity="0.9"/>
    ${dots}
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

/** Kept as a no-op hook for backwards compatibility (avatars no longer use custom SVG defs). */
export function mountAvatarDefs(_root: HTMLElement): void {
  // No-op: avatars use clean Lucide icons and an AkaFox SVG slot.
}

const AVATAR_META: Record<SeatKind, { icon: IconNode; bg: string; fg: string; border: string; label: string }> = {
  human:     { icon: User,     bg: "#172554", fg: "#93c5fd", border: "rgba(147,197,253,0.4)", label: "Human" },
  akafox:    { icon: Sparkles, bg: "#10242e", fg: "#ff9b8a", border: "rgba(224,82,61,0.58)",  label: "AkaFox" },
  mortal:    { icon: Bot,      bg: "#26203d", fg: "#c4b5fd", border: "rgba(196,181,253,0.4)", label: "Mortal" },
  heuristic: { icon: Cpu,      bg: "#122b1e", fg: "#86efac", border: "rgba(134,239,172,0.38)", label: "Heuristic" },
  tsumogiri: { icon: Box,      bg: "#27272a", fg: "#a1a1aa", border: "rgba(161,161,170,0.35)", label: "Tsumogiri" },
  other:     { icon: Box,      bg: "#1e293b", fg: "#94a3b8", border: "rgba(148,163,184,0.35)", label: "Model" },
};

/** Clean Lucide-based seat avatar markup with the official AkaFox SVG emblem. */
export function avatarMarkup(kind: SeatKind): string {
  const m = AVATAR_META[kind] ?? AVATAR_META.other;
  const inner =
    kind === "akafox"
      ? `<img src="${import.meta.env.BASE_URL}akafox-logo.svg" alt="AkaFox" draggable="false" style="width:86%;height:86%;object-fit:contain;display:block;pointer-events:none;" />`
      : lucideSvg(m.icon, 20, 1.9);
  return (
    `<div data-avatar-kind="${kind}" title="${m.label}" ` +
    `style="width:100%;height:100%;border-radius:10px;display:flex;align-items:center;justify-content:center;` +
    `background:${m.bg};color:${m.fg};border:1px solid ${m.border};box-sizing:border-box;">` +
    `${inner}</div>`
  );
}
