# AkaFox Playground UI Redesign Specification (Majsoul / Tenhou Style)

> **Audience**: Frontend / Full-stack Agent maintaining `web/` and `src/akafox/playground/`.  
> **Scope**: Redesign the Playground Web UI (`web/src/*`) plus minor metadata extensions in `InteractiveTable` / `GameSession` so the interface looks and behaves like an authentic Japanese Riichi Mahjong client (**雀魂 Majsoul** / **天鳳 Tenhou** aesthetic), replacing the current generic dashboard layout.  
> **Non-Goal**: Do **not** alter RL/Arena engine semantics, ML action decoding (`action_to_event`), or existing HTTP/WebSocket contract compatibility (`tests/test_playground.py`, `tests/test_interactive_parity.py` must continue to pass).
>
> **Status**: Implemented. `web/src/tile_art.ts`, `icons.ts`, `views/table.ts`, `views/modals.ts` and the new `styles.css` replace the old dashboard; `sidebar.ts` was deleted. Backend additions are additive only (`players[].tehai_count` / `has_tsumo` in `interactive.rs`, `players[].melds_detail` in `session.py`), the wheel was rebuilt and both test suites still pass.

---

## 1. Critique of the Current Demo (Why It Needs a Redesign)

The backend (`InteractiveTable`, `GameSession`, `Advisor`, `ModelRegistry`, FastAPI + WebSocket) is solid and verified. However, the current `web/src/` frontend suffers from five major visual and ergonomic problems:

1. **Generic Admin Dashboard Layout ("AI Flavor")**:
   - The screen is split into a top toolbar (`topbar`), a permanent 372px right-hand sidebar (`sidebar`), and a bottom timeline scrubber (`timeline`).
   - Scores are duplicated in both `topbar` and inside `.table`.
   - The noisy `事件` (`feedPanel`) panel occupies precious screen space even though table animations/rivers already communicate game flow.
2. **Text-Only Mahjong Tiles (`web/src/tiles.ts`)**:
   - Tiles render as DOM `<span>` text (`一 / 萬`, `5 / 筒`, `3 / 索`, `白`) instead of authentic graphical Riichi Mahjong faces (circles for Pinzu, bamboo stalks & sparrow for Souzu, brush-style kanji for Manzu/Winds/Dragons, recessed frame for Haku `白`, glowing red-5 Akadora, and 3D ivory/teal bevels).
3. **Incorrect Riichi, River, and Meld Geometry (`web/src/views/table.ts`, `web/src/styles.css`)**:
   - **Riichi tile**: `.tile.riichi` only draws an orange border instead of **rotating the tile 90° sideways** inside the river.
   - **Side rivers**: `.river.sideways` uses an upright 6-column grid instead of rotating `±90°` / `180°` to face outward toward each seat.
   - **Melds (`副露`)**: Placed inline next to `.plate` instead of anchored at the **bottom-right corner of each player's area** (relative to that player's seat perspective). `ankan` shows 4 dimmed face-up tiles rather than `[back, face, face, back]`.
   - **Dora HUD**: Placed inside the center compass instead of the standard **top-left 5-slot dora rack** (face-up indicators + teal tile backs for unrevealed slots) alongside Riichi (`1000点`) and Honba (`100点`) sticks.
4. **Missing Standing Hands & Separate God View Panel**:
   - Opponents' closed standing hands (`立牌`) are not rendered on the Top/Left/Right table edges at all during normal play.
   - God View currently creates a redundant `.god-hand` dashed box *and* a separate `上帝視角` sidebar panel (`opponentHands` + `wallView`) instead of simply flipping the three opponents' standing table hands face-up **in place**.
5. **Scattered Functional Entry Points**:
   - Controls are fragmented across `topbar`, `sidebar`, and `timeline`. AI advisor results sit permanently in the sidebar rather than in a clean, on-demand translucent overlay.

---

## 2. Target Architecture & Screen Hierarchy

### 2.1 Single Main View + Optional Setup Portal
There are only **two screens**, with **zero persistent sidebars** during gameplay:

1. **Setup Portal (`setup` screen / modal)**:
   - Optional entry lobby (`web/src/views/setup.ts`) styled with the same dark-lacquer & gold Riichi aesthetic.
   - Lets the user configure 4 seats (Human / Model / Tsumogiri + seat winds/labels), game length (東風 / 半庄), AI speed, initial God View state, and optional fixed seed, then click **「进入牌桌 / 开始对局」**.
   - Accessible anytime from the table's **Top-Right Exit/Portal button (`🚪`)**.
2. **Table View (`game` screen — `100vw × 100vh`, `overflow: hidden`)**:
   - **100% full-viewport mahjong table**.
   - **Delete `feedPanel` (`事件`) completely** (remove `feedPanel` and its CSS; keep `ui.toast` only for transient system/error notices or brief round-end banners).
   - **Delete `topbar` and `timeline` footer bars** from the always-visible layout. All secondary settings, timeline rewind/undo/redo, seed management, and log export live inside the **Unified Top-Right Settings Modal**, with a tiny set of grouped edge triggers for frequent in-hand toggles.

---

## 3. Full Table Layout Blueprint (Majsoul Reference)

Below is the exact spatial layout for `16:9` / `16:10` desktop viewports (responsive scaling via CSS `clamp()` / viewport units so the whole table always fits inside `100vw × 100vh` with zero scrollbars):

```text
+-----------------------------------------------------------------------------------+
| [TOP-LEFT HUD]            [   TOP HAND (13/14 tiles: backs or face-up)   ]  [⚙][🚪]|
| +-------------------+                                  [Toimen Avatar]            |
| | [D1][B][B][B][B]  |   [Top Melds]                                               |
| | ━━●━━ x0  :::: x0 |   (Top-Left of Toimen's view)                               |
| | 友人场 · 四人半庄  |                                                             |
| +-------------------+            [Top River: 180° rotated, 6/row]                 |
|                                                                                   |
|  [Kamicha Avatar]      [Left River]      +-------------+      [Right River]       |
|  [Left Standing Hand]  (90° CW)          |  [東]  [北] |      (90° CCW)           |
|  (vertical 3D edge)                      |    25000    |                          |
|                                          |25000 東1局 2|                          |
|                                          |     余68    |          [Right Standing]|
|                                          |    25000    |          [Shimocha Avatar]|
|                                          |  [南]  [西] |                          |
|                                          +-------------+                  [🧠 AI] |
|  [Left Melds]                    [Bottom River: 0°, 6/row]                [↺] [↻] |
|  (Bottom-Left corner)                                                             |
|                                                                                   |
| [Edge Tab] [Viewer Avatar]   [ Viewer Hand (13 + tsumo) ]  [Action Buttons][Right |
| [和|鳴|神|提]                  (Bottom-Right Melds here ──▶)               Melds] |
+-----------------------------------------------------------------------------------+
```

### 3.1 Background & Table Material
- **Outer rail**: Subtle dark mahogany / deep burgundy-lacquer border frame (`~10-14px`) around the viewport edge.
- **Felt surface**: Deep rich ocean-teal / slate-jade gradient (`radial-gradient` from `#1f4f63` / `#193c4f` at center to `#0e2230` at corners), subtle traditional Seigaiha/temple watermark SVG at low opacity (`5-8%`) in the background (non-distracting, high contrast against ivory tiles).
- **Guideline lines**: Very faint diagonal corner lines radiating from the center octagonal well toward the four corners (like Majsoul's seating partition lines, `rgba(255,255,255,0.06)`).

---

## 4. Detailed Component Specifications

### 4.1 Top-Left HUD: Dora Rack, Riichi/Honba Sticks, Mode Label
Anchor `position: absolute; top: 12px; left: 14px;` inside a dark translucent wooden/gold-bordered frame (`background: rgba(12, 18, 26, 0.78); border: 1.5px solid rgba(212, 175, 106, 0.55); border-radius: 10px;`):
- **Row 1 — Fixed 5-Slot Dora Indicator Bar**:
  - Always render **5 slots** side-by-side (`gap: 3px`).
  - Indices `0 .. board.dora_indicators.length - 1`: render face-up graphic SVG tile (showing the indicator tile; hover tooltip shows `"宝牌指示牌 1s → 宝牌 2s"`).
  - Remaining slots up to index `4`: render **Majsoul-style teal tile back SVG**.
- **Row 2 — Tenbou Counters**:
  - **1,000-pt Riichi Stick SVG** (ivory rod with central crimson dot) + `× {board.kyotaku}`
  - **100-pt Honba Stick SVG** (ivory rod with 8 black dots in 2×4 grid) + `× {board.honba}`
- **Row 3 — Match Subtitle**:
  - Compact gold/cream text: `{board.length === 4 ? "四人东风" : "四人半庄"}` + optional `" · All Last"` pill when `board.is_all_last`.

---

### 4.2 Center Octagonal Compass & Scoreboard (`中间风板与计分板`)
Positioned dead center (`~196px × 196px` on desktop) between the four rivers, styled as a dark metallic/slate octagonal mechanical well (`#252c36` with crisp chamfered corners, subtle inner gold bevel, and drop shadow):

1. **Central Digital Display (`~88px × 88px` inner octagon/square)**:
   - **Round (`roundLabel`)**: `東1局` .. `南4局` / `西1局` in warm glowing amber-gold (`#f4c259`), bold, centered.
   - **Remaining Tiles (`tiles_left`)**: `余 {board.tiles_left}` in crisp pale ice-white (`#dce8f2`).
2. **4-Way Rotated Score Readouts (Inside the 4 compass edges)**:
   - Each player's current score (`board.scores[abs]`, e.g., `25000`) sits along their edge of the center well, rotated to face that seat:
     - `rel = 0` (Bottom / Viewer): `rotate(0deg)`
     - `rel = 1` (Right / Shimocha): `rotate(-90deg)`
     - `rel = 2` (Top / Toimen): `rotate(180deg)`
     - `rel = 3` (Left / Kamicha): `rotate(90deg)`
   - Optional transient delta badge (`+8000` green / `-8000` red) beside scores right after a `hora` / `ryukyoku` event!
3. **4 Corner Seat Wind Badges (`東 / 南 / 西 / 北`)**:
   - Placed at the 4 diagonal corners of the octagonal well following **counter-clockwise seat order** (matching `abs = (viewer + rel) % 4`!):
     - Bottom-Left corner: `rel = 0` (`seatWind(board, abs(0))`)
     - Bottom-Right corner: `rel = 1` (`seatWind(board, abs(1))`)
     - Top-Right corner: `rel = 2` (`seatWind(board, abs(2))`)
     - Top-Left corner: `rel = 3` (`seatWind(board, abs(3))`)
   - **Dealer (`東`, i.e., `abs === board.oya`)**: Highlighted with a **crimson-red badge (`#b82e2e`)** and gold border. Other winds sit in muted slate badges (`#1b2129`).
4. **Active Turn Glow Bar**:
   - The edge of the center well belonging to `state.actors` lights up with a **warm golden-amber progress/highlight strip** (`#f4be4f` + soft glow).
5. **Placed Riichi Sticks on the Well Perimeter**:
   - For each player `abs` with `board.players[abs].riichi_accepted === true`, display a crisp **1,000-pt Riichi stick SVG** along that seat's outer edge between the compass well and their discard river!

---

### 4.3 Four-Player Seat Account GUIs (`四家账号 GUI`)
Replace the old `.plate` pill with compact **Majsoul-style Player Badges**:

- **Structure of each Seat GUI**:
  - **Avatar Frame (`~54×54px` or `48×48px` rounded square)**: Double border (`#d7b46a` gold accent when active turn, `#3b4b5e` steel frame otherwise).
  - **Distinct Built-in SVG/Canvas Avatars by Seat Kind**:
    - `human`: Stylized blue/cyan Kitsune / Fox mascot avatar (referencing MapleFox!).
    - `akafox`: Stylized crimson-amber AkaFox emblem/character avatar.
    - `mortal`: Cool silver/violet mechanical owl/crest avatar for Mortal.
    - `tsumogiri`: Minimalist wooden automaton/dummy icon.
  - **Nameplate & Title Ribbon**:
    - Player name (`seat.label`, e.g., `MapleFox_`, `AkaFox-BC`, `Mortal v3`).
    - Below name: ornate slim **Title / Role Ribbon** (`人类玩家`, `MapleNet 21M`, `Mortal ONNX`, `自动摸切`).
    - Dynamic state badges on avatar corner:
      - `立直` fiery badge if `riichi_accepted` / `立直宣言` if `riichi_declared`.
      - When `god_view === true`, optionally show a tiny subtle `聽` / `N向` badge on the nameplate corner (no giant boxes!).
- **Screen Anchors**:
  - **Viewer (`rel = 0`, Bottom)**: Lower-left, slightly above/left of the viewer's hand (`left: ~14%` or anchored to the left end of the hand row).
  - **Kamicha (`rel = 3`, Left)**: Mid-upper left (`left: 16px`, above left standing hand).
  - **Toimen (`rel = 2`, Top)**: Upper-right of top standing hand (between top hand and top-right buttons).
  - **Shimocha (`rel = 1`, Right)**: Mid-upper right (`right: 16px`, outside right standing hand).

---

### 4.4 Authentic Graphical Riichi Mahjong Tiles (Inline SVG System)
Replace the text renderer in `web/src/tiles.ts` with a dedicated **`web/src/tile_art.ts`** module generating crisp inline `<svg>` artwork for **all 37 faces + tile back**:

1. **Physical 3D Tile Shell (CSS + SVG)**:
   - **Front Face**: Warm ivory face (`#fbf8ef` → `#efe8d8`), rounded corners (`radius: 4-6px`), subtle inner highlight border, and a **3D bottom/top thickness bevel** (Majsoul style: a cool slate-teal or jade base lip `#2c7388` / `#205668` on the bottom or top edge depending on standing vs flat table tiles, plus soft drop shadow).
   - **Tile Back (`back: true`)**: Majsoul-style rich cerulean-teal backing (`#2a7396` → `#1b4d68`) with a subtle engraved geometric motif and 3D ivory side/bottom rim.
   - **Size Tiers**:
     - `hand-lg`: Viewer's interactive bottom hand (`~50×70px`, responsive with `clamp()`).
     - `river`: Table discard tiles (`~30×42px` on 1080p, scaling down gracefully on smaller screens).
     - `meld`: Meld tiles (`~28×38px`).
     - `opp-top` / `opp-side`: Opponent standing hands (`~28×40px` top; `~32×22px` perspective side tiles).
     - `dora`: Top-left HUD dora slots (`~28×38px`).
2. **All 37 Tile Faces (Vector Art, 0 External Dependencies)**:
   - **Manzu (`1m`..`9m`, `5mr`)**:
     - Traditional brush/mincho kanji digits (`一 二 三 四 五 六 七 八 九`) stacked above `萬` (`#1d242b` digit + `#b9231f` crimson `萬` — note: in Majsoul's screenshot, digits are crisp dark ink and `萬` is deep crimson `#a82020`, whereas `5mr` renders both digit and `萬` in vivid crimson `#d62828` with optional tiny gold spark/red dot!).
   - **Pinzu (`1p`..`9p`, `5pr`)**:
     - Authentic circle geometry with concentric rings & petal/dot patterns:
       - `1p`: Large ornate flower/compass circle (`#c83228` + `#20588c` + `#2e8540` accents).
       - `2p`..`9p`: Exact standard mahjong pip layouts in deep navy `#1e4f82` + crimson `#c4302b` + emerald `#257a40` accents (`2p`, `4p` navy; `3p` diagonal navy-red-navy or green-red-navy; `5p` four navy corners + center red/navy; **`5pr` all 5 circles crimson `#d62828` or bright red with white highlight**).
   - **Souzu (`1s`..`9s`, `5sr`)**:
     - `1s`: Classic **sparrow / peacock** SVG illustration (emerald `#257a40` + crimson `#c4302b` tail/crest).
     - `2s`..`9s`: Segmented bamboo stalks with central knot (`#257a40` emerald; `8s` symmetric M/W-joined stalks; `5s` has center crimson stalk in some sets or emerald in all; **`5sr` all 5 stalks vivid crimson `#d62828`**).
   - **Honors (`E, S, W, N, P, F, C`)**:
     - `E, S, W, N`: Crisp calligraphy serif kanji `東 南 西 北` in deep charcoal ink `#1c2228`.
     - `P` (`白`): **Authentic blank ivory face** with subtle ultra-faint inner rectangular bevel border (like real Japanese Riichi `白`, optionally a faint setting for "框线白板" vs pure blank).
     - `F` (`發`): Rich emerald calligraphy `發` (`#1f7a3f`).
     - `C` (`中`): Rich crimson calligraphy `中` (`#c82424`).
3. **Overlay Annotations (only when enabled)**:
   - **AI Probability Heatmap / Badge**: When the viewer enables "手牌 AI 提示" (or when AI Advisor is active), show a slim compact percentage pill (`34%`) or subtle top/bottom heat bar on playable hand tiles — never obscuring the tile artwork!

---

### 4.5 Four Standing Hands & In-Place God View (`四家立牌 & 原地明牌`)
This directly fulfills:
> *"四家场上手牌需要也像雀魂一样显示在场上（这里的意思不是亮出手牌），立在各家的面前，只是本家看不到。（上帝视角打开与关闭，只是另外三家的场上手牌到底是不是明牌，不要单独做一个界面）"*

1. **Viewer (`rel = 0`, Bottom)**:
   - Always visible at bottom center (`13` closed tiles sorted + `14px` gap + `self_tsumo` drawn tile on the right when `board.tsumo_actor === board.viewer`).
   - Playable tiles lift smoothly upward on hover (`translateY(-10px)`) and submit on click.
   - Right above left end of viewer's hand: ultra-clean compact pill (`聽牌 · 待 三萬 六萬` or `1向聽`, plus red `振聽` tag if true).
2. **Three Opponents (`rel = 1` Right, `rel = 2` Top, `rel = 3` Left)**:
   - Always render their standing hand tiles directly in front of each seat's table edge!
   - **Exact Tile Count (`hand_count` & `has_tsumo`)**:
     - Even when `god_view === false`, render the **exact number of closed tiles** (`13 - 3 * melds`, plus `+1` slightly separated if that opponent currently holds a drawn/called tile before discarding!).
     - *(See Section 6 for the 6-line Rust `InteractiveTable::snapshot_json` addition to expose `hand_count` and `has_tsumo` safely without leaking tile identities).*
   - **Orientation & Perspective**:
     - **Top (`rel = 2`)**: Horizontal row along top center.
       - `god_view = false`: Teal 3D standing tile backs (like Majsoul screenshot).
       - `god_view = true`: **Same tiles flip in-place to face-up SVG tiles** (upright or slight 180°/0° — **keep them upright `0°` when God View is on** so the human spectator can read Toimen's hand effortlessly without straining their neck!). Highlight `waits` tiles with a soft gold rim.
     - **Left (`rel = 3`)**: Vertical column along left rail (`flex-direction: column`).
       - `god_view = false`: Perspective side tile backs angled/stacked cleanly along the left wall rail (matching Majsoul's left wall!).
       - `god_view = true`: **Flip in-place** to face-up compact tiles stacked vertically (rotated `90deg` facing center, or clean readable mini-tiles arranged in a neat vertical column with exact `width`/`height` layout slots).
     - **Right (`rel = 1`)**: Vertical column along right rail (`flex-direction: column-reverse` or bottom-to-top).
       - `god_view = false`: Perspective side tile backs along the right wall rail.
       - `god_view = true`: **Flip in-place** to face-up compact tiles along the right edge (`-90deg` or clean vertical stack).
   - **No Separate God View Panel**:
     - Completely remove `godPanel`, `opponentHands`, and `.god-hand` dashed boxes.
     - *(Optional power-user bonus)*: If the user still wants to inspect remaining `yama` (牌山) / `ura_indicators` (里宝牌) when God View is ON, put a small collapsible button **「牌山/里宝」** inside the **Settings Modal** or inside a secondary tab of the **AI 参谋 overlay** — **never** on the main table surface!

---

### 4.6 Discard Rivers (`牌河`) & Rotated Riichi Tiles (`立直牌横置`)
1. **4-Way Oriented 6-Column Rivers**:
   - Render each river inside its own local-coordinate container (`6` tiles per row, up to 3 rows; tiles 19+ continue on row 3 horizontally):
     - **Bottom (`rel = 0`)**: Upright (`0deg`), rows grow downward away from center.
     - **Right (`rel = 1`)**: Local grid rotated `-90deg` around its anchor next to the right edge of the center well, so discs grow rightward away from center and read bottom-to-top from the viewer's perspective (left-to-right from Shimocha's perspective!).
     - **Top (`rel = 2`)**: Local grid rotated `180deg`, rows grow upward away from center and read right-to-left from the viewer's perspective (left-to-right from Toimen's perspective!).
     - **Left (`rel = 3`)**: Local grid rotated `+90deg`, rows grow leftward away from center and read top-to-bottom from the viewer's perspective (left-to-right from Kamicha's perspective!).
2. **Called Tiles (`item.called !== null`)**:
   - In standard Riichi Mahjong / Majsoul, tiles called by another player (`chi`/`pon`/`daiminkan`) are physically taken out of the discarder's river.
   - **Default**: Filter out items with `item.called !== null` so the river stays gap-free (note: if the `is_riichi` tile itself was called, remember `libriichi` transfers `is_riichi` onto the next discard if needed; if a filtered item had `is_riichi`, fall back cleanly by carrying the sideways flag to the next non-called tile in that river!).
   - Add an optional toggle in Settings: `"显示被鸣走牌阴影"` (default `false`) for analysis/debugging.
3. **Sideways Riichi Tile (`item.is_riichi === true`) — Crucial CSS Layout Rule**:
   - Do **not** merely apply `transform: rotate(90deg)` on `.tile` (CSS transforms don't affect flex/grid box flow, which causes a rotated `30×42` tile to collide with neighbors!).
   - Instead, wrap every river tile in a **`.river-slot`** inside a `flex-wrap` 6-tile row (3 rows stacked vertically in local space):
     - Normal tile slot: `width: W; height: H;` (e.g., `28px × 38px`).
     - Riichi tile slot (`item.is_riichi`): `width: H; height: W;` (`38px × 28px`, aligned `align-self: flex-end` so its bottom baseline matches standing river tiles), and center the SVG tile inside rotated `-90deg`! That guarantees zero overlap and exact real-world tabletop spacing!
4. **Tsumogiri Highlight**:
   - Provide a Settings toggle `"区分摸切/手切"` (default: **subtle dim/cool tint** on `!item.is_tedashi`, matching Tenhou analysis mode; can be turned off for pure Majsoul live look).

---

### 4.7 Melds (`副露牌放在各家右下角`)
Each player's open melds (`fuuro` + `ankan`) sit in the **bottom-right corner relative to that player's seat perspective**, growing from right-to-left (just like real mahjong & Majsoul):

| Seat (`rel`) | Facing Direction | Screen Position (that seat's "bottom-right") | Meld Rotation |
| :--- | :--- | :--- | :--- |
| `0` (Viewer / Bottom) | Upward (`0°`) | **Bottom-Right** (to the right of viewer's hand) | `0°` |
| `1` (Shimocha / Right) | Leftward (`-90°`) | **Top-Right** corner (above right standing hand / right rail) | `-90°` |
| `2` (Toimen / Top) | Downward (`180°`) | **Top-Left** corner (to the left of top standing hand) | `180°` |
| `3` (Kamicha / Left) | Rightward (`+90°`) | **Bottom-Left** corner (below left standing hand / left rail) | `+90°` |

- **Ankan (`暗杠`)**: Render 4 tiles as `[back, face, face, back]` (outer two face-down teal tile backs, inner two face-up).
- **Chii / Pon / Daiminkan / Kakan**:
  - Rotate the called tile **90° sideways** in its slot (placed left/middle/right depending on `from_rel` = `kamicha` / `toimen` / `shimocha`, with `kakan` stacking the 4th tile above the sideways pon tile!).
  - *(See Section 6 on exposing meld caller metadata `melds` cleanly from `GameSession` / `InteractiveTable` event log so `from_rel` & `called_tile` are 100% accurate!).*

---

### 4.8 Human Action Call Buttons (Floating Right-Bottom Context Bar)
- Remove the permanent `.actionbar` footer row ("等待 XX 行动…" idle banner).
- **Only appear when `state.human_turn` has legal non-discard actions** (`和了 / 立直 / 碰 / 吃 / 槓 / 九種九牌 / 過`):
  - Float cleanly directly above the **right side of the viewer's hand** (`bottom: ~96px; right: ~120px`), with bold Majsoul-style glowing call buttons (`和了` blazing crimson-gold, `立直` fiery orange, `吃/碰/槓` emerald/cobalt, `過` sleek dark slate).
  - If there are multiple `chi` or `kan` combinations, show compact inline mini-tile previews inside/above the chosen call button on hover so the human immediately knows which tiles will be consumed!

---

## 5. Consolidated Entry Points & Overlays (功能收拢与半透明AI浮窗)

Directly fulfills:
> *"统一一个大设置放在页面右上角，然后部分小设置也收集起来放到各自的小入口... 事件面板可以整个删除；与AI决策相关的面板可以单独做一个入口，打开之后半透明覆盖在屏幕中间。"*

### 5.1 Entry Point Map (Only 4 Clean Entry Areas on the Table)

1. **Top-Right Corner (`[⚙ 设置]` + `[🚪 门户]`)**:
   - **`⚙` Unified Settings Modal (`settingsOpen` state)**:
     Centered dark-glass modal (`rgba(14, 20, 28, 0.88)`, `backdrop-filter: blur(12px)`) organized into 3 neat sections:
     - **对局控制**: AI 出牌速度 (`即时 / 快速 / 正常 / 慢速`), 上帝视角开关 (`G`), 手牌 AI 提示开关, 区分摸切与手切开关, 显示被鸣走牌阴影开关。
     - **自动化与辅助**: 自动和了开关, 不鸣牌 (鸣き無し) 开关。
     - **复盘与牌谱工具**:
       - `◀ 悔棋 (U)` / `重做 ▶ (R)` + **时间轴步数滑块 (`第 step 步`)** (moved here from the removed bottom footer!).
       - `牌山种子` display + 1-click Copy button.
       - `导出 MJAI 牌谱` button.
       - *(When `god_view` is ON)* collapsible mini-section showing **牌山顺序 (`yama`) / 岭上 / 里宝牌指示牌** for deep debugging without cluttering the table!
   - **`🚪` Exit / Portal Button**: Returns to Setup Portal (`backToSetup()`), or opens a confirmation if a game is mid-progress.

2. **Left-Edge Vertical Quick Strip (`理和鳴切` style compact dock)**:
   - Sleek narrow vertical tab tucked along the lower-left edge (`left: 0; bottom: 130px;`), holding 4 tiny 1-click icon/char toggles:
     - `和`: 自动和了 (`autoAgari`)
     - `鳴`: 不鸣牌 (`muted`)
     - `神`: 上帝视角 (`god_view`, flips opponent table hands in place!)
     - `示`: 手牌 AI 概率提示 (`showHandHints` — toggles the mini `%` heat/caption on viewer hand tiles)
   - Collapsed/compact footprint (`~34px` wide) so it never covers tiles or avatars.

3. **Right-Edge AI Decision Entry (`🧠 AI 参谋`) + Mini Replay Entry (`↺` / `↻`)**:
   - **Primary Button**: Circular/rounded-square glowing button on the mid-right edge (`right: 14px; top: 52%;`, mirroring Majsoul's emote button position) labeled `AI` / neural icon (plus subtle active indicator dot when advisor models are enabled, hotkey `A`).
   - Clicking opens the **AI Decision & Belief Translucent Center Overlay** (Section 5.2).
   - Just below it (optional compact `36×36px` pair): `↺ 悔棋` & `↻ 重做` quick buttons (since RL playground users frequently test alternative discards!). Keeping them as small translucent icon buttons tucked cleanly on the edge preserves zero-clutter table balance while keeping 1-click undo handy.

4. **Top-Right / Center Toast & Round End Overlay (Optional polish)**:
   - When `last_events` contains `hora` or `ryukyoku`, briefly display a sleek translucent center ribbon (`自摸 / 荣和 / 流局` + point deltas) that auto-fades or dismisses on click, instead of logging text into an Event sidebar.

### 5.2 AI Decision & Belief Translucent Center Overlay (`居中半透明浮窗`)
Triggered by clicking the **`🧠 AI 参谋`** entry (or pressing `A`):
- **Backdrop & Card**:
  - `position: fixed; inset: 0; z-index: 50;` with subtle translucent dim (`rgba(5, 10, 16, 0.35)` — **table stays clearly visible underneath!**) and click-outside-to-close.
  - Centered floating card (`width: min(740px, 92vw); max-height: 78vh; overflow-y: auto;`), styled with frosted dark glass (`background: rgba(14, 21, 30, 0.80); backdrop-filter: blur(14px); border: 1px solid rgba(212, 175, 106, 0.45); border-radius: 16px; box-shadow: 0 24px 64px rgba(0,0,0,0.65);`).
- **Contents**:
  1. **Header**: `"AI 决策参谋 · 多模型对比"` + master On/Off toggle + Close (`×`) button.
  2. **Model Selector Chips**: Select up to 4 models (`AkaFox` checkpoints / `Mortal`).
  3. **Decision Distribution Comparison Grid**:
     - Side-by-side cards for each selected model showing its Top-K actions **with miniature SVG tile icons** (not just `"打 五筒"` text!) + horizontal probability bars + argmax badge.
     - **Consensus & Divergence Bar**: Highlights consensus action, agreement %, and largest model disagreements (`分歧最大`).
  4. **Opponent Belief Head Readout (读牌面板)**:
     - Shown for AkaFox models (`model.belief !== null`):
     - 3 rows (Shimocha / Toimen / Kamicha) showing predicted **Tenpai %** progress bar + top predicted wait **SVG tile chips** with probability.
     - When `god_view === true`, highlights hits in gold (`命中真实待牌`) and displays actual opponent shanten alongside predicted Tenpai %.

---

## 6. Minor Backend / Rust Enhancements Needed for Visual Fidelity

The existing Python & Rust backend already supplies ~95% of required data. To support closed opponent hand tile counts and accurate meld tile rotation without breaking any existing tests, make these **two additive-only** changes:

### 6.1 `InteractiveTable::snapshot_json` (`third_party/Mortal/libriichi/src/arena/interactive.rs`)
Inside `snapshot_json(&self, reveal_hidden: bool, viewer: u8)`:
- Public table knowledge includes how many closed tiles each seat holds and whether they are currently holding a newly drawn/called tile (`14 - 3M` vs `13 - 3M`).
- Loop `i in 0..4` and attach two non-secret fields to `snap["players"][i]`:
  - `"tehai_count"`: `states[i].tehai().iter().sum::<u8>()` (integer `1..=14`, zero tile identity leaked!)
  - `"has_tsumo"`: `(tehai_count % 3 == 2)` (boolean — true when that player just drew or called and is about to discard, so the UI renders a small gap before the 14th/last standing tile!).
- Update `patches/libriichi-interactive-table.patch` and rebuild the `libriichi` wheel, then re-run `tests/test_interactive_parity.py`.

### 6.2 Rich Meld Metadata in `GameSession` (`src/akafox/playground/session.py`)
`libriichi`'s `fuuro_overview` currently stores only `[tile_strings]` per meld without `from_who` / `called_tile`.
- Inside `GameSession` (`client_state()`), maintain or derive per-player open melds from the current kyoku's mjai event stream (`opening_events` + `events_log` after the latest `start_kyoku`):
  - Add an optional `"melds_detail"` array alongside existing `"players[i].fuuro"` / `"ankan"` (keep `"fuuro"` and `"ankan"` untouched for backward compatibility!):
    ```json
    {
      "type": "chi" | "pon" | "daiminkan" | "kakan" | "ankan",
      "tiles": ["3m", "4m", "5mr"],
      "called": "4m",
      "from_rel": 3   // 1=shimocha (right), 2=toimen (top), 3=kamicha (left), null=ankan
    }
    ```
  - This allows the frontend to rotate the exact called tile sideways (`from_rel === 3` → leftmost tile rotated, `from_rel === 2` → middle tile rotated, `from_rel === 1` → rightmost tile rotated) and stack `kakan` tiles cleanly!

---

## 7. Implementation Checklist & Verification Plan

1. **Backend & Rust Patch (Additive)**:
   - Update `interactive.rs` (`tehai_count`, `has_tsumo`), refresh `patches/libriichi-interactive-table.patch`, rebuild `libriichi` into `a1` Python environment.
   - Add `melds_detail` derivation in `src/akafox/playground/session.py` (using current kyoku mjai events) and extend `web/src/types.ts`.
2. **SVG Tile & Icon System**:
   - Create `web/src/tile_art.ts` covering all 37 Riichi tile faces (`1m..9m, 5mr, 1p..9p, 5pr, 1s..9s, 5sr, E, S, W, N, P, F, C`) + Majsoul teal tile back + 1000/100 tenbou SVGs + 4 seat avatar SVGs.
   - Refactor `web/src/tiles.ts` to render 3D beveled SVG tiles + rotated slot wrappers (`.river-slot.riichi`, `.meld-tile.called`, `.opp-tile.back`).
3. **Table-First View & Consolidated Overlays**:
   - Rewrite `web/src/views/table.ts`, `web/src/views/game.ts`, and `web/src/styles.css` to implement the Majsoul table geometry (Top-Left 5-dora HUD, Center octagonal compass + rotated scores + wind badges + active edge bar + placed riichi sticks, 4 standing hands with in-place God View flip, bottom-right melds, 4-way rivers with rotated riichi tiles, floating call action buttons).
   - Delete `sidebar.ts` event feed (`feedPanel`) and move settings/timeline/seed/export into a unified Top-Right **Settings Modal** (`web/src/views/modals.ts`) + **Left Quick Strip** + **Centered Translucent AI Advisor Overlay** (`A` hotkey / right-edge button).
   - Polish `web/src/views/setup.ts` into a cohesive lobby/portal screen matching the table's theme.
4. **Build & Verification**:
   - Run `npm run build` in `web/` (`tsc --noEmit && vite build`) to ensure bundle outputs cleanly into `src/akafox/playground/static/`.
   - Run `D:\Miniconda\Miniconda\envs\a1\python.exe tests\test_interactive_parity.py` and `tests\test_playground.py` to confirm zero regressions.
   - Start `scripts/run_playground.py` and visually inspect at `1920×1080` and `1280×720`:
     - Verify 5-slot dora HUD, rotated riichi discard spacing (no overlap), 4-corner melds (`ankan` = `[back, face, face, back]`), standing opponent hands flipping in place on `G` toggle, centered translucent AI Advisor modal, and Settings modal with undo/timeline/export.
