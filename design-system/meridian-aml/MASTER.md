# Meridian AML — Design System Master (`The Mineral Ledger`)

> Derived using `ui-ux-pro-max` + `unslop` (by Damir Sokolovsky, CC BY 4.0) + Mineral Ledger brand direction.

## Direction (5 Lines)
- **Product:** Meridian AML helps financial institutions, compliance teams, and engineers turn millions of raw transactions into prioritized, explainable investigations using full-data machine learning without Spark clusters.
- **Character:** Editorial, composed, forensic.
- **World:** Limestone ledgers, oxidized copper instruments, deep mineral ink, archival financial broadsheets.
- **Moments:** (1) Editorial split hero featuring a coded live transaction-flow preview from real `test_alerts.parquet` records; (2) Interactive Case Investigation relationship graph where complex account flows unfold cleanly.
- **Signature:** Quiet hairline rules paired with small monospace burnished-copper index numerals (`01`, `02`, `03`…) anchoring major sections and workflow steps.

## Dual-Theme Color Tokens (WCAG 2.2 AA/AAA Verified)

### Light Theme — Warm Limestone (`data-theme="light"`)
| Token | Hex | Contrast / Role |
| --- | --- | --- |
| `--bg-canvas` | `#F7F5EF` | Paper White main canvas |
| `--bg-band` | `#E9E3D5` | Warm Limestone alternating editorial band |
| `--bg-sidebar` | `#EFEADF` | Quiet archival rail |
| `--bg-card` | `#FCFBF7` | Raised ledger surface |
| `--bg-raised` | `#E4DDD0` | Input / subtle active step |
| `--text-primary` | `#293330` | Forest Charcoal (**11.96:1** on Paper White) |
| `--text-secondary` | `#485450` | Moss Slate (**7.24:1** on Paper White) |
| `--text-muted` | `#5C6662` | Archive Muted (**5.45:1** on Paper White) |
| `--accent` | `#173D3A` | Deep Mineral Teal (**10.91:1** on Paper White) |
| `--accent-fg` | `#F7F5EF` | Paper White text on Deep Mineral Teal (**10.91:1**) |
| `--highlight` | `#B46F50` | Burnished Copper (borders, chart highlight, decorative) |
| `--highlight-ink` | `#965336` | Burnished Copper ink (**5.37:1** text on Paper White) |
| `--sand` | `#C5B99F` | Weathered Sand secondary rule / chart muted |
| `--lichen` | `#A4A88A` | Muted Lichen neutral accent |
| `--positive` | `#1E5B43` | Deep Muted Green (**7.32:1**) |
| `--warning` | `#7D5112` | Restrained Amber (**6.30:1**) |
| `--critical` | `#8F2D27` | Muted Terracotta / Oxblood (**7.49:1**) |

### Dark Theme — Forest Obsidian (`data-theme="dark"`)
| Token | Hex | Contrast / Role |
| --- | --- | --- |
| `--bg-canvas` | `#151B19` | Deep Mineral Obsidian canvas |
| `--bg-band` | `#101513` | Deepest mineral band |
| `--bg-sidebar` | `#0F1412` | Quiet dark rail |
| `--bg-card` | `#1B2320` | Raised slate ledger surface |
| `--bg-raised` | `#242E2A` | Input / active step |
| `--text-primary` | `#EFECE3` | Warm Chalk (**14.78:1** on canvas) |
| `--text-secondary` | `#B0B8B3` | Sage Mist (**8.61:1**) |
| `--text-muted` | `#8E9994` | Stone Slate (**5.93:1**) |
| `--accent` | `#7EB5AC` | Mineral Patina (**7.56:1** on canvas, `#101816` fg **7.81:1**) |
| `--highlight` | `#D69473` | Burnished Copper Patina (**6.94:1**) |
| `--positive` | `#6EB89B` | Mineral Sage |
| `--warning` | `#D4A459` | Warm Ochre |
| `--critical` | `#DA7268` | Soft Terracotta |

## Typography
- **Display Serif (headlines & brand mark only):** `Newsreader` (400 / 500, tight `-0.025em` at display sizes ≥ 40px)
- **Interface Sans:** `Instrument Sans` (400 / 500 / 600, body `14px–15px`, line-height `1.55`)
- **Data / Code / IDs:** `IBM Plex Mono` (400 / 500, `tabular-nums` on every metric/table figure)
- **Rules:** Sentence case everywhere; zero italic emphasis; zero 700–900 headings; zero negative letter-spacing under `16px`; zero trailing periods on labels/buttons/headlines.

## Layout & Anti-Slop Rules
- **Spacing:** Strict `4px` scale (`4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96`).
- **Radii (nested discipline):** Tags/inputs `6px`, buttons `8px`, cards/panels `10px–12px`, zero pill-soup.
- **No Slop:** Zero neon, zero purple/bright blue/cyan, zero gradient text, zero hue gradients, zero colored glows, zero emoji icons, zero looping pulse animations.
- **Motion:** Single easing curve `cubic-bezier(0.22, 1, 0.36, 1)`; `transform` & `opacity` only; press `scale(0.98)`; `prefers-reduced-motion: reduce` honored globally.
- **Icons:** `lucide-react` exclusively, `16px`–`18px`, stroke `1.5`, color inherited from text role.
- **Accessibility:** WCAG 2.2 AA — semantic landmarks, skip-link, keyboard focus rings (`2px solid var(--accent)`), `aria-live` error summaries, screen-reader labels on every icon button, color never sole indicator.
