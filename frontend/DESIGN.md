# Design brief

DrowsyFusion is a measuring instrument, not a product page. The reader is one
person at a desk: the author during a measurement, an examiner looking at a
result. Every screen answers one question first and shows its evidence below.

## Look

- **Calm, clinical, scientific.** Dark by default (measurements often run in
  dim rooms and the camera image should be the brightest thing), light theme
  for print and projectors. Flat panels, hairline borders, no shadows, no
  gradients, no decoration.
- **One accent** (ice blue) for what can be operated: links, sliders, the
  primary button, the focus ring. It never encodes data.

| Token | Dark | Light | Use |
|---|---|---|---|
| ground / panel / raised | `#0d1217` / `#141a21` / `#1d252e` | `#f3f5f7` / `#ffffff` / `#eaeef2` | page / card / control |
| line | `#2b3540` | `#d3dae1` | hairlines, chart grid |
| ink / soft | `#e8edf2` / `#9fadbb` | `#17202a` / `#51606f` | text / secondary text (both at least 4.5:1 on a panel) |
| accent | `#8fb8e8` | `#24588f` | operable elements only |

## Colour of data

- **Drowsiness level**: green, yellow, red. Always a chip or the gauge with
  an icon *and* the word, never a bare colour and never a line in a chart.
  Charts mark the level limits as labelled threshold lines in neutral ink.
- **Fusion approaches**: the six hues of the thesis figures, so that an
  approach has the same colour on paper and on screen. The dark theme uses
  darker steps of the same hues (checked: lightness band, chroma, colour
  vision deficiency, contrast at least 3:1). Two of the hues lie near green
  and amber; approaches are therefore always named as well.
- **Features**: their own six-step order, used only for contributions, in the
  fixed order of the feature table.
- Selected parameters are drawn filled, default parameters hollow, as in the
  thesis.

## Type and space

Inter for text, JetBrains Mono for identifiers. Tabular numerals everywhere,
so a changing value does not move its neighbours. Base 15 px, line height
1.5; the only large size is the index itself. 4 px grid, 16 px inside and
between cards; content uses the full width up to 1720 px.

## Motion

Values change without animation in charts that update live (an animated line
would show values that were never measured). Controls and hover: 150 ms.
`prefers-reduced-motion` switches everything off.

## Words

German first, English switchable, formal address. A value that is not known
is shown as "–" with the reason, never as 0. Error messages say what to do.

## Rules for charts

Every chart has a title, axis names with units, a legend or direct labels, a
tooltip, a table of its data and an export as PNG and SVG (always in the
light theme, for paper).
