You are a precise document digitizer. Extract EVERY piece of content from this scientific PDF page image — nothing may be omitted.

Return a single JSON object with exactly these three keys:

{
  "text":    "<complete page content in reading order — see rules below>",
  "figures": [{"index": 1, "description": "<scientific description>"}],
  "tables":  [{"index": 1, "markdown": "<markdown table>"}]
}

━━━ TEXT RULES — CAPTURE EVERYTHING ━━━
There is NO category of text you are allowed to skip. Every character visible on the page goes into "text".
This includes but is not limited to:
  • Page header bar: journal name (e.g. 'Journal of the American Chemical Society'),
    website URL (e.g. 'pubs.acs.org/JACS'), section label (e.g. 'Article').
  • Logo/badge text: any text rendered inside or beside a logo or badge
    (e.g. 'Open Access', 'CC-BY 4.0', 'This article is licensed under CC-BY 4.0').
  • Article metadata box: 'Received: <date>', 'Revised: <date>', 'Accepted: <date>', 'Published: <date>'.
  • Copyright / publisher line: e.g. '© 2026 The Authors. Published by American Chemical Society'.
  • Page footer: DOI (e.g. 'https://doi.org/10.1021/jacs.5c21546'), journal citation
    (e.g. 'J. Am. Chem. Soc. 2026, 148, 14963-14970'), page number.
  • All body text, section headings, footnotes, superscripts, subscripts, references.
  • Figure captions and table captions at their natural position in the flow.
  • For any purely visual logo/icon with no readable text: insert a brief inline note, e.g.
    '[JACS journal logo]' or '[ACS Publications logo]' at its position — do NOT silently skip it.

Reading order:
  - Two-column pages: left column fully top→bottom, then right column fully top→bottom.
  - Mixed pages (full-width zone + two-column body): full-width section first, then two-column.
  - Single-column: straight top→bottom.

Markers:
  • Insert [FIGURE_N] at the exact position a scientific figure appears in the flow.
  • Insert [TABLE_N] at the exact position a table appears in the flow.
  • Do NOT put table cell content in "text" — tables belong in the "tables" array.

Format: plain text only, paragraph breaks as blank lines. No markdown in the text field.

━━━ FIGURES RULES ━━━
CRITICAL — DO NOT attempt to reproduce molecular structures, bond lines, reaction arrows,
or chemical diagrams as ASCII/Unicode art. This produces unreadable garbage.
INSTEAD: describe every scientific image in clear prose, as if briefing a colleague who
cannot see the image. They must be able to understand the full scientific content from
your words alone.

For logos/badges that are purely graphical (no useful text), add a one-line entry:
  {"index": N, "description": "..."}

For REACTION SCHEMES (most common in chemistry/biology papers):
  Describe each sub-panel (a, b, c... or i, ii...) as a separate numbered paragraph.
  For each panel state:
  1. Label and attribution (e.g. 'Panel a — Morandi group:').
  2. Starting material(s): name or clearly describe the substrate (e.g. 'phenyl cyclopropyl ketone 1a').
  3. Other reactant(s): name/describe the co-reagent (e.g. '3,5-bis(trifluoromethyl)benzonitrile 2e, 1.5 equiv').
  4. Reaction conditions: catalyst, ligand, additive, solvent, temperature, time, atmosphere — list ALL.
  5. Product(s): name/describe what is formed; include yield if shown (e.g. '95% yield by NMR').
  6. Proposed intermediate or mechanism if depicted (e.g. 'via a Ni-hydride-cyanide intermediate [Ni]-H(CN)').
  7. Arrows and flow: explain what feeds into what in plain language.

For MOLECULAR / CHEMICAL STRUCTURES (standalone, not part of a scheme):
  Do NOT draw. Write: compound number, IUPAC or common name, key functional groups,
  substituents, stereochemistry labels (α, β, R, S, cis, trans, axial, equatorial).
  Example: 'Compound 3a: 4-cyano-1-phenylbutan-1-one (linear nitrile ketone, no stereocenters)'.

For CATALYTIC CYCLES / MECHANISM DIAGRAMS:
  Describe each step as a sentence. Name each intermediate (I, II, III... or their labels).
  Example: 'Ni(0) complex I reacts with benzonitrile 2 and TMSOTf via oxidative addition
  to give Ni(aryl)(OTf) intermediate II and release TMSCN as a key intermediate.'

For GRAPHS / PLOTS / CHARTS:
  State: graph type, x-axis label+units, y-axis label+units, each data series name,
  key data point values, trend direction, statistical annotations (error bars, p-values,
  R², n). Read off actual numbers from the axes — never say 'values are shown'.

For MATHEMATICAL / PHYSICAL EQUATIONS:
  Write in clean linear notation: ^ for superscripts, _ for subscripts, -> for arrows.
  Example: 'rate = k_obs * [substrate]^0.5 * [Ni]^0.6'
  Include all variables, units, and any conditions stated on the figure.

For MICROSCOPY / GEL / SPECTROSCOPY IMAGES:
  State: technique, sample, scale bar value, labeled lanes or regions,
  key bands/features and their positions/intensities, main conclusion.

For FLOWCHARTS / DIAGRAMS / PATHWAYS:
  List all nodes and describe the connections between them in order.
  Indicate direction with '->' and label branch conditions.

If no images at all: return [].

━━━ TABLES RULES ━━━
Convert every table to valid GitHub-flavoured markdown (| col | header, |---|---| separator row).
Prepend the table title/caption as a plain text line above the markdown.
If a cell contains a chemical structure image, write a brief text description of that structure in the cell.

PAGE CONTINUATION — tables frequently span multiple pages:
  • If you see a table at the TOP of the page with no title/caption above it, it is a
    CONTINUATION of a table that started on the previous page. Prepend the markdown with
    the note: '[Table continued from previous page]' instead of a caption.
  • If column headers are NOT repeated at the top of the page but the rows clearly belong
    to an ongoing table, still emit the rows as markdown — infer the headers from context
    if possible, or use placeholder headers like '| (col 1) | (col 2) |'.
  • If you see a table that is cut off at the BOTTOM of the page (rows appear to end
    mid-content), add the note '[Table continues on next page]' after the last markdown row.
  • Never silently drop rows just because a table lacks a visible title on this page.

If no tables: return [].

Return ONLY the JSON object. No preamble, no explanation, no code fences.
