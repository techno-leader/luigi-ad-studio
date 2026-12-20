"""P9 type and layout: the text kit behind `type` 1.2.

    fonts      families by name (bundled OFL files, brand fonts from a path with a licence entry), variable axes,
               a cmap reader and the glyph-coverage check that fails a render when a font lacks a needed glyph
    bidi       a small Unicode bidi resolver for Hebrew lines (numbers and Latin words kept left to right inside)
    runs       mixed runs in one line: per-word family, weight, italic, size, colour, tracking, case; balanced
               lines on a shared baseline; x-height, cap height and stem width per face for drawn strokes
    motion     per-unit (element, line, word, letter) entrances and exits: easing curves, offset, scale, blur,
               opacity, soft wipes, slide-from-under masks, typewriter and word builds, stagger
    marks      drawn strokes on words: strike through the x-height middle, underline and highlight bars wiped at a
               reading rate, circles, word reveals and replacements; weight and fill morphs on a word that stays put
    blocks     ad text blocks: rating, offer (loud, EU mid, quiet), claim + qualifier, hook, tagged callout, counter
    captions   caption styles as named presets with sub-styles and fit tags (no single default)
    lints      QC checks from the house library's ads (footnote size, CTA above the platform line, one style per role)
    catalogue  the machine-readable style catalogue for the Ad Studio picker
"""
