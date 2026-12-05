export type CarolerVowel = 'ah' | 'oh' | 'oo' | 'eh';

export interface CarolStep {
  /** Duration of this musical step in beats (at track.bpm). */
  readonly beats: number;
  /** Lead celesta / Swiss music-box melody MIDI note. */
  readonly melody?: number;
  /** Optional sustain duration override in seconds for the melody tine. */
  readonly melodyDur?: number;
  /** Optional warm harmony voice (3rd / 6th duet tine). */
  readonly harmony?: number;
  /** Optional delicate high octave sparkle tine. */
  readonly sparkle?: number;
  /** Optional cathedral tubular bell accent MIDI note. */
  readonly chime?: number;
  /** Warm cello / brass bass foundation MIDI note. */
  readonly bass?: number;
  /** Lush alpine string / parlor organ chord notes (MIDI). */
  readonly chord?: readonly number[];
  /** Rhythmic brass sleigh-bell jingle velocity (0..1). */
  readonly sleigh?: number;
  /** Expressive dynamic velocity contour multiplier (0.55..1.22, defaults to 1.0). */
  readonly dynamics?: number;
  /** Expressive rubato / phrase-end ritardando stretch multiplier (0.96..1.28, defaults to 1.0). */
  readonly rubato?: number;
  /** Optional mellow French horn / brass chorale countermelody or warm swell MIDI note. */
  readonly horn?: number;
  /** Optional rolled acoustic harp accompaniment chord notes (MIDI, bottom-to-top). */
  readonly harp?: readonly number[];
}

export interface ChristmasCarolTrack {
  readonly id: string;
  readonly title: string;
  readonly bpm: number;
  readonly style: 'waltz' | 'lullaby' | 'festive';
  readonly steps: readonly CarolStep[];
}

export interface CarolerChoirChord {
  /** [Bass, Tenor, Alto, Soprano] MIDI notes. */
  readonly notes: readonly [number, number, number, number];
  /** Offset in seconds from start of phrase. */
  readonly startSec: number;
  /** Target singing vowel formant shape for this chord. */
  readonly vowel?: CarolerVowel;
  /** Expressive dynamic contour for this chord (0.65..1.18). */
  readonly dynamics?: number;
}

export interface CarolerChoirPhrase {
  readonly title: string;
  readonly durationSec: number;
  readonly chords: readonly CarolerChoirChord[];
}

// ---------------------------------------------------------------------------
// 1. O Tannenbaum (O Christmas Tree) — Traditional German, 1824 (G Major, 3/4)
//    Rich parlor waltz with cello foundation, alpine strings, rolled harp & warm horn
// ---------------------------------------------------------------------------
const O_TANNENBAUM_STEPS: readonly CarolStep[] = [
  // Pickup: "O" (gentle anacrusis breath)
  { beats: 1.0, melody: 74, melodyDur: 0.72, sleigh: 0.24, dynamics: 0.84, rubato: 1.04 },
  // Bar 1 (G): "Tan-nen-baum, o"
  { beats: 0.75, melody: 79, harmony: 71, bass: 55, chord: [59, 62, 67], harp: [55, 59, 62, 67], horn: 62, chime: 67, sleigh: 0.4, dynamics: 0.96 },
  { beats: 0.25, melody: 79, melodyDur: 0.42, dynamics: 0.88 },
  { beats: 1.0, melody: 79, harmony: 74, chord: [59, 62, 67], dynamics: 0.94 },
  { beats: 1.0, melody: 81, harmony: 74, chord: [57, 62, 66], sleigh: 0.2, dynamics: 0.98 },
  // Bar 2 (G): "Tan-nen-baum, wie" (gentle swell into peak)
  { beats: 0.75, melody: 83, harmony: 74, bass: 55, chord: [59, 62, 67], harp: [55, 62, 67, 71], horn: 67, sleigh: 0.36, dynamics: 1.06 },
  { beats: 0.25, melody: 83, melodyDur: 0.42, dynamics: 0.96 },
  { beats: 1.5, melody: 83, melodyDur: 1.18, harmony: 79, chord: [59, 62, 67], dynamics: 1.08, rubato: 1.05 },
  { beats: 0.5, melody: 83, melodyDur: 0.45, dynamics: 0.95 },
  // Bar 3 (Am7 -> D7): "treu sind dei-ne"
  { beats: 0.5, melody: 81, bass: 57, chord: [60, 64, 67], dynamics: 0.98 },
  { beats: 0.5, melody: 83, melodyDur: 0.45, dynamics: 1.02 },
  { beats: 1.0, melody: 84, harmony: 76, bass: 57, chord: [60, 64, 69], horn: 69, sleigh: 0.28, dynamics: 1.1 },
  { beats: 1.0, melody: 78, harmony: 72, bass: 50, chord: [57, 60, 66], horn: 66, dynamics: 1.02, rubato: 1.04 },
  // Bar 4 (D7 -> G): "Blät-ter! Du" (warm cadence + breath rubato)
  { beats: 1.0, melody: 81, harmony: 74, bass: 50, chord: [57, 60, 66], dynamics: 0.96, rubato: 1.06 },
  { beats: 1.5, melody: 79, melodyDur: 1.32, harmony: 71, bass: 55, chord: [59, 62, 67], harp: [55, 59, 62, 67], sparkle: 91, sleigh: 0.32, dynamics: 0.92, rubato: 1.1 },
  { beats: 0.5, melody: 86, melodyDur: 0.45, dynamics: 0.94 },
  // Bar 5 (G -> Em7): "grünst nicht nur zur" (lyrical soaring bridge)
  { beats: 0.5, melody: 86, bass: 55, chord: [59, 62, 67], sleigh: 0.32, dynamics: 1.04 },
  { beats: 0.5, melody: 83, melodyDur: 0.45, dynamics: 1.0 },
  { beats: 1.5, melody: 88, melodyDur: 1.2, harmony: 79, bass: 52, chord: [59, 64, 67, 71], harp: [52, 59, 64, 71], horn: 71, chime: 76, dynamics: 1.14, rubato: 1.05 },
  { beats: 0.5, melody: 86, melodyDur: 0.45, dynamics: 1.02 },
  // Bar 6 (Am): "Som-mer-zeit, nein"
  { beats: 0.5, melody: 86, bass: 57, chord: [60, 64, 69], dynamics: 1.06 },
  { beats: 0.5, melody: 84, melodyDur: 0.45, dynamics: 1.0 },
  { beats: 1.5, melody: 84, melodyDur: 1.15, harmony: 76, chord: [60, 64, 69], horn: 69, sleigh: 0.28, dynamics: 1.02, rubato: 1.04 },
  { beats: 0.5, melody: 84, melodyDur: 0.45, dynamics: 0.96 },
  // Bar 7 (D7): "auch im Win-ter"
  { beats: 0.5, melody: 84, bass: 50, chord: [57, 60, 66], dynamics: 1.0 },
  { beats: 0.5, melody: 81, melodyDur: 0.45, dynamics: 0.98 },
  { beats: 1.5, melody: 86, melodyDur: 1.18, harmony: 78, chord: [57, 60, 66], harp: [50, 57, 60, 66], horn: 69, sleigh: 0.3, dynamics: 1.08, rubato: 1.05 },
  { beats: 0.5, melody: 84, melodyDur: 0.45, dynamics: 0.98 },
  // Bar 8 (G): "wenn es schneit. O" (tender phrase turnaround)
  { beats: 0.5, melody: 84, bass: 55, chord: [59, 62, 67], dynamics: 0.96 },
  { beats: 0.5, melody: 83, melodyDur: 0.45, dynamics: 0.92 },
  { beats: 1.0, melody: 83, melodyDur: 1.0, harmony: 74, chord: [59, 62, 67], sparkle: 95, dynamics: 0.88, rubato: 1.1 },
  { beats: 1.0, melody: 74, melodyDur: 0.75, sleigh: 0.24, dynamics: 0.86, rubato: 1.04 },
  // Bar 9 (G): "Tan-nen-baum, o" (warm reprise)
  { beats: 0.75, melody: 79, harmony: 71, bass: 55, chord: [59, 62, 67], harp: [55, 59, 62, 67], horn: 62, chime: 67, sleigh: 0.42, dynamics: 1.04 },
  { beats: 0.25, melody: 79, melodyDur: 0.42, dynamics: 0.94 },
  { beats: 1.0, melody: 79, harmony: 74, chord: [59, 62, 67], dynamics: 1.02 },
  { beats: 1.0, melody: 81, harmony: 74, chord: [57, 62, 66], dynamics: 1.05 },
  // Bar 10 (G): "Tan-nen-baum, wie"
  { beats: 0.75, melody: 83, harmony: 74, bass: 55, chord: [59, 62, 67], harp: [55, 62, 67, 71], horn: 67, sleigh: 0.36, dynamics: 1.12 },
  { beats: 0.25, melody: 83, melodyDur: 0.42, dynamics: 1.0 },
  { beats: 1.5, melody: 83, melodyDur: 1.2, harmony: 79, chord: [59, 62, 67], dynamics: 1.14, rubato: 1.06 },
  { beats: 0.5, melody: 83, melodyDur: 0.45, dynamics: 1.0 },
  // Bar 11 (Am -> D7): "treu sind dei-ne" (grand ritardando into final cadence)
  { beats: 0.5, melody: 81, bass: 57, chord: [60, 64, 67], dynamics: 1.04 },
  { beats: 0.5, melody: 83, melodyDur: 0.45, dynamics: 1.08 },
  { beats: 1.0, melody: 84, harmony: 76, bass: 57, chord: [60, 64, 69], horn: 69, sleigh: 0.3, dynamics: 1.12, rubato: 1.06 },
  { beats: 1.0, melody: 78, harmony: 72, bass: 50, chord: [57, 60, 66], horn: 66, dynamics: 1.02, rubato: 1.1 },
  // Bar 12 (G): "Blät-ter!" + snow-hushed winter cadence rest
  { beats: 1.0, melody: 81, harmony: 74, bass: 50, chord: [57, 60, 66], dynamics: 0.94, rubato: 1.16 },
  { beats: 2.5, melody: 79, melodyDur: 2.4, harmony: 71, bass: 55, chord: [59, 62, 67, 71], harp: [55, 59, 62, 67, 71], horn: 62, chime: 67, sparkle: 91, sleigh: 0.38, dynamics: 0.9, rubato: 1.22 },
  { beats: 2.5, rubato: 1.05 },
];

// ---------------------------------------------------------------------------
// 2. Stille Nacht (Silent Night) — Franz Xaver Gruber, 1818 (G Major, 6/8)
//    Intimate nocturnal chamber lullaby with harp arpeggios, bowed cello & horn
// ---------------------------------------------------------------------------
const SILENT_NIGHT_STEPS: readonly CarolStep[] = [
  // Bar 1 (G): "Stil-le Nacht"
  { beats: 1.5, melody: 74, melodyDur: 1.35, harmony: 71, bass: 55, chord: [59, 62, 67], harp: [55, 59, 62, 67], chime: 67, dynamics: 0.84, rubato: 1.04 },
  { beats: 0.5, melody: 76, melodyDur: 0.58, dynamics: 0.88 },
  { beats: 1.0, melody: 74, melodyDur: 0.9, harmony: 71, dynamics: 0.84 },
  { beats: 3.0, melody: 71, melodyDur: 2.0, harmony: 67, bass: 55, chord: [59, 62, 67], harp: [55, 62, 67], sparkle: 83, dynamics: 0.78, rubato: 1.08 },
  // Bar 2 (G): "hei-li-ge Nacht"
  { beats: 1.5, melody: 74, melodyDur: 1.35, harmony: 71, bass: 55, chord: [59, 62, 67], horn: 62, dynamics: 0.88 },
  { beats: 0.5, melody: 76, melodyDur: 0.58, dynamics: 0.92 },
  { beats: 1.0, melody: 74, melodyDur: 0.9, harmony: 71, dynamics: 0.86 },
  { beats: 3.0, melody: 71, melodyDur: 2.0, harmony: 67, chord: [59, 62, 67], harp: [55, 59, 62, 67], sparkle: 86, dynamics: 0.8, rubato: 1.08 },
  // Bar 3 (D7): "Al-les schläft" (gentle harmonic swell)
  { beats: 2.0, melody: 81, melodyDur: 1.45, harmony: 78, bass: 50, chord: [57, 60, 66], harp: [50, 57, 60, 66], horn: 69, chime: 74, dynamics: 0.98, rubato: 1.04 },
  { beats: 1.0, melody: 81, melodyDur: 0.9, harmony: 78, dynamics: 0.94 },
  { beats: 3.0, melody: 78, melodyDur: 1.95, harmony: 72, bass: 50, chord: [57, 60, 66], dynamics: 0.88, rubato: 1.07 },
  // Bar 4 (G): "ein-sam wacht"
  { beats: 2.0, melody: 79, melodyDur: 1.45, harmony: 74, bass: 55, chord: [59, 62, 67], horn: 67, dynamics: 0.92 },
  { beats: 1.0, melody: 79, melodyDur: 0.9, harmony: 74, dynamics: 0.86 },
  { beats: 3.0, melody: 74, melodyDur: 2.0, harmony: 71, bass: 55, chord: [59, 62, 67], harp: [55, 59, 62, 67], sparkle: 91, dynamics: 0.8, rubato: 1.1 },
  // Bar 5 (C): "nur das trau-te hoch-" (warm subdominant bloom)
  { beats: 2.0, melody: 76, melodyDur: 1.45, harmony: 72, bass: 48, chord: [60, 64, 67], harp: [48, 55, 60, 64], horn: 64, chime: 72, dynamics: 0.98 },
  { beats: 1.0, melody: 76, melodyDur: 0.9, harmony: 72, dynamics: 0.96 },
  { beats: 1.5, melody: 79, melodyDur: 1.12, harmony: 76, chord: [60, 64, 67], dynamics: 1.04, rubato: 1.03 },
  { beats: 0.5, melody: 78, melodyDur: 0.58, dynamics: 0.96 },
  { beats: 1.0, melody: 76, melodyDur: 0.9, harmony: 72, dynamics: 0.92 },
  // Bar 6 (G): "hei-li-ge Paar"
  { beats: 1.5, melody: 74, melodyDur: 1.28, harmony: 71, bass: 55, chord: [59, 62, 67], horn: 62, dynamics: 0.9 },
  { beats: 0.5, melody: 76, melodyDur: 0.58, dynamics: 0.92 },
  { beats: 1.0, melody: 74, melodyDur: 0.9, harmony: 71, dynamics: 0.86 },
  { beats: 3.0, melody: 71, melodyDur: 2.0, harmony: 67, chord: [59, 62, 67], harp: [55, 59, 62, 67], sparkle: 83, dynamics: 0.8, rubato: 1.08 },
  // Bar 7 (C): "Hol-der Kna-be im"
  { beats: 2.0, melody: 76, melodyDur: 1.45, harmony: 72, bass: 48, chord: [60, 64, 67], harp: [48, 55, 60, 64], horn: 64, dynamics: 1.0 },
  { beats: 1.0, melody: 76, melodyDur: 0.9, harmony: 72, dynamics: 0.98 },
  { beats: 1.5, melody: 79, melodyDur: 1.12, harmony: 76, chord: [60, 64, 67], dynamics: 1.06, rubato: 1.03 },
  { beats: 0.5, melody: 78, melodyDur: 0.58, dynamics: 0.98 },
  { beats: 1.0, melody: 76, melodyDur: 0.9, harmony: 72, dynamics: 0.92 },
  // Bar 8 (G): "lo-cki-gen Haar"
  { beats: 1.5, melody: 74, melodyDur: 1.28, harmony: 71, bass: 55, chord: [59, 62, 67], dynamics: 0.88 },
  { beats: 0.5, melody: 76, melodyDur: 0.58, dynamics: 0.9 },
  { beats: 1.0, melody: 74, melodyDur: 0.9, harmony: 71, dynamics: 0.85 },
  { beats: 3.0, melody: 71, melodyDur: 2.0, harmony: 67, chord: [59, 62, 67], harp: [55, 62, 67], dynamics: 0.8, rubato: 1.08 },
  // Bar 9 (D7): "schlaf in himm-li-scher" (radiant emotional climax)
  { beats: 2.0, melody: 81, melodyDur: 1.45, harmony: 78, bass: 50, chord: [57, 60, 66], harp: [50, 57, 60, 66], horn: 69, chime: 74, dynamics: 1.08, rubato: 1.04 },
  { beats: 1.0, melody: 81, melodyDur: 0.9, harmony: 78, dynamics: 1.06 },
  { beats: 1.5, melody: 84, melodyDur: 1.18, harmony: 78, chord: [57, 60, 66], dynamics: 1.14, rubato: 1.06 },
  { beats: 0.5, melody: 81, melodyDur: 0.58, dynamics: 1.04 },
  { beats: 1.0, melody: 78, melodyDur: 0.9, harmony: 72, dynamics: 1.0 },
  // Bar 10 (G -> Em): "Ruh!" (lush resolution)
  { beats: 3.0, melody: 79, melodyDur: 2.05, harmony: 74, bass: 55, chord: [59, 62, 67], harp: [55, 59, 62, 67, 71], horn: 67, chime: 67, sparkle: 91, dynamics: 1.08, rubato: 1.08 },
  { beats: 3.0, melody: 83, melodyDur: 2.05, harmony: 79, bass: 52, chord: [59, 64, 67], dynamics: 0.98, rubato: 1.1 },
  // Bar 11 (G/D -> D7): "schlaf in himm-li-scher" (hushed whisper ritardando)
  { beats: 1.5, melody: 79, melodyDur: 1.25, harmony: 74, bass: 50, chord: [59, 62, 67], dynamics: 0.88, rubato: 1.06 },
  { beats: 0.5, melody: 74, melodyDur: 0.6, dynamics: 0.82 },
  { beats: 1.0, melody: 71, melodyDur: 0.95, harmony: 67, dynamics: 0.78, rubato: 1.08 },
  { beats: 1.5, melody: 74, melodyDur: 1.2, harmony: 69, bass: 50, chord: [57, 60, 66], horn: 66, dynamics: 0.76, rubato: 1.14 },
  { beats: 0.5, melody: 72, melodyDur: 0.62, dynamics: 0.72, rubato: 1.16 },
  { beats: 1.0, melody: 69, melodyDur: 0.98, harmony: 66, dynamics: 0.68, rubato: 1.22 },
  // Bar 12 (G): "Ruh!" + serene cathedral snow-hushed decay
  { beats: 5.5, melody: 67, melodyDur: 3.5, harmony: 79, bass: 55, chord: [59, 62, 67, 71], harp: [55, 59, 62, 67, 71], horn: 62, chime: 67, sparkle: 91, dynamics: 0.76, rubato: 1.24 },
  { beats: 3.5, rubato: 1.05 },
];

// ---------------------------------------------------------------------------
// 3. Jingle Bells (Chorus) — James Lord Pierpont, 1857 (G Major, 4/4)
//    Crisp festive sleigh ensemble with bright celesta, bouncy cello & brass horns
// ---------------------------------------------------------------------------
const JINGLE_BELLS_STEPS: readonly CarolStep[] = [
  // Bar 1 (G): "Jin-gle bells"
  { beats: 1.0, melody: 83, harmony: 79, bass: 55, chord: [59, 62, 67], horn: 67, sleigh: 0.72, dynamics: 1.04 },
  { beats: 1.0, melody: 83, sleigh: 0.48, dynamics: 0.92 },
  { beats: 2.0, melody: 83, melodyDur: 1.0, harmony: 79, bass: 50, chord: [59, 62, 67], harp: [55, 59, 62, 67], sleigh: 0.65, dynamics: 1.02 },
  // Bar 2 (G): "jin-gle bells"
  { beats: 1.0, melody: 83, harmony: 79, bass: 55, chord: [59, 62, 67], horn: 67, sleigh: 0.72, dynamics: 1.06 },
  { beats: 1.0, melody: 83, sleigh: 0.48, dynamics: 0.94 },
  { beats: 2.0, melody: 83, melodyDur: 1.0, harmony: 79, bass: 50, chord: [59, 62, 67], sleigh: 0.65, dynamics: 1.04 },
  // Bar 3 (G): "jin-gle all the"
  { beats: 1.0, melody: 83, bass: 55, chord: [59, 62, 67], sleigh: 0.7, dynamics: 1.04 },
  { beats: 1.0, melody: 86, harmony: 79, horn: 71, sleigh: 0.52, dynamics: 1.12 },
  { beats: 1.5, melody: 79, melodyDur: 0.85, harmony: 74, bass: 50, chord: [59, 62, 67], sleigh: 0.62, dynamics: 1.02 },
  { beats: 0.5, melody: 81, melodyDur: 0.45, dynamics: 1.0 },
  // Bar 4 (G): "way!"
  { beats: 2.0, melody: 83, melodyDur: 1.6, harmony: 74, bass: 55, chord: [59, 62, 67], harp: [55, 59, 62, 67, 71], horn: 67, chime: 67, sleigh: 0.78, dynamics: 1.14, rubato: 1.04 },
  { beats: 2.0, bass: 50, sparkle: 95, sleigh: 0.52, dynamics: 0.92 },
  // Bar 5 (C): "Oh what fun it"
  { beats: 1.0, melody: 84, harmony: 76, bass: 48, chord: [60, 64, 67], horn: 64, sleigh: 0.72, dynamics: 1.08 },
  { beats: 1.0, melody: 84, sleigh: 0.48, dynamics: 0.96 },
  { beats: 1.5, melody: 84, melodyDur: 0.8, harmony: 76, bass: 55, chord: [60, 64, 67], sleigh: 0.62, dynamics: 1.04 },
  { beats: 0.5, melody: 84, melodyDur: 0.4, dynamics: 0.96 },
  // Bar 6 (G): "is to ride in a"
  { beats: 1.0, melody: 84, bass: 55, chord: [59, 62, 67], sleigh: 0.7, dynamics: 1.04 },
  { beats: 1.0, melody: 83, harmony: 74, horn: 67, sleigh: 0.48, dynamics: 1.0 },
  { beats: 1.0, melody: 83, bass: 50, chord: [59, 62], sleigh: 0.62, dynamics: 0.98 },
  { beats: 0.5, melody: 83, melodyDur: 0.35, dynamics: 0.94 },
  { beats: 0.5, melody: 83, melodyDur: 0.35, sleigh: 0.42, dynamics: 0.98 },
  // Bar 7 (A7 -> D7): "one-horse o-pen"
  { beats: 1.0, melody: 83, harmony: 76, bass: 57, chord: [61, 64, 67], horn: 69, sleigh: 0.68, dynamics: 1.04 },
  { beats: 1.0, melody: 81, sleigh: 0.46, dynamics: 0.96 },
  { beats: 1.0, melody: 81, harmony: 76, bass: 57, chord: [61, 64], sleigh: 0.6, dynamics: 1.0 },
  { beats: 1.0, melody: 83, sleigh: 0.46, dynamics: 1.04 },
  // Bar 8 (D7): "sleigh! Hey!"
  { beats: 2.0, melody: 81, melodyDur: 1.0, harmony: 74, bass: 50, chord: [57, 60, 66], horn: 66, sleigh: 0.74, dynamics: 1.08, rubato: 1.04 },
  { beats: 2.0, melody: 86, melodyDur: 1.05, harmony: 78, bass: 50, chord: [57, 60, 66], harp: [50, 57, 60, 66], horn: 69, sparkle: 98, sleigh: 0.86, dynamics: 1.18, rubato: 1.06 },
  // Bar 9 (G): "Jin-gle bells"
  { beats: 1.0, melody: 83, harmony: 79, bass: 55, chord: [59, 62, 67], horn: 67, sleigh: 0.75, dynamics: 1.08 },
  { beats: 1.0, melody: 83, sleigh: 0.5, dynamics: 0.96 },
  { beats: 2.0, melody: 83, melodyDur: 1.0, harmony: 79, bass: 50, chord: [59, 62, 67], sleigh: 0.68, dynamics: 1.06 },
  // Bar 10 (G): "jin-gle bells"
  { beats: 1.0, melody: 83, harmony: 79, bass: 55, chord: [59, 62, 67], horn: 67, sleigh: 0.75, dynamics: 1.1 },
  { beats: 1.0, melody: 83, sleigh: 0.5, dynamics: 0.98 },
  { beats: 2.0, melody: 83, melodyDur: 1.0, harmony: 79, bass: 50, chord: [59, 62, 67], sleigh: 0.68, dynamics: 1.08 },
  // Bar 11 (G): "jin-gle all the"
  { beats: 1.0, melody: 83, bass: 55, chord: [59, 62, 67], sleigh: 0.72, dynamics: 1.08 },
  { beats: 1.0, melody: 86, harmony: 79, horn: 71, sleigh: 0.52, dynamics: 1.14 },
  { beats: 1.5, melody: 79, melodyDur: 0.85, harmony: 74, bass: 50, chord: [59, 62], sleigh: 0.64, dynamics: 1.04 },
  { beats: 0.5, melody: 81, melodyDur: 0.45, dynamics: 1.02 },
  // Bar 12 (G): "way!"
  { beats: 2.0, melody: 83, melodyDur: 1.6, harmony: 74, bass: 55, chord: [59, 62, 67], harp: [55, 59, 62, 67], horn: 67, chime: 67, sleigh: 0.78, dynamics: 1.15, rubato: 1.04 },
  { beats: 2.0, bass: 50, sparkle: 95, sleigh: 0.55, dynamics: 0.94 },
  // Bar 13 (C): "Oh what fun it"
  { beats: 1.0, melody: 84, harmony: 76, bass: 48, chord: [60, 64, 67], horn: 64, sleigh: 0.75, dynamics: 1.1 },
  { beats: 1.0, melody: 84, sleigh: 0.5, dynamics: 0.98 },
  { beats: 1.5, melody: 84, melodyDur: 0.8, harmony: 76, bass: 55, chord: [60, 64], sleigh: 0.64, dynamics: 1.06 },
  { beats: 0.5, melody: 84, melodyDur: 0.4, dynamics: 0.98 },
  // Bar 14 (G): "is to ride in a"
  { beats: 1.0, melody: 84, bass: 55, chord: [59, 62, 67], sleigh: 0.72, dynamics: 1.06 },
  { beats: 1.0, melody: 83, harmony: 74, horn: 67, sleigh: 0.5, dynamics: 1.02 },
  { beats: 1.0, melody: 83, bass: 50, chord: [59, 62], sleigh: 0.64, dynamics: 1.0 },
  { beats: 0.5, melody: 83, melodyDur: 0.35, dynamics: 0.96 },
  { beats: 0.5, melody: 83, melodyDur: 0.35, sleigh: 0.45, dynamics: 1.02 },
  // Bar 15 (D7): "one-horse o-pen" (grand celebratory ritardando)
  { beats: 1.0, melody: 86, harmony: 78, bass: 50, chord: [57, 60, 66], horn: 69, sleigh: 0.76, dynamics: 1.14, rubato: 1.03 },
  { beats: 1.0, melody: 86, sleigh: 0.52, dynamics: 1.1, rubato: 1.05 },
  { beats: 1.0, melody: 84, harmony: 78, bass: 50, chord: [57, 60, 66], horn: 66, sleigh: 0.68, dynamics: 1.12, rubato: 1.08 },
  { beats: 1.0, melody: 81, sleigh: 0.52, dynamics: 1.08, rubato: 1.12 },
  // Bar 16 (G): "sleigh!" + sleigh-bell sparkle & winter breath
  { beats: 4.0, melody: 79, melodyDur: 2.3, harmony: 71, bass: 55, chord: [59, 62, 67, 71], harp: [55, 59, 62, 67, 71], horn: 67, chime: 67, sparkle: 91, sleigh: 0.9, dynamics: 1.16, rubato: 1.18 },
  { beats: 3.0, rubato: 1.04 },
];

// ---------------------------------------------------------------------------
// 4. We Wish You a Merry Christmas — Traditional English (G Major, 3/4)
//    Lively alpine town-square waltz with brass horn chorale & bright harp
// ---------------------------------------------------------------------------
const WE_WISH_YOU_STEPS: readonly CarolStep[] = [
  // Pickup: "We"
  { beats: 1.0, melody: 74, melodyDur: 0.55, sleigh: 0.35, dynamics: 0.92 },
  // Bar 1 (G): "wish you a Mer-ry"
  { beats: 1.0, melody: 79, harmony: 71, bass: 55, chord: [59, 62, 67], harp: [55, 59, 62, 67], horn: 62, chime: 67, sleigh: 0.68, dynamics: 1.06 },
  { beats: 0.5, melody: 79, melodyDur: 0.38, dynamics: 0.96 },
  { beats: 0.5, melody: 81, melodyDur: 0.38, sleigh: 0.35, dynamics: 1.0 },
  { beats: 0.5, melody: 79, melodyDur: 0.38, dynamics: 0.96 },
  { beats: 0.5, melody: 78, melodyDur: 0.38, dynamics: 0.94 },
  // Bar 2 (C): "Christ-mas, we"
  { beats: 1.0, melody: 76, harmony: 72, bass: 48, chord: [60, 64, 67], horn: 64, sleigh: 0.62, dynamics: 1.02 },
  { beats: 1.0, melody: 76, chord: [60, 64], sleigh: 0.36, dynamics: 0.94 },
  { beats: 1.0, melody: 76, harmony: 72, sleigh: 0.38, dynamics: 0.96 },
  // Bar 3 (A7): "wish you a Mer-ry"
  { beats: 1.0, melody: 81, harmony: 73, bass: 57, chord: [61, 64, 67], horn: 69, sleigh: 0.66, dynamics: 1.08 },
  { beats: 0.5, melody: 81, melodyDur: 0.38, dynamics: 0.98 },
  { beats: 0.5, melody: 83, melodyDur: 0.38, sleigh: 0.35, dynamics: 1.04 },
  { beats: 0.5, melody: 81, melodyDur: 0.38, dynamics: 1.0 },
  { beats: 0.5, melody: 79, melodyDur: 0.38, dynamics: 0.96 },
  // Bar 4 (D7): "Christ-mas, we"
  { beats: 1.0, melody: 78, harmony: 72, bass: 50, chord: [57, 60, 66], horn: 66, sleigh: 0.62, dynamics: 1.02 },
  { beats: 1.0, melody: 74, chord: [57, 60], sleigh: 0.36, dynamics: 0.94 },
  { beats: 1.0, melody: 74, sleigh: 0.38, dynamics: 0.98 },
  // Bar 5 (B7): "wish you a Mer-ry" (harmonic lift!)
  { beats: 1.0, melody: 83, harmony: 75, bass: 59, chord: [63, 66, 69], harp: [59, 63, 66, 71], horn: 71, chime: 71, sleigh: 0.72, dynamics: 1.14 },
  { beats: 0.5, melody: 83, melodyDur: 0.38, dynamics: 1.04 },
  { beats: 0.5, melody: 84, melodyDur: 0.38, sleigh: 0.38, dynamics: 1.1 },
  { beats: 0.5, melody: 83, melodyDur: 0.38, dynamics: 1.06 },
  { beats: 0.5, melody: 81, melodyDur: 0.38, dynamics: 1.02 },
  // Bar 6 (Em): "Christ-mas and a"
  { beats: 1.0, melody: 79, harmony: 71, bass: 52, chord: [59, 64, 67], horn: 67, sleigh: 0.62, dynamics: 1.04 },
  { beats: 1.0, melody: 76, chord: [59, 64], sleigh: 0.38, dynamics: 0.96 },
  { beats: 0.5, melody: 74, melodyDur: 0.35, dynamics: 0.94 },
  { beats: 0.5, melody: 74, melodyDur: 0.35, dynamics: 0.96 },
  // Bar 7 (C -> D7): "Hap-py New"
  { beats: 1.0, melody: 76, harmony: 72, bass: 48, chord: [60, 64, 67], sleigh: 0.64, dynamics: 1.04 },
  { beats: 1.0, melody: 81, harmony: 72, bass: 50, chord: [57, 60, 66], horn: 66, sleigh: 0.55, dynamics: 1.06, rubato: 1.04 },
  { beats: 1.0, melody: 78, harmony: 72, chord: [57, 60, 66], sleigh: 0.45, dynamics: 1.02, rubato: 1.07 },
  // Bar 8 (G): "Year! Good"
  { beats: 2.0, melody: 79, melodyDur: 1.25, harmony: 71, bass: 55, chord: [59, 62, 67], harp: [55, 59, 62, 67], horn: 67, sparkle: 91, sleigh: 0.72, dynamics: 1.08, rubato: 1.08 },
  { beats: 1.0, melody: 74, melodyDur: 0.55, dynamics: 0.88 },
  // Bar 9 (G): "ti-dings we" (warmer tender middle section)
  { beats: 1.0, melody: 79, harmony: 71, bass: 55, chord: [59, 62, 67], sleigh: 0.52, dynamics: 0.94 },
  { beats: 1.0, melody: 79, chord: [59, 62], dynamics: 0.9 },
  { beats: 1.0, melody: 79, harmony: 74, sleigh: 0.35, dynamics: 0.94 },
  // Bar 10 (D): "bring to"
  { beats: 2.0, melody: 78, melodyDur: 1.15, harmony: 74, bass: 50, chord: [57, 62, 66], horn: 66, sleigh: 0.5, dynamics: 0.96, rubato: 1.04 },
  { beats: 1.0, melody: 78, chord: [57, 62], dynamics: 0.92 },
  // Bar 11 (Em -> D): "you and your"
  { beats: 1.0, melody: 79, harmony: 71, bass: 52, chord: [59, 64, 67], sleigh: 0.54, dynamics: 0.98 },
  { beats: 1.0, melody: 78, harmony: 71, bass: 59, chord: [59, 62, 66], dynamics: 0.94 },
  { beats: 1.0, melody: 76, harmony: 69, bass: 57, chord: [61, 64, 67], sleigh: 0.38, dynamics: 0.92, rubato: 1.04 },
  // Bar 12 (D): "kin! Good"
  { beats: 2.0, melody: 74, melodyDur: 1.2, harmony: 69, bass: 50, chord: [57, 62, 66], harp: [50, 57, 62, 66], horn: 62, sleigh: 0.56, dynamics: 0.94, rubato: 1.08 },
  { beats: 1.0, melody: 81, melodyDur: 0.6, dynamics: 1.0 },
  // Bar 13 (G -> D7 -> G): "ti-dings for" (crescendo back to finale)
  { beats: 1.0, melody: 83, harmony: 74, bass: 55, chord: [59, 62, 67], horn: 67, sleigh: 0.66, dynamics: 1.08 },
  { beats: 1.0, melody: 81, harmony: 74, bass: 50, chord: [57, 62, 66], sleigh: 0.44, dynamics: 1.04 },
  { beats: 1.0, melody: 79, harmony: 71, bass: 55, chord: [59, 62, 67], sleigh: 0.48, dynamics: 1.06 },
  // Bar 14 (G -> Em): "Christ-mas and a"
  { beats: 1.0, melody: 86, harmony: 79, bass: 55, chord: [59, 62, 67], harp: [55, 62, 67, 74], horn: 71, chime: 74, sleigh: 0.74, dynamics: 1.16 },
  { beats: 1.0, melody: 74, harmony: 71, bass: 52, chord: [59, 64, 67], dynamics: 1.02 },
  { beats: 0.5, melody: 74, melodyDur: 0.35, dynamics: 0.98 },
  { beats: 0.5, melody: 74, melodyDur: 0.35, dynamics: 1.02 },
  // Bar 15 (C -> D7): "Hap-py New" (broad festive ritardando)
  { beats: 1.0, melody: 76, harmony: 72, bass: 48, chord: [60, 64, 67], horn: 64, sleigh: 0.68, dynamics: 1.1, rubato: 1.05 },
  { beats: 1.0, melody: 81, harmony: 72, bass: 50, chord: [57, 60, 66], horn: 69, sleigh: 0.62, dynamics: 1.12, rubato: 1.1 },
  { beats: 1.0, melody: 78, harmony: 72, chord: [57, 60, 66], horn: 66, sleigh: 0.54, dynamics: 1.08, rubato: 1.16 },
  // Bar 16 (G): "Year!" + festive resolution
  { beats: 3.5, melody: 79, melodyDur: 2.4, harmony: 71, bass: 55, chord: [59, 62, 67, 71], harp: [55, 59, 62, 67, 71], horn: 67, chime: 67, sparkle: 91, sleigh: 0.88, dynamics: 1.14, rubato: 1.2 },
  { beats: 2.5, rubato: 1.04 },
];

// ---------------------------------------------------------------------------
// 5. Deck the Halls (Nos Galan) — Traditional Welsh / 1862 (D Major, 4/4)
//    Joyful baroque-alpine chamber celebration with horn fanfares & harp sweeps
// ---------------------------------------------------------------------------
const DECK_THE_HALLS_STEPS: readonly CarolStep[] = [
  // Bar 1 (D): "Deck the halls with"
  { beats: 1.5, melody: 81, melodyDur: 0.92, harmony: 78, bass: 50, chord: [57, 62, 66], harp: [50, 57, 62, 66], horn: 69, chime: 74, sleigh: 0.72, dynamics: 1.08 },
  { beats: 0.5, melody: 79, melodyDur: 0.42, dynamics: 0.98 },
  { beats: 1.0, melody: 78, harmony: 74, bass: 50, chord: [57, 62], sleigh: 0.55, dynamics: 1.02 },
  { beats: 1.0, melody: 76, sleigh: 0.44, dynamics: 0.96 },
  // Bar 2 (D): "boughs of hol-ly"
  { beats: 1.0, melody: 74, harmony: 69, bass: 50, chord: [57, 62, 66], horn: 66, sleigh: 0.68, dynamics: 1.04 },
  { beats: 1.0, melody: 76, sleigh: 0.45, dynamics: 0.96 },
  { beats: 1.0, melody: 78, harmony: 74, bass: 50, chord: [57, 62], sleigh: 0.58, dynamics: 1.02 },
  { beats: 1.0, melody: 74, sleigh: 0.44, dynamics: 0.94 },
  // Bar 3 (G -> D -> A7): "Fa la la la la, la"
  { beats: 0.5, melody: 76, bass: 55, chord: [59, 62, 67], sleigh: 0.64, dynamics: 1.04 },
  { beats: 0.5, melody: 78, melodyDur: 0.36, dynamics: 1.02 },
  { beats: 0.5, melody: 79, melodyDur: 0.36, sleigh: 0.44, dynamics: 1.06 },
  { beats: 0.5, melody: 76, melodyDur: 0.36, dynamics: 1.0 },
  { beats: 1.5, melody: 78, melodyDur: 0.88, harmony: 74, bass: 50, chord: [57, 62, 66], horn: 66, sleigh: 0.66, dynamics: 1.08 },
  { beats: 0.5, melody: 76, melodyDur: 0.38, dynamics: 0.98 },
  // Bar 4 (A7 -> D): "la la la!"
  { beats: 1.0, melody: 74, harmony: 69, bass: 57, chord: [61, 64, 67], sleigh: 0.62, dynamics: 1.02 },
  { beats: 1.0, melody: 73, harmony: 69, chord: [61, 64], horn: 64, sleigh: 0.48, dynamics: 0.98, rubato: 1.04 },
  { beats: 2.0, melody: 74, melodyDur: 1.35, harmony: 69, bass: 50, chord: [57, 62, 66], harp: [50, 57, 62, 66], sparkle: 86, sleigh: 0.74, dynamics: 1.06, rubato: 1.07 },
  // Bar 5 (A7): "Don we now our" (contrasting mezzo-piano lift)
  { beats: 1.5, melody: 76, melodyDur: 0.85, harmony: 73, bass: 57, chord: [61, 64, 67], horn: 64, sleigh: 0.64, dynamics: 0.96 },
  { beats: 0.5, melody: 78, melodyDur: 0.4, dynamics: 0.94 },
  { beats: 1.0, melody: 79, harmony: 73, bass: 57, chord: [61, 64], sleigh: 0.54, dynamics: 1.0 },
  { beats: 1.0, melody: 76, sleigh: 0.45, dynamics: 0.96 },
  // Bar 6 (D): "gay ap-pa-rel"
  { beats: 1.5, melody: 78, melodyDur: 0.85, harmony: 74, bass: 50, chord: [57, 62, 66], horn: 66, sleigh: 0.66, dynamics: 1.04 },
  { beats: 0.5, melody: 79, melodyDur: 0.4, dynamics: 1.0 },
  { beats: 1.0, melody: 81, harmony: 74, bass: 50, chord: [57, 62], sleigh: 0.58, dynamics: 1.08 },
  { beats: 1.0, melody: 76, sleigh: 0.44, dynamics: 1.0 },
  // Bar 7 (E7 -> A): "Fa la la, la la la," (bright ascending crescendo)
  { beats: 0.5, melody: 78, bass: 52, chord: [59, 64, 68], sleigh: 0.65, dynamics: 1.04 },
  { beats: 0.5, melody: 80, melodyDur: 0.36, dynamics: 1.06 },
  { beats: 1.0, melody: 81, harmony: 76, bass: 57, chord: [61, 64, 69], horn: 69, sleigh: 0.58, dynamics: 1.1 },
  { beats: 0.5, melody: 83, melodyDur: 0.36, bass: 52, chord: [59, 64, 68], dynamics: 1.1 },
  { beats: 0.5, melody: 85, melodyDur: 0.36, sleigh: 0.48, dynamics: 1.14 },
  { beats: 1.0, melody: 86, harmony: 80, horn: 71, sleigh: 0.62, dynamics: 1.16 },
  // Bar 8 (E7 -> A): "la la la!"
  { beats: 1.0, melody: 85, harmony: 81, bass: 57, chord: [61, 64, 69], sleigh: 0.64, dynamics: 1.1 },
  { beats: 1.0, melody: 83, harmony: 80, bass: 52, chord: [59, 64, 68], sleigh: 0.52, dynamics: 1.04, rubato: 1.04 },
  { beats: 2.0, melody: 81, melodyDur: 1.3, harmony: 76, bass: 57, chord: [61, 64, 69], harp: [57, 61, 64, 69], horn: 69, chime: 69, sparkle: 93, sleigh: 0.74, dynamics: 1.08, rubato: 1.08 },
  // Bar 9 (D): "Troll the an-cient" (triumphant return)
  { beats: 1.5, melody: 81, melodyDur: 0.92, harmony: 78, bass: 50, chord: [57, 62, 66], harp: [50, 57, 62, 66], horn: 69, chime: 74, sleigh: 0.74, dynamics: 1.12 },
  { beats: 0.5, melody: 79, melodyDur: 0.42, dynamics: 1.02 },
  { beats: 1.0, melody: 78, harmony: 74, bass: 50, chord: [57, 62], sleigh: 0.58, dynamics: 1.06 },
  { beats: 1.0, melody: 76, sleigh: 0.46, dynamics: 1.0 },
  // Bar 10 (D): "Yule-tide ca-rol"
  { beats: 1.0, melody: 74, harmony: 69, bass: 50, chord: [57, 62, 66], horn: 66, sleigh: 0.7, dynamics: 1.06 },
  { beats: 1.0, melody: 76, sleigh: 0.48, dynamics: 1.0 },
  { beats: 1.0, melody: 78, harmony: 74, bass: 50, chord: [57, 62], sleigh: 0.6, dynamics: 1.06 },
  { beats: 1.0, melody: 74, sleigh: 0.46, dynamics: 1.0 },
  // Bar 11 (G -> D): "Fa la la la la, la" (joyful high B leap!)
  { beats: 0.5, melody: 83, harmony: 79, bass: 55, chord: [59, 62, 67], horn: 71, sleigh: 0.74, dynamics: 1.18 },
  { beats: 0.5, melody: 83, melodyDur: 0.36, dynamics: 1.12 },
  { beats: 0.5, melody: 83, melodyDur: 0.36, sleigh: 0.52, dynamics: 1.14 },
  { beats: 0.5, melody: 83, melodyDur: 0.36, dynamics: 1.1 },
  { beats: 1.5, melody: 81, melodyDur: 0.88, harmony: 78, bass: 50, chord: [57, 62, 66], horn: 69, sleigh: 0.7, dynamics: 1.14, rubato: 1.04 },
  { beats: 0.5, melody: 79, melodyDur: 0.4, dynamics: 1.06, rubato: 1.06 },
  // Bar 12 (A7 -> D): "la la la!" + grand festive chime & ritardando
  { beats: 1.0, melody: 78, harmony: 74, bass: 57, chord: [61, 64, 67], horn: 66, sleigh: 0.68, dynamics: 1.12, rubato: 1.1 },
  { beats: 1.0, melody: 76, harmony: 73, chord: [61, 64, 67], horn: 64, sleigh: 0.56, dynamics: 1.1, rubato: 1.16 },
  { beats: 4.0, melody: 74, melodyDur: 2.5, harmony: 69, bass: 50, chord: [57, 62, 66, 69], harp: [50, 57, 62, 66, 69], horn: 62, chime: 74, sparkle: 86, sleigh: 0.9, dynamics: 1.16, rubato: 1.2 },
  { beats: 2.5, rubato: 1.04 },
];

export const CHRISTMAS_CAROLS: readonly ChristmasCarolTrack[] = [
  {
    id: 'o-tannenbaum',
    title: 'O Tannenbaum',
    bpm: 98,
    style: 'waltz',
    steps: O_TANNENBAUM_STEPS,
  },
  {
    id: 'silent-night',
    title: 'Silent Night',
    bpm: 132,
    style: 'lullaby',
    steps: SILENT_NIGHT_STEPS,
  },
  {
    id: 'jingle-bells',
    title: 'Jingle Bells',
    bpm: 138,
    style: 'festive',
    steps: JINGLE_BELLS_STEPS,
  },
  {
    id: 'we-wish-you',
    title: 'We Wish You a Merry Christmas',
    bpm: 134,
    style: 'festive',
    steps: WE_WISH_YOU_STEPS,
  },
  {
    id: 'deck-the-halls',
    title: 'Deck the Halls',
    bpm: 134,
    style: 'festive',
    steps: DECK_THE_HALLS_STEPS,
  },
];

// ---------------------------------------------------------------------------
// 4-Part SATB Victorian Caroler Choir Phrases (for interactive Carolers!)
// With shifting warm winter vowel progressions (ah / oh / oo / eh) & phrasing
// ---------------------------------------------------------------------------
export const CAROLER_CHOIR_PHRASES: readonly CarolerChoirPhrase[] = [
  {
    title: 'Silent Night',
    durationSec: 4.9,
    chords: [
      // "Si-lent night, ho-ly night" (G major lush SATB)
      { notes: [55, 62, 67, 74], startSec: 0.0, vowel: 'ah', dynamics: 0.88 },   // G:  G3 D4 G4 D5 ("Si-")
      { notes: [55, 64, 67, 76], startSec: 0.72, vowel: 'eh', dynamics: 0.96 },  // G6: G3 E4 G4 E5 ("-lent")
      { notes: [55, 62, 67, 74], startSec: 1.02, vowel: 'ah', dynamics: 0.92 },  // G:  G3 D4 G4 D5 ("night,")
      { notes: [55, 62, 67, 71], startSec: 1.52, vowel: 'oh', dynamics: 0.86 },  // G:  G3 D4 G4 B4 ("ho-")
      { notes: [50, 62, 69, 74], startSec: 2.65, vowel: 'oo', dynamics: 1.04 },  // D7: D3 D4 A4 D5 ("-ly")
      { notes: [55, 62, 67, 71], startSec: 3.45, vowel: 'ah', dynamics: 0.92 },  // G:  G3 D4 G4 B4 ("night")
    ],
  },
  {
    title: 'O Come, All Ye Faithful',
    durationSec: 4.9,
    chords: [
      // "O come, all ye faith-ful" (G major processional SATB)
      { notes: [55, 62, 67, 79], startSec: 0.0, vowel: 'oh', dynamics: 0.96 },   // G:  G3 D4 G4 G5 ("O")
      { notes: [55, 62, 67, 74], startSec: 0.75, vowel: 'ah', dynamics: 1.02 },  // G:  G3 D4 G4 D5 ("come,")
      { notes: [50, 62, 66, 81], startSec: 1.45, vowel: 'oh', dynamics: 1.08 },  // D:  D3 D4 F#4 A5 ("all")
      { notes: [50, 62, 69, 74], startSec: 2.25, vowel: 'eh', dynamics: 1.0 },   // D:  D3 D4 A4 D5 ("ye")
      { notes: [55, 62, 67, 83], startSec: 3.0, vowel: 'eh', dynamics: 1.14 },   // G:  G3 D4 G4 B5 ("faith-")
      { notes: [48, 64, 67, 79], startSec: 3.75, vowel: 'oo', dynamics: 1.02 },  // C->G cadence ("-ful")
    ],
  },
  {
    title: 'We Wish You a Merry Christmas',
    durationSec: 4.7,
    chords: [
      // "And a Hap-py New Year!" (C -> D7 -> G festive choral cadence)
      { notes: [55, 62, 67, 79], startSec: 0.0, vowel: 'ah', dynamics: 0.98 },   // G:  G3 D4 G4 G5 ("And")
      { notes: [52, 59, 67, 76], startSec: 0.7, vowel: 'oh', dynamics: 0.94 },   // Em: E3 B3 G4 E5 ("a")
      { notes: [48, 60, 67, 76], startSec: 1.45, vowel: 'ah', dynamics: 1.04 },  // C:  C3 C4 G4 E5 ("Hap-")
      { notes: [50, 60, 66, 81], startSec: 2.25, vowel: 'eh', dynamics: 1.1 },   // D7: D3 C4 F#4 A5 ("-py")
      { notes: [50, 60, 66, 78], startSec: 2.95, vowel: 'oo', dynamics: 1.12 },  // D7: D3 C4 F#4 F#5 ("New")
      { notes: [55, 62, 71, 79], startSec: 3.55, vowel: 'ah', dynamics: 1.08 },  // G:  G3 D4 B4 G5 ("Year!")
    ],
  },
];
