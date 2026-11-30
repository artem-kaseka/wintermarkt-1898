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
}

export interface CarolerChoirPhrase {
  readonly title: string;
  readonly durationSec: number;
  readonly chords: readonly CarolerChoirChord[];
}

// ---------------------------------------------------------------------------
// 1. O Tannenbaum (O Christmas Tree) — Traditional German, 1824 (G Major, 3/4)
// ---------------------------------------------------------------------------
const O_TANNENBAUM_STEPS: readonly CarolStep[] = [
  // Pickup: "O"
  { beats: 1.0, melody: 74, melodyDur: 0.72, sleigh: 0.28 },
  // Bar 1 (G): "Tan-nen-baum, o"
  { beats: 0.75, melody: 79, harmony: 71, bass: 55, chord: [59, 62, 67], chime: 67, sleigh: 0.42 },
  { beats: 0.25, melody: 79, melodyDur: 0.42 },
  { beats: 1.0, melody: 79, harmony: 74, chord: [59, 62] },
  { beats: 1.0, melody: 81, harmony: 74, chord: [57, 62], sleigh: 0.22 },
  // Bar 2 (G): "Tan-nen-baum, wie"
  { beats: 0.75, melody: 83, harmony: 74, bass: 55, chord: [59, 62, 67], sleigh: 0.36 },
  { beats: 0.25, melody: 83, melodyDur: 0.42 },
  { beats: 1.5, melody: 83, melodyDur: 1.15, harmony: 79, chord: [59, 62] },
  { beats: 0.5, melody: 83, melodyDur: 0.45 },
  // Bar 3 (Am -> D7): "treu sind dei-ne"
  { beats: 0.5, melody: 81, bass: 57, chord: [60, 64] },
  { beats: 0.5, melody: 83, melodyDur: 0.45 },
  { beats: 1.0, melody: 84, harmony: 76, bass: 57, chord: [60, 64], sleigh: 0.28 },
  { beats: 1.0, melody: 78, harmony: 72, bass: 50, chord: [57, 60, 66] },
  // Bar 4 (G): "Blät-ter! Du"
  { beats: 1.0, melody: 81, harmony: 74, bass: 50, chord: [57, 60] },
  { beats: 1.5, melody: 79, melodyDur: 1.25, harmony: 71, bass: 55, chord: [59, 62, 67], sparkle: 91, sleigh: 0.35 },
  { beats: 0.5, melody: 86, melodyDur: 0.45 },
  // Bar 5 (G -> Em): "grünst nicht nur zur"
  { beats: 0.5, melody: 86, bass: 55, chord: [59, 62, 67], sleigh: 0.32 },
  { beats: 0.5, melody: 83, melodyDur: 0.45 },
  { beats: 1.5, melody: 88, melodyDur: 1.15, harmony: 79, bass: 52, chord: [59, 64, 67], chime: 76 },
  { beats: 0.5, melody: 86, melodyDur: 0.45 },
  // Bar 6 (Am): "Som-mer-zeit, nein"
  { beats: 0.5, melody: 86, bass: 57, chord: [60, 64] },
  { beats: 0.5, melody: 84, melodyDur: 0.45 },
  { beats: 1.5, melody: 84, melodyDur: 1.1, harmony: 76, chord: [60, 64, 69], sleigh: 0.3 },
  { beats: 0.5, melody: 84, melodyDur: 0.45 },
  // Bar 7 (D7): "auch im Win-ter"
  { beats: 0.5, melody: 84, bass: 50, chord: [57, 60, 66] },
  { beats: 0.5, melody: 81, melodyDur: 0.45 },
  { beats: 1.5, melody: 86, melodyDur: 1.15, harmony: 78, chord: [57, 60, 66], sleigh: 0.3 },
  { beats: 0.5, melody: 84, melodyDur: 0.45 },
  // Bar 8 (G): "wenn es schneit. O"
  { beats: 0.5, melody: 84, bass: 55, chord: [59, 62, 67] },
  { beats: 0.5, melody: 83, melodyDur: 0.45 },
  { beats: 1.0, melody: 83, melodyDur: 0.95, harmony: 74, chord: [59, 62], sparkle: 95 },
  { beats: 1.0, melody: 74, melodyDur: 0.72, sleigh: 0.26 },
  // Bar 9 (G): "Tan-nen-baum, o"
  { beats: 0.75, melody: 79, harmony: 71, bass: 55, chord: [59, 62, 67], chime: 67, sleigh: 0.45 },
  { beats: 0.25, melody: 79, melodyDur: 0.42 },
  { beats: 1.0, melody: 79, harmony: 74, chord: [59, 62] },
  { beats: 1.0, melody: 81, harmony: 74, chord: [57, 62] },
  // Bar 10 (G): "Tan-nen-baum, wie"
  { beats: 0.75, melody: 83, harmony: 74, bass: 55, chord: [59, 62, 67], sleigh: 0.38 },
  { beats: 0.25, melody: 83, melodyDur: 0.42 },
  { beats: 1.5, melody: 83, melodyDur: 1.15, harmony: 79, chord: [59, 62] },
  { beats: 0.5, melody: 83, melodyDur: 0.45 },
  // Bar 11 (Am -> D7): "treu sind dei-ne"
  { beats: 0.5, melody: 81, bass: 57, chord: [60, 64] },
  { beats: 0.5, melody: 83, melodyDur: 0.45 },
  { beats: 1.0, melody: 84, harmony: 76, bass: 57, chord: [60, 64], sleigh: 0.32 },
  { beats: 1.0, melody: 78, harmony: 72, bass: 50, chord: [57, 60, 66] },
  // Bar 12 (G): "Blät-ter!" + gentle winter cadence rest
  { beats: 1.0, melody: 81, harmony: 74, bass: 50, chord: [57, 60] },
  { beats: 2.5, melody: 79, melodyDur: 2.2, harmony: 71, bass: 55, chord: [59, 62, 67], chime: 67, sparkle: 91, sleigh: 0.42 },
  { beats: 2.5 },
];

// ---------------------------------------------------------------------------
// 2. Stille Nacht (Silent Night) — Franz Xaver Gruber, 1818 (G Major, 6/8)
//    Timed in eighth-note beats (6 per bar @ 134 eighth-BPM)
// ---------------------------------------------------------------------------
const SILENT_NIGHT_STEPS: readonly CarolStep[] = [
  // Bar 1 (G): "Stil-le Nacht"
  { beats: 1.5, melody: 74, melodyDur: 1.25, harmony: 71, bass: 55, chord: [59, 62, 67], chime: 67 },
  { beats: 0.5, melody: 76, melodyDur: 0.55 },
  { beats: 1.0, melody: 74, melodyDur: 0.85, harmony: 71 },
  { beats: 3.0, melody: 71, melodyDur: 1.85, harmony: 67, bass: 55, chord: [59, 62, 67], sparkle: 83 },
  // Bar 2 (G): "hei-li-ge Nacht"
  { beats: 1.5, melody: 74, melodyDur: 1.25, harmony: 71, bass: 55, chord: [59, 62, 67] },
  { beats: 0.5, melody: 76, melodyDur: 0.55 },
  { beats: 1.0, melody: 74, melodyDur: 0.85, harmony: 71 },
  { beats: 3.0, melody: 71, melodyDur: 1.85, harmony: 67, chord: [59, 62, 67], sparkle: 86 },
  // Bar 3 (D7): "Al-les schläft"
  { beats: 2.0, melody: 81, melodyDur: 1.35, harmony: 78, bass: 50, chord: [57, 60, 66], chime: 74 },
  { beats: 1.0, melody: 81, melodyDur: 0.85, harmony: 78 },
  { beats: 3.0, melody: 78, melodyDur: 1.8, harmony: 72, bass: 50, chord: [57, 60, 66] },
  // Bar 4 (G): "ein-sam wacht"
  { beats: 2.0, melody: 79, melodyDur: 1.35, harmony: 74, bass: 55, chord: [59, 62, 67] },
  { beats: 1.0, melody: 79, melodyDur: 0.85, harmony: 74 },
  { beats: 3.0, melody: 74, melodyDur: 1.85, harmony: 71, bass: 55, chord: [59, 62, 67], sparkle: 91 },
  // Bar 5 (C): "nur das trau-te hoch-"
  { beats: 2.0, melody: 76, melodyDur: 1.35, harmony: 72, bass: 48, chord: [60, 64, 67], chime: 72 },
  { beats: 1.0, melody: 76, melodyDur: 0.85, harmony: 72 },
  { beats: 1.5, melody: 79, melodyDur: 1.05, harmony: 76, chord: [60, 64, 67] },
  { beats: 0.5, melody: 78, melodyDur: 0.55 },
  { beats: 1.0, melody: 76, melodyDur: 0.85, harmony: 72 },
  // Bar 6 (G): "hei-li-ge Paar"
  { beats: 1.5, melody: 74, melodyDur: 1.2, harmony: 71, bass: 55, chord: [59, 62, 67] },
  { beats: 0.5, melody: 76, melodyDur: 0.55 },
  { beats: 1.0, melody: 74, melodyDur: 0.85, harmony: 71 },
  { beats: 3.0, melody: 71, melodyDur: 1.85, harmony: 67, chord: [59, 62, 67], sparkle: 83 },
  // Bar 7 (C): "Hol-der Kna-be im"
  { beats: 2.0, melody: 76, melodyDur: 1.35, harmony: 72, bass: 48, chord: [60, 64, 67] },
  { beats: 1.0, melody: 76, melodyDur: 0.85, harmony: 72 },
  { beats: 1.5, melody: 79, melodyDur: 1.05, harmony: 76, chord: [60, 64, 67] },
  { beats: 0.5, melody: 78, melodyDur: 0.55 },
  { beats: 1.0, melody: 76, melodyDur: 0.85, harmony: 72 },
  // Bar 8 (G): "lo-cki-gen Haar"
  { beats: 1.5, melody: 74, melodyDur: 1.2, harmony: 71, bass: 55, chord: [59, 62, 67] },
  { beats: 0.5, melody: 76, melodyDur: 0.55 },
  { beats: 1.0, melody: 74, melodyDur: 0.85, harmony: 71 },
  { beats: 3.0, melody: 71, melodyDur: 1.85, harmony: 67, chord: [59, 62, 67] },
  // Bar 9 (D7): "schlaf in himm-li-scher"
  { beats: 2.0, melody: 81, melodyDur: 1.35, harmony: 78, bass: 50, chord: [57, 60, 66], chime: 74 },
  { beats: 1.0, melody: 81, melodyDur: 0.85, harmony: 78 },
  { beats: 1.5, melody: 84, melodyDur: 1.1, harmony: 78, chord: [57, 60, 66] },
  { beats: 0.5, melody: 81, melodyDur: 0.55 },
  { beats: 1.0, melody: 78, melodyDur: 0.85, harmony: 72 },
  // Bar 10 (G -> Em): "Ruh!"
  { beats: 3.0, melody: 79, melodyDur: 1.9, harmony: 74, bass: 55, chord: [59, 62, 67], chime: 67, sparkle: 91 },
  { beats: 3.0, melody: 83, melodyDur: 1.9, harmony: 79, bass: 52, chord: [59, 64, 67] },
  // Bar 11 (G/D -> D7): "schlaf in himm-li-scher"
  { beats: 1.5, melody: 79, melodyDur: 1.15, harmony: 74, bass: 50, chord: [59, 62, 67] },
  { beats: 0.5, melody: 74, melodyDur: 0.55 },
  { beats: 1.0, melody: 71, melodyDur: 0.85, harmony: 67 },
  { beats: 1.5, melody: 74, melodyDur: 1.1, harmony: 69, bass: 50, chord: [57, 60, 66] },
  { beats: 0.5, melody: 72, melodyDur: 0.55 },
  { beats: 1.0, melody: 69, melodyDur: 0.85, harmony: 66 },
  // Bar 12 (G): "Ruh!" + serene cathedral decay
  { beats: 5.5, melody: 67, melodyDur: 3.2, harmony: 79, bass: 55, chord: [59, 62, 67], chime: 67, sparkle: 91 },
  { beats: 3.5 },
];

// ---------------------------------------------------------------------------
// 3. Jingle Bells (Chorus) — James Lord Pierpont, 1857 (G Major, 4/4)
// ---------------------------------------------------------------------------
const JINGLE_BELLS_STEPS: readonly CarolStep[] = [
  // Bar 1 (G): "Jin-gle bells"
  { beats: 1.0, melody: 83, harmony: 79, bass: 55, chord: [59, 62, 67], sleigh: 0.72 },
  { beats: 1.0, melody: 83, sleigh: 0.48 },
  { beats: 2.0, melody: 83, melodyDur: 1.0, harmony: 79, bass: 50, chord: [59, 62, 67], sleigh: 0.65 },
  // Bar 2 (G): "jin-gle bells"
  { beats: 1.0, melody: 83, harmony: 79, bass: 55, chord: [59, 62, 67], sleigh: 0.72 },
  { beats: 1.0, melody: 83, sleigh: 0.48 },
  { beats: 2.0, melody: 83, melodyDur: 1.0, harmony: 79, bass: 50, chord: [59, 62, 67], sleigh: 0.65 },
  // Bar 3 (G): "jin-gle all the"
  { beats: 1.0, melody: 83, bass: 55, chord: [59, 62, 67], sleigh: 0.7 },
  { beats: 1.0, melody: 86, harmony: 79, sleigh: 0.52 },
  { beats: 1.5, melody: 79, melodyDur: 0.85, harmony: 74, bass: 50, chord: [59, 62], sleigh: 0.62 },
  { beats: 0.5, melody: 81, melodyDur: 0.45 },
  // Bar 4 (G): "way!"
  { beats: 2.0, melody: 83, melodyDur: 1.6, harmony: 74, bass: 55, chord: [59, 62, 67], chime: 67, sleigh: 0.78 },
  { beats: 2.0, bass: 50, sparkle: 95, sleigh: 0.55 },
  // Bar 5 (C): "Oh what fun it"
  { beats: 1.0, melody: 84, harmony: 76, bass: 48, chord: [60, 64, 67], sleigh: 0.72 },
  { beats: 1.0, melody: 84, sleigh: 0.48 },
  { beats: 1.5, melody: 84, melodyDur: 0.8, harmony: 76, bass: 55, chord: [60, 64], sleigh: 0.62 },
  { beats: 0.5, melody: 84, melodyDur: 0.4 },
  // Bar 6 (G): "is to ride in a"
  { beats: 1.0, melody: 84, bass: 55, chord: [59, 62, 67], sleigh: 0.7 },
  { beats: 1.0, melody: 83, harmony: 74, sleigh: 0.48 },
  { beats: 1.0, melody: 83, bass: 50, chord: [59, 62], sleigh: 0.62 },
  { beats: 0.5, melody: 83, melodyDur: 0.35 },
  { beats: 0.5, melody: 83, melodyDur: 0.35, sleigh: 0.42 },
  // Bar 7 (A7 -> D7): "one-horse o-pen"
  { beats: 1.0, melody: 83, harmony: 76, bass: 57, chord: [61, 64, 67], sleigh: 0.68 },
  { beats: 1.0, melody: 81, sleigh: 0.46 },
  { beats: 1.0, melody: 81, harmony: 76, bass: 57, chord: [61, 64], sleigh: 0.6 },
  { beats: 1.0, melody: 83, sleigh: 0.46 },
  // Bar 8 (D7): "sleigh! Hey!"
  { beats: 2.0, melody: 81, melodyDur: 1.0, harmony: 74, bass: 50, chord: [57, 60, 66], sleigh: 0.74 },
  { beats: 2.0, melody: 86, melodyDur: 1.0, harmony: 78, bass: 50, chord: [57, 60, 66], sparkle: 98, sleigh: 0.85 },
  // Bar 9 (G): "Jin-gle bells"
  { beats: 1.0, melody: 83, harmony: 79, bass: 55, chord: [59, 62, 67], sleigh: 0.75 },
  { beats: 1.0, melody: 83, sleigh: 0.5 },
  { beats: 2.0, melody: 83, melodyDur: 1.0, harmony: 79, bass: 50, chord: [59, 62, 67], sleigh: 0.68 },
  // Bar 10 (G): "jin-gle bells"
  { beats: 1.0, melody: 83, harmony: 79, bass: 55, chord: [59, 62, 67], sleigh: 0.75 },
  { beats: 1.0, melody: 83, sleigh: 0.5 },
  { beats: 2.0, melody: 83, melodyDur: 1.0, harmony: 79, bass: 50, chord: [59, 62, 67], sleigh: 0.68 },
  // Bar 11 (G): "jin-gle all the"
  { beats: 1.0, melody: 83, bass: 55, chord: [59, 62, 67], sleigh: 0.72 },
  { beats: 1.0, melody: 86, harmony: 79, sleigh: 0.52 },
  { beats: 1.5, melody: 79, melodyDur: 0.85, harmony: 74, bass: 50, chord: [59, 62], sleigh: 0.64 },
  { beats: 0.5, melody: 81, melodyDur: 0.45 },
  // Bar 12 (G): "way!"
  { beats: 2.0, melody: 83, melodyDur: 1.6, harmony: 74, bass: 55, chord: [59, 62, 67], chime: 67, sleigh: 0.78 },
  { beats: 2.0, bass: 50, sparkle: 95, sleigh: 0.55 },
  // Bar 13 (C): "Oh what fun it"
  { beats: 1.0, melody: 84, harmony: 76, bass: 48, chord: [60, 64, 67], sleigh: 0.75 },
  { beats: 1.0, melody: 84, sleigh: 0.5 },
  { beats: 1.5, melody: 84, melodyDur: 0.8, harmony: 76, bass: 55, chord: [60, 64], sleigh: 0.64 },
  { beats: 0.5, melody: 84, melodyDur: 0.4 },
  // Bar 14 (G): "is to ride in a"
  { beats: 1.0, melody: 84, bass: 55, chord: [59, 62, 67], sleigh: 0.72 },
  { beats: 1.0, melody: 83, harmony: 74, sleigh: 0.5 },
  { beats: 1.0, melody: 83, bass: 50, chord: [59, 62], sleigh: 0.64 },
  { beats: 0.5, melody: 83, melodyDur: 0.35 },
  { beats: 0.5, melody: 83, melodyDur: 0.35, sleigh: 0.45 },
  // Bar 15 (D7): "one-horse o-pen"
  { beats: 1.0, melody: 86, harmony: 78, bass: 50, chord: [57, 60, 66], sleigh: 0.76 },
  { beats: 1.0, melody: 86, sleigh: 0.52 },
  { beats: 1.0, melody: 84, harmony: 78, bass: 50, chord: [57, 60, 66], sleigh: 0.68 },
  { beats: 1.0, melody: 81, sleigh: 0.52 },
  // Bar 16 (G): "sleigh!" + sleigh-bell sparkle & winter breath
  { beats: 4.0, melody: 79, melodyDur: 2.1, harmony: 71, bass: 55, chord: [59, 62, 67], chime: 67, sparkle: 91, sleigh: 0.9 },
  { beats: 3.0 },
];

// ---------------------------------------------------------------------------
// 4. We Wish You a Merry Christmas — Traditional English (G Major, 3/4)
// ---------------------------------------------------------------------------
const WE_WISH_YOU_STEPS: readonly CarolStep[] = [
  // Pickup: "We"
  { beats: 1.0, melody: 74, melodyDur: 0.55, sleigh: 0.35 },
  // Bar 1 (G): "wish you a Mer-ry"
  { beats: 1.0, melody: 79, harmony: 71, bass: 55, chord: [59, 62, 67], chime: 67, sleigh: 0.68 },
  { beats: 0.5, melody: 79, melodyDur: 0.38 },
  { beats: 0.5, melody: 81, melodyDur: 0.38, sleigh: 0.35 },
  { beats: 0.5, melody: 79, melodyDur: 0.38 },
  { beats: 0.5, melody: 78, melodyDur: 0.38 },
  // Bar 2 (C): "Christ-mas, we"
  { beats: 1.0, melody: 76, harmony: 72, bass: 48, chord: [60, 64, 67], sleigh: 0.62 },
  { beats: 1.0, melody: 76, chord: [60, 64], sleigh: 0.36 },
  { beats: 1.0, melody: 76, harmony: 72, sleigh: 0.38 },
  // Bar 3 (A7): "wish you a Mer-ry"
  { beats: 1.0, melody: 81, harmony: 73, bass: 57, chord: [61, 64, 67], sleigh: 0.66 },
  { beats: 0.5, melody: 81, melodyDur: 0.38 },
  { beats: 0.5, melody: 83, melodyDur: 0.38, sleigh: 0.35 },
  { beats: 0.5, melody: 81, melodyDur: 0.38 },
  { beats: 0.5, melody: 79, melodyDur: 0.38 },
  // Bar 4 (D7): "Christ-mas, we"
  { beats: 1.0, melody: 78, harmony: 72, bass: 50, chord: [57, 60, 66], sleigh: 0.62 },
  { beats: 1.0, melody: 74, chord: [57, 60], sleigh: 0.36 },
  { beats: 1.0, melody: 74, sleigh: 0.38 },
  // Bar 5 (B7): "wish you a Mer-ry"
  { beats: 1.0, melody: 83, harmony: 75, bass: 59, chord: [63, 66, 69], chime: 71, sleigh: 0.7 },
  { beats: 0.5, melody: 83, melodyDur: 0.38 },
  { beats: 0.5, melody: 84, melodyDur: 0.38, sleigh: 0.38 },
  { beats: 0.5, melody: 83, melodyDur: 0.38 },
  { beats: 0.5, melody: 81, melodyDur: 0.38 },
  // Bar 6 (Em): "Christ-mas and a"
  { beats: 1.0, melody: 79, harmony: 71, bass: 52, chord: [59, 64, 67], sleigh: 0.62 },
  { beats: 1.0, melody: 76, chord: [59, 64], sleigh: 0.38 },
  { beats: 0.5, melody: 74, melodyDur: 0.35 },
  { beats: 0.5, melody: 74, melodyDur: 0.35 },
  // Bar 7 (C -> D7): "Hap-py New"
  { beats: 1.0, melody: 76, harmony: 72, bass: 48, chord: [60, 64, 67], sleigh: 0.64 },
  { beats: 1.0, melody: 81, harmony: 72, bass: 50, chord: [57, 60, 66], sleigh: 0.55 },
  { beats: 1.0, melody: 78, harmony: 72, chord: [57, 60, 66], sleigh: 0.45 },
  // Bar 8 (G): "Year! Good"
  { beats: 2.0, melody: 79, melodyDur: 1.2, harmony: 71, bass: 55, chord: [59, 62, 67], sparkle: 91, sleigh: 0.72 },
  { beats: 1.0, melody: 74, melodyDur: 0.55 },
  // Bar 9 (G): "ti-dings we"
  { beats: 1.0, melody: 79, harmony: 71, bass: 55, chord: [59, 62, 67], sleigh: 0.55 },
  { beats: 1.0, melody: 79, chord: [59, 62] },
  { beats: 1.0, melody: 79, harmony: 74, sleigh: 0.35 },
  // Bar 10 (D): "bring to"
  { beats: 2.0, melody: 78, melodyDur: 1.1, harmony: 74, bass: 50, chord: [57, 62, 66], sleigh: 0.52 },
  { beats: 1.0, melody: 78, chord: [57, 62] },
  // Bar 11 (Em -> D): "you and your"
  { beats: 1.0, melody: 79, harmony: 71, bass: 52, chord: [59, 64, 67], sleigh: 0.55 },
  { beats: 1.0, melody: 78, harmony: 71, bass: 59, chord: [59, 62, 66] },
  { beats: 1.0, melody: 76, harmony: 69, bass: 57, chord: [61, 64, 67], sleigh: 0.38 },
  // Bar 12 (D): "kin! Good"
  { beats: 2.0, melody: 74, melodyDur: 1.15, harmony: 69, bass: 50, chord: [57, 62, 66], sleigh: 0.58 },
  { beats: 1.0, melody: 81, melodyDur: 0.6 },
  // Bar 13 (D7 -> G): "ti-dings for"
  { beats: 1.0, melody: 83, harmony: 74, bass: 55, chord: [59, 62, 67], sleigh: 0.66 },
  { beats: 1.0, melody: 81, harmony: 74, bass: 50, chord: [57, 62, 66], sleigh: 0.42 },
  { beats: 1.0, melody: 79, harmony: 71, bass: 55, chord: [59, 62, 67], sleigh: 0.45 },
  // Bar 14 (G -> Em): "Christ-mas and a"
  { beats: 1.0, melody: 86, harmony: 79, bass: 55, chord: [59, 62, 67], chime: 74, sleigh: 0.72 },
  { beats: 1.0, melody: 74, harmony: 71, bass: 52, chord: [59, 64, 67] },
  { beats: 0.5, melody: 74, melodyDur: 0.35 },
  { beats: 0.5, melody: 74, melodyDur: 0.35 },
  // Bar 15 (C -> D7): "Hap-py New"
  { beats: 1.0, melody: 76, harmony: 72, bass: 48, chord: [60, 64, 67], sleigh: 0.68 },
  { beats: 1.0, melody: 81, harmony: 72, bass: 50, chord: [57, 60, 66], sleigh: 0.6 },
  { beats: 1.0, melody: 78, harmony: 72, chord: [57, 60, 66], sleigh: 0.52 },
  // Bar 16 (G): "Year!" + festive resolution
  { beats: 3.5, melody: 79, melodyDur: 2.2, harmony: 71, bass: 55, chord: [59, 62, 67], chime: 67, sparkle: 91, sleigh: 0.88 },
  { beats: 2.5 },
];

// ---------------------------------------------------------------------------
// 5. Deck the Halls (Nos Galan) — Traditional Welsh / 1862 (D Major, 4/4)
// ---------------------------------------------------------------------------
const DECK_THE_HALLS_STEPS: readonly CarolStep[] = [
  // Bar 1 (D): "Deck the halls with"
  { beats: 1.5, melody: 81, melodyDur: 0.9, harmony: 78, bass: 50, chord: [57, 62, 66], chime: 74, sleigh: 0.72 },
  { beats: 0.5, melody: 79, melodyDur: 0.42 },
  { beats: 1.0, melody: 78, harmony: 74, bass: 50, chord: [57, 62], sleigh: 0.55 },
  { beats: 1.0, melody: 76, sleigh: 0.44 },
  // Bar 2 (D): "boughs of hol-ly"
  { beats: 1.0, melody: 74, harmony: 69, bass: 50, chord: [57, 62, 66], sleigh: 0.68 },
  { beats: 1.0, melody: 76, sleigh: 0.45 },
  { beats: 1.0, melody: 78, harmony: 74, bass: 50, chord: [57, 62], sleigh: 0.58 },
  { beats: 1.0, melody: 74, sleigh: 0.44 },
  // Bar 3 (G -> D -> A7): "Fa la la la la, la"
  { beats: 0.5, melody: 76, bass: 55, chord: [59, 62, 67], sleigh: 0.64 },
  { beats: 0.5, melody: 78, melodyDur: 0.36 },
  { beats: 0.5, melody: 79, melodyDur: 0.36, sleigh: 0.44 },
  { beats: 0.5, melody: 76, melodyDur: 0.36 },
  { beats: 1.5, melody: 78, melodyDur: 0.85, harmony: 74, bass: 50, chord: [57, 62, 66], sleigh: 0.66 },
  { beats: 0.5, melody: 76, melodyDur: 0.38 },
  // Bar 4 (A7 -> D): "la la la!"
  { beats: 1.0, melody: 74, harmony: 69, bass: 57, chord: [61, 64, 67], sleigh: 0.62 },
  { beats: 1.0, melody: 73, harmony: 69, chord: [61, 64], sleigh: 0.48 },
  { beats: 2.0, melody: 74, melodyDur: 1.3, harmony: 69, bass: 50, chord: [57, 62, 66], sparkle: 86, sleigh: 0.74 },
  // Bar 5 (A7): "Don we now our"
  { beats: 1.5, melody: 76, melodyDur: 0.85, harmony: 73, bass: 57, chord: [61, 64, 67], sleigh: 0.68 },
  { beats: 0.5, melody: 78, melodyDur: 0.4 },
  { beats: 1.0, melody: 79, harmony: 73, bass: 57, chord: [61, 64], sleigh: 0.54 },
  { beats: 1.0, melody: 76, sleigh: 0.45 },
  // Bar 6 (D): "gay ap-pa-rel"
  { beats: 1.5, melody: 78, melodyDur: 0.85, harmony: 74, bass: 50, chord: [57, 62, 66], sleigh: 0.68 },
  { beats: 0.5, melody: 79, melodyDur: 0.4 },
  { beats: 1.0, melody: 81, harmony: 74, bass: 50, chord: [57, 62], sleigh: 0.58 },
  { beats: 1.0, melody: 76, sleigh: 0.44 },
  // Bar 7 (E7 -> A): "Fa la la, la la la,"
  { beats: 0.5, melody: 78, bass: 52, chord: [59, 64, 68], sleigh: 0.65 },
  { beats: 0.5, melody: 80, melodyDur: 0.36 },
  { beats: 1.0, melody: 81, harmony: 76, bass: 57, chord: [61, 64, 69], sleigh: 0.58 },
  { beats: 0.5, melody: 83, melodyDur: 0.36, bass: 52, chord: [59, 64, 68] },
  { beats: 0.5, melody: 85, melodyDur: 0.36, sleigh: 0.48 },
  { beats: 1.0, melody: 86, harmony: 80, sleigh: 0.62 },
  // Bar 8 (E7 -> A): "la la la!"
  { beats: 1.0, melody: 85, harmony: 81, bass: 57, chord: [61, 64, 69], sleigh: 0.64 },
  { beats: 1.0, melody: 83, harmony: 80, bass: 52, chord: [59, 64, 68], sleigh: 0.52 },
  { beats: 2.0, melody: 81, melodyDur: 1.25, harmony: 76, bass: 57, chord: [61, 64, 69], chime: 69, sparkle: 93, sleigh: 0.74 },
  // Bar 9 (D): "Troll the an-cient"
  { beats: 1.5, melody: 81, melodyDur: 0.9, harmony: 78, bass: 50, chord: [57, 62, 66], chime: 74, sleigh: 0.74 },
  { beats: 0.5, melody: 79, melodyDur: 0.42 },
  { beats: 1.0, melody: 78, harmony: 74, bass: 50, chord: [57, 62], sleigh: 0.58 },
  { beats: 1.0, melody: 76, sleigh: 0.46 },
  // Bar 10 (D): "Yule-tide ca-rol"
  { beats: 1.0, melody: 74, harmony: 69, bass: 50, chord: [57, 62, 66], sleigh: 0.7 },
  { beats: 1.0, melody: 76, sleigh: 0.48 },
  { beats: 1.0, melody: 78, harmony: 74, bass: 50, chord: [57, 62], sleigh: 0.6 },
  { beats: 1.0, melody: 74, sleigh: 0.46 },
  // Bar 11 (G -> D): "Fa la la la la, la" (joyful high B leap!)
  { beats: 0.5, melody: 83, harmony: 79, bass: 55, chord: [59, 62, 67], sleigh: 0.72 },
  { beats: 0.5, melody: 83, melodyDur: 0.36 },
  { beats: 0.5, melody: 83, melodyDur: 0.36, sleigh: 0.52 },
  { beats: 0.5, melody: 83, melodyDur: 0.36 },
  { beats: 1.5, melody: 81, melodyDur: 0.85, harmony: 78, bass: 50, chord: [57, 62, 66], sleigh: 0.7 },
  { beats: 0.5, melody: 79, melodyDur: 0.4 },
  // Bar 12 (A7 -> D): "la la la!" + grand festive chime
  { beats: 1.0, melody: 78, harmony: 74, bass: 57, chord: [61, 64, 67], sleigh: 0.68 },
  { beats: 1.0, melody: 76, harmony: 73, chord: [61, 64, 67], sleigh: 0.56 },
  { beats: 4.0, melody: 74, melodyDur: 2.3, harmony: 69, bass: 50, chord: [57, 62, 66], chime: 74, sparkle: 86, sleigh: 0.9 },
  { beats: 2.5 },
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
// ---------------------------------------------------------------------------
export const CAROLER_CHOIR_PHRASES: readonly CarolerChoirPhrase[] = [
  {
    title: 'Silent Night',
    durationSec: 4.9,
    chords: [
      // "Si-lent night, ho-ly night" (G major lush SATB)
      { notes: [55, 62, 67, 74], startSec: 0.0 },   // G:  G3 D4 G4 D5
      { notes: [55, 64, 67, 76], startSec: 0.72 },  // G6: G3 E4 G4 E5
      { notes: [55, 62, 67, 74], startSec: 1.02 },  // G:  G3 D4 G4 D5
      { notes: [55, 62, 67, 71], startSec: 1.52 },  // G:  G3 D4 G4 B4
      { notes: [50, 62, 69, 74], startSec: 2.65 },  // D7: D3 D4 A4 D5
      { notes: [55, 62, 67, 71], startSec: 3.45 },  // G:  G3 D4 G4 B4
    ],
  },
  {
    title: 'O Come, All Ye Faithful',
    durationSec: 4.9,
    chords: [
      // "O come, all ye faith-ful" (G major processional SATB)
      { notes: [55, 62, 67, 79], startSec: 0.0 },   // G:  G3 D4 G4 G5
      { notes: [55, 62, 67, 74], startSec: 0.75 },  // G:  G3 D4 G4 D5
      { notes: [50, 62, 66, 81], startSec: 1.45 },  // D:  D3 D4 F#4 A5
      { notes: [50, 62, 69, 74], startSec: 2.25 },  // D:  D3 D4 A4 D5
      { notes: [55, 62, 67, 83], startSec: 3.0 },   // G:  G3 D4 G4 B5
      { notes: [48, 64, 67, 79], startSec: 3.75 },  // C->G cadence
    ],
  },
  {
    title: 'We Wish You a Merry Christmas',
    durationSec: 4.7,
    chords: [
      // "And a Hap-py New Year!" (C -> D7 -> G festive choral cadence)
      { notes: [55, 62, 67, 79], startSec: 0.0 },   // G:  G3 D4 G4 G5
      { notes: [52, 59, 67, 76], startSec: 0.7 },   // Em: E3 B3 G4 E5
      { notes: [48, 60, 67, 76], startSec: 1.45 },  // C:  C3 C4 G4 E5
      { notes: [50, 60, 66, 81], startSec: 2.25 },  // D7: D3 C4 F#4 A5
      { notes: [50, 60, 66, 78], startSec: 2.95 },  // D7: D3 C4 F#4 F#5
      { notes: [55, 62, 71, 79], startSec: 3.55 },  // G:  G3 D4 B4 G5
    ],
  },
];
