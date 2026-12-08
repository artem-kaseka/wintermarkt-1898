import type {
  ApertureFStop,
  FocalLengthMm,
  HUDState,
  QualityPreset,
  RendererBackend,
  TimeMood,
  TrainState,
  TreeLightMode,
  WeatherIntensity,
} from '../types/MarketTypes';

export interface HUDCallbacks {
  onEnterMarket: () => void;
  onSelectMood: (mood: TimeMood) => void;
  onCycleWeather: () => void;
  onTogglePhotoMode: () => void;
  onSelectFocalLength: (mm: FocalLengthMm) => void;
  onSelectAperture: (fStop: ApertureFStop) => void;
  onToggleMute: () => void;
  onNextCarol?: () => void;
  onCycleQuality?: () => void;
  onToggleMusic?: () => void;
  onLaunchFireworks?: () => void;
  onToggleTour?: () => void;
  onCapturePhoto?: () => void;
}

const STYLE_ELEMENT_ID = 'wm-hud-scoped-styles';

const FOCAL_LENGTHS: readonly FocalLengthMm[] = [24, 35, 50, 85];
const APERTURES: readonly ApertureFStop[] = [1.4, 2.8, 5.6, 11];

const MOOD_OPTIONS: readonly { id: TimeMood; key: string; label: string }[] = [
  { id: 'blue-hour', key: '1', label: 'Blue Hour' },
  { id: 'deep-night', key: '2', label: 'Deep Night' },
  { id: 'blizzard', key: '3', label: 'Blizzard' },
];

const WEATHER_LABELS: Record<WeatherIntensity, string> = {
  calm: 'Calm',
  snowfall: 'Snowfall',
  blizzard: 'Blizzard',
};

const TREE_MODE_LABELS: Record<TreeLightMode, string> = {
  'classic-warm': 'Classic Warm',
  'twinkling-cascade': 'Twinkling Cascade',
  'nordic-ice-gold': 'Nordic Ice & Gold',
};

const QUALITY_LABELS: Record<QualityPreset, string> = {
  performance: '60 FPS',
  balanced: 'Balanced',
  ultra: 'Ultra',
};

const SVG_SPEAKER_ON = `
<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
  <path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path>
  <path d="M19.07 4.93a10 10 0 0 1 0 14.14"></path>
</svg>`;

const SVG_SPEAKER_MUTED = `
<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
  <line x1="23" y1="9" x2="17" y2="15"></line>
  <line x1="17" y1="9" x2="23" y2="15"></line>
</svg>`;

const SVG_MUSIC_NOTE = `
<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M9 18V5l12-2v13"></path>
  <circle cx="6" cy="18" r="3"></circle>
  <circle cx="18" cy="16" r="3"></circle>
</svg>`;

const SVG_MUSIC_MUTED = `
<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M9 18V5l12-2v13"></path>
  <circle cx="6" cy="18" r="3"></circle>
  <circle cx="18" cy="16" r="3"></circle>
  <line x1="2" y1="2" x2="22" y2="22"></line>
</svg>`;

const SVG_FIREWORKS = `
<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M12 2.5L14.2 9.8L21.5 12L14.2 14.2L12 21.5L9.8 14.2L2.5 12L9.8 9.8L12 2.5Z"></path>
  <path d="M19 3v3"></path>
  <path d="M20.5 4.5h-3"></path>
  <path d="M5 18v2.5"></path>
  <path d="M6.25 19.25h-2.5"></path>
</svg>`;

const SVG_TOUR = `
<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <circle cx="12" cy="12" r="9"></circle>
  <polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"></polygon>
</svg>`;

const SVG_WEATHER_CALM = `
<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>
</svg>`;

const SVG_WEATHER_SNOW = `
<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <line x1="12" y1="2" x2="12" y2="22"></line>
  <line x1="3.34" y1="7" x2="20.66" y2="17"></line>
  <line x1="20.66" y1="7" x2="3.34" y2="17"></line>
  <circle cx="12" cy="12" r="2.2"></circle>
</svg>`;

const SVG_WEATHER_BLIZZARD = `
<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M9.59 4.59A2 2 0 1 1 11 8H2"></path>
  <path d="M12.59 19.41A2 2 0 1 0 14 16H2"></path>
  <path d="M17.73 7.73A2.5 2.5 0 1 1 19.5 12H2"></path>
</svg>`;

const SVG_CAMERA = `
<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"></path>
  <circle cx="12" cy="13" r="4"></circle>
</svg>`;

const SVG_TRAIN = `
<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <rect x="4" y="3" width="16" height="13" rx="2.5"></rect>
  <path d="M4 11h16"></path>
  <path d="M12 3v8"></path>
  <path d="M8 19l-2 3"></path>
  <path d="M16 19l2 3"></path>
  <circle cx="8.5" cy="13.8" r="0.9" fill="currentColor" stroke="none"></circle>
  <circle cx="15.5" cy="13.8" r="0.9" fill="currentColor" stroke="none"></circle>
</svg>`;

const SVG_STAR_CREST = `
<svg viewBox="0 0 36 36" width="24" height="24" fill="none" aria-hidden="true">
  <path d="M18 3L20.9 14.1L32 17L20.9 19.9L18 31L15.1 19.9L4 17L15.1 14.1L18 3Z" fill="rgba(240, 184, 93, 0.22)" stroke="#f0b85d" stroke-width="1.2" stroke-linejoin="round"/>
  <circle cx="18" cy="17" r="2.2" fill="#f7d794"/>
</svg>`;

const SVG_CHEVRON = `
<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <polyline points="18 15 12 9 6 15"></polyline>
</svg>`;

const HUD_STYLES = `
/* Wintermarkt 1898 — Scoped HUD Component Styles */
.wm-hud-layer {
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: var(--wm-z-hud, 10);
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  padding: 18px 20px;
}

/* Warm Glühwein Radiance & Rising Steam Overlay */
.wm-gluhwein-overlay {
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 8;
  opacity: 0;
  transition: opacity 720ms cubic-bezier(0.22, 1, 0.36, 1);
  overflow: hidden;
}

.wm-gluhwein-overlay.is-active {
  opacity: 1;
}

.wm-gluhwein-glow {
  position: absolute;
  left: -10%;
  right: -10%;
  bottom: -24px;
  height: 36vh;
  background: radial-gradient(
    ellipse 62% 88% at 50% 100%,
    rgba(232, 134, 62, 0.26) 0%,
    rgba(210, 96, 48, 0.12) 42%,
    rgba(210, 96, 48, 0) 78%
  );
  animation: wm-amber-breathe 4.4s ease-in-out infinite;
}

.wm-steam-wisp {
  position: absolute;
  bottom: -48px;
  border-radius: 50%;
  background: radial-gradient(
    ellipse at center,
    rgba(255, 236, 206, 0.24) 0%,
    rgba(255, 214, 166, 0.08) 48%,
    rgba(255, 214, 166, 0) 76%
  );
  filter: blur(18px);
  opacity: 0;
  will-change: transform, opacity;
  animation: wm-steam-rise var(--steam-dur, 6.5s) ease-in-out infinite;
  animation-delay: var(--steam-delay, 0s);
}

@keyframes wm-amber-breathe {
  0%, 100% { opacity: 0.85; transform: scaleY(1); }
  50% { opacity: 1; transform: scaleY(1.06); }
}

@keyframes wm-steam-rise {
  0% {
    opacity: 0;
    transform: translate3d(0, 0, 0) scale(0.75);
  }
  20% {
    opacity: 0.72;
  }
  55% {
    opacity: 0.44;
    transform: translate3d(var(--steam-sway, 18px), -18vh, 0) scale(1.18);
  }
  100% {
    opacity: 0;
    transform: translate3d(calc(var(--steam-sway, 18px) * -0.7), -34vh, 0) scale(1.55);
  }
}

/* Photo Mode Corner Viewfinder Brackets */
.wm-photo-frame {
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 9;
  opacity: 0;
  transition: opacity 260ms cubic-bezier(0.22, 1, 0.36, 1);
}

.wm-photo-frame.is-active {
  opacity: 1;
}

.wm-vf-corner {
  position: absolute;
  width: 28px;
  height: 28px;
  border-color: rgba(245, 238, 224, 0.48);
  border-style: solid;
  border-width: 0;
  filter: drop-shadow(0 1px 4px rgba(0, 0, 0, 0.6));
}

.wm-vf-corner--tl { top: 24px; left: 24px; border-top-width: 1.5px; border-left-width: 1.5px; border-top-left-radius: 3px; }
.wm-vf-corner--tr { top: 24px; right: 24px; border-top-width: 1.5px; border-right-width: 1.5px; border-top-right-radius: 3px; }
.wm-vf-corner--bl { bottom: 24px; left: 24px; border-bottom-width: 1.5px; border-left-width: 1.5px; border-bottom-left-radius: 3px; }
.wm-vf-corner--br { bottom: 24px; right: 24px; border-bottom-width: 1.5px; border-right-width: 1.5px; border-bottom-right-radius: 3px; }

.wm-vf-tag {
  position: absolute;
  top: 34px;
  left: 38px;
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-family: var(--wm-font-mono);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: rgba(245, 238, 224, 0.82);
  text-shadow: 0 1px 6px rgba(0, 0, 0, 0.7);
}

.wm-vf-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--wm-accent-gold);
  box-shadow: 0 0 10px rgba(240, 184, 93, 0.85);
}

/* Warm Vintage Postcard Camera Flash Overlay */
.wm-photo-flash {
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 25;
  opacity: 0;
  background: radial-gradient(
    circle at 50% 48%,
    rgba(255, 250, 236, 0.96) 0%,
    rgba(255, 234, 192, 0.82) 56%,
    rgba(242, 194, 120, 0.68) 100%
  );
  will-change: opacity;
}

.wm-photo-flash.is-flashing {
  animation: wm-photo-flash-pulse 260ms cubic-bezier(0.22, 1, 0.36, 1) forwards;
}

@keyframes wm-photo-flash-pulse {
  0% { opacity: 0; }
  14% { opacity: 0.92; }
  100% { opacity: 0; }
}

/* Top-Right Telemetry & Atmosphere Pill */
.wm-top-bar {
  display: flex;
  align-items: flex-start;
  justify-content: flex-end;
  width: 100%;
  pointer-events: none;
}

.wm-telemetry-pill {
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  padding: 5px 8px 5px 11px;
  background: rgba(10, 15, 27, 0.7);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid rgba(255, 232, 194, 0.15);
  border-radius: var(--wm-radius-pill);
  box-shadow: var(--wm-shadow-pill);
  pointer-events: auto;
  max-width: 100%;
}

.wm-pill-divider {
  width: 1px;
  height: 16px;
  background: rgba(255, 232, 194, 0.14);
  margin: 0 2px;
  flex-shrink: 0;
}

.wm-fps {
  display: inline-flex;
  align-items: baseline;
  gap: 3px;
  font-family: var(--wm-font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 12px;
  font-weight: 600;
  color: var(--wm-text-primary);
  min-width: 52px;
  justify-content: flex-end;
}

.wm-fps.is-good .wm-fps-value { color: #b7e4c7; }
.wm-fps.is-mid .wm-fps-value { color: var(--wm-accent-gold); }
.wm-fps.is-low .wm-fps-value { color: #f28b82; }

.wm-fps-unit {
  font-size: 10px;
  font-weight: 500;
  color: var(--wm-text-muted);
  letter-spacing: 0.04em;
}

.wm-badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: var(--wm-radius-pill);
  font-family: var(--wm-font-mono);
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.04em;
  line-height: 1.45;
  white-space: nowrap;
}

.wm-badge-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  flex-shrink: 0;
}

.wm-badge--webgpu {
  background: linear-gradient(135deg, rgba(90, 163, 120, 0.22), rgba(240, 184, 93, 0.18));
  border: 1px solid rgba(140, 214, 164, 0.36);
  color: #d8f5d2;
}

.wm-badge--webgpu .wm-badge-dot {
  background: #6ee7a8;
  box-shadow: 0 0 8px rgba(110, 231, 168, 0.85);
}

.wm-badge--webgl2 {
  background: rgba(155, 196, 242, 0.15);
  border: 1px solid rgba(155, 196, 242, 0.34);
  color: #cde3fc;
}

.wm-badge--webgl2 .wm-badge-dot {
  background: var(--wm-accent-frost);
  box-shadow: 0 0 8px rgba(155, 196, 242, 0.75);
}

.wm-badge--asset {
  background: rgba(255, 244, 224, 0.06);
  border: 1px solid rgba(255, 232, 194, 0.15);
  color: var(--wm-text-secondary);
}

.wm-badge--asset.is-glb {
  background: rgba(240, 184, 93, 0.12);
  border-color: rgba(240, 184, 93, 0.3);
  color: #f6d59c;
}

/* Segmented Mood Selector & Compact Pill Buttons */
.wm-mood-group {
  display: inline-flex;
  align-items: center;
  gap: 2px;
  padding: 2px;
  border-radius: var(--wm-radius-pill);
  background: rgba(6, 10, 19, 0.45);
  border: 1px solid rgba(255, 232, 194, 0.08);
}

.wm-pill-btn {
  appearance: none;
  border: 1px solid transparent;
  background: transparent;
  color: var(--wm-text-secondary);
  font-family: var(--wm-font-sans);
  font-size: 11.5px;
  font-weight: 500;
  line-height: 1;
  padding: 5px 9px;
  border-radius: var(--wm-radius-pill);
  display: inline-flex;
  align-items: center;
  gap: 5px;
  cursor: pointer;
  white-space: nowrap;
  transition: background-color var(--wm-transition-fast),
    border-color var(--wm-transition-fast),
    color var(--wm-transition-fast),
    transform var(--wm-transition-fast);
}

.wm-pill-btn:hover {
  background: rgba(255, 228, 178, 0.1);
  color: var(--wm-text-primary);
}

.wm-pill-btn:active {
  transform: scale(0.97);
}

.wm-pill-btn.is-active {
  background: rgba(240, 184, 93, 0.2);
  border-color: rgba(240, 184, 93, 0.42);
  color: #fde4b4;
  box-shadow: inset 0 1px 0 rgba(255, 244, 220, 0.16);
}

.wm-pill-btn.is-muted {
  background: rgba(228, 98, 98, 0.16);
  border-color: rgba(228, 98, 98, 0.34);
  color: #ffb8b8;
}

.wm-pill-btn.is-muted .wm-carol-label {
  text-decoration: line-through;
  opacity: 0.78;
}

.wm-key-chip {
  font-family: var(--wm-font-mono);
  font-size: 10px;
  font-weight: 600;
  color: rgba(240, 184, 93, 0.85);
  opacity: 0.85;
}

.wm-pill-btn.is-active .wm-key-chip {
  color: var(--wm-accent-gold);
  opacity: 1;
}

.wm-pill-icon-btn {
  padding: 5px 8px;
}

.wm-quality-btn {
  padding: 3.5px 9px;
  font-family: var(--wm-font-mono);
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.03em;
  background: rgba(255, 244, 224, 0.06);
  border-color: rgba(255, 232, 194, 0.18);
  color: var(--wm-text-primary);
}

.wm-quality-btn.is-performance {
  background: rgba(90, 163, 120, 0.18);
  border-color: rgba(140, 214, 164, 0.36);
  color: #d8f5d2;
}

.wm-quality-btn.is-balanced {
  background: rgba(155, 196, 242, 0.14);
  border-color: rgba(155, 196, 242, 0.3);
  color: #dcebff;
}

.wm-quality-btn.is-ultra {
  background: rgba(240, 184, 93, 0.2);
  border-color: rgba(240, 184, 93, 0.45);
  color: #fde4b4;
}

.wm-quality-scale {
  font-size: 9.5px;
  font-weight: 500;
  color: var(--wm-text-muted);
  opacity: 0.9;
}

.wm-quality-scale.is-hidden {
  display: none;
}

/* Ultra-Subtle 4px Reticle Expanding Into Warm Gold Ring */
.wm-reticle {
  position: fixed;
  top: 50%;
  left: 50%;
  width: 4px;
  height: 4px;
  border-radius: 50%;
  transform: translate(-50%, -50%);
  background: rgba(245, 241, 232, 0.78);
  box-shadow: 0 0 6px rgba(0, 0, 0, 0.75);
  pointer-events: none;
  z-index: 12;
  opacity: 1;
  transition: opacity 180ms ease,
    background-color 180ms ease,
    box-shadow 180ms ease,
    transform 180ms cubic-bezier(0.22, 1, 0.36, 1);
}

.wm-reticle::after {
  content: '';
  position: absolute;
  top: 50%;
  left: 50%;
  width: 20px;
  height: 20px;
  border-radius: 50%;
  border: 1.5px solid var(--wm-accent-gold);
  box-shadow: 0 0 14px rgba(240, 184, 93, 0.65),
    inset 0 0 8px rgba(240, 184, 93, 0.22);
  transform: translate(-50%, -50%) scale(0.3);
  opacity: 0;
  transition: transform 200ms cubic-bezier(0.22, 1, 0.36, 1),
    opacity 180ms ease;
}

.wm-reticle.is-focused {
  background: var(--wm-accent-gold);
  box-shadow: 0 0 10px rgba(240, 184, 93, 0.9);
  transform: translate(-50%, -50%) scale(0.95);
}

.wm-reticle.is-focused::after {
  transform: translate(-50%, -50%) scale(1);
  opacity: 1;
}

.wm-reticle.is-hidden {
  opacity: 0;
}

/* Top-Center Toast Notification */
.wm-toast {
  position: fixed;
  left: 50%;
  top: 72px;
  transform: translate(-50%, -8px);
  display: inline-flex;
  align-items: center;
  gap: 9px;
  padding: 9px 18px;
  background: rgba(10, 15, 27, 0.8);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid rgba(240, 184, 93, 0.36);
  border-radius: var(--wm-radius-pill);
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45),
    inset 0 1px 0 rgba(255, 244, 220, 0.12);
  font-size: 13px;
  font-weight: 500;
  color: var(--wm-text-primary);
  letter-spacing: 0.01em;
  pointer-events: none;
  z-index: 22;
  opacity: 0;
  transition: opacity 220ms cubic-bezier(0.22, 1, 0.36, 1),
    transform 220ms cubic-bezier(0.22, 1, 0.36, 1);
  max-width: min(520px, calc(100vw - 36px));
  text-align: center;
}

.wm-toast.is-visible {
  opacity: 1;
  transform: translate(-50%, 0);
}

.wm-toast-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--wm-accent-gold);
  box-shadow: 0 0 10px rgba(240, 184, 93, 0.85);
  flex-shrink: 0;
}

/* Bottom-Center Stack (Interact Prompt, Train Status, Photo Mode Bar) */
.wm-bottom-center {
  position: fixed;
  left: 50%;
  bottom: 22px;
  transform: translateX(-50%);
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10px;
  z-index: 15;
  pointer-events: none;
  max-width: calc(100vw - 32px);
}

.wm-interact-pill {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  padding: 9px 17px 9px 12px;
  background: rgba(11, 16, 28, 0.78);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid rgba(240, 184, 93, 0.38);
  border-radius: var(--wm-radius-pill);
  box-shadow: 0 8px 26px rgba(0, 0, 0, 0.48),
    inset 0 1px 0 rgba(255, 244, 220, 0.14);
  font-size: 13.5px;
  font-weight: 500;
  color: var(--wm-text-primary);
  letter-spacing: 0.01em;
  opacity: 0;
  transform: translateY(8px);
  transition: opacity 160ms cubic-bezier(0.22, 1, 0.36, 1),
    transform 160ms cubic-bezier(0.22, 1, 0.36, 1);
  white-space: nowrap;
}

.wm-interact-pill.is-visible {
  opacity: 1;
  transform: translateY(0);
}

.wm-interact-pill.is-hidden {
  display: none;
}

.wm-train-pill {
  display: inline-flex;
  align-items: center;
  gap: 9px;
  padding: 7px 14px;
  background: rgba(11, 16, 28, 0.72);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid rgba(240, 184, 93, 0.26);
  border-radius: var(--wm-radius-pill);
  box-shadow: var(--wm-shadow-pill);
  font-size: 12px;
  font-weight: 500;
  color: var(--wm-text-primary);
  white-space: nowrap;
  opacity: 0;
  transform: translateY(6px);
  transition: opacity 220ms ease, transform 220ms ease;
}

.wm-train-pill.is-visible {
  opacity: 1;
  transform: translateY(0);
}

.wm-train-pill.is-hidden {
  display: none;
}

.wm-train-icon {
  color: var(--wm-accent-gold);
  display: inline-flex;
  align-items: center;
}

.wm-train-meta {
  font-family: var(--wm-font-mono);
  font-size: 11px;
  font-weight: 600;
  color: var(--wm-accent-gold);
  padding: 2px 7px;
  border-radius: var(--wm-radius-pill);
  background: rgba(240, 184, 93, 0.14);
  border: 1px solid rgba(240, 184, 93, 0.28);
}

/* Subtle Live Cinematic Tour Banner Pill */
.wm-tour-pill {
  display: inline-flex;
  align-items: center;
  gap: 9px;
  padding: 6px 10px 6px 14px;
  background: rgba(11, 16, 28, 0.74);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid rgba(240, 184, 93, 0.32);
  border-radius: var(--wm-radius-pill);
  box-shadow: var(--wm-shadow-pill);
  font-size: 12px;
  font-weight: 500;
  color: var(--wm-text-primary);
  white-space: nowrap;
  pointer-events: auto;
  opacity: 0;
  transform: translateY(6px);
  transition: opacity 220ms ease, transform 220ms ease;
}

.wm-tour-pill.is-visible {
  opacity: 1;
  transform: translateY(0);
}

.wm-tour-pill.is-hidden {
  display: none;
}

.wm-tour-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--wm-accent-gold);
  box-shadow: 0 0 10px rgba(240, 184, 93, 0.85);
  flex-shrink: 0;
  animation: wm-tour-pulse 2.2s ease-in-out infinite;
}

@keyframes wm-tour-pulse {
  0%, 100% { opacity: 0.55; transform: scale(0.9); }
  50% { opacity: 1; transform: scale(1.15); }
}

.wm-tour-icon {
  color: var(--wm-accent-gold);
  display: inline-flex;
  align-items: center;
}

.wm-tour-exit-btn {
  appearance: none;
  border: 1px solid rgba(240, 184, 93, 0.28);
  background: rgba(240, 184, 93, 0.14);
  color: #fde4b4;
  font-family: var(--wm-font-mono);
  font-size: 10.5px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: var(--wm-radius-pill);
  cursor: pointer;
  transition: background-color var(--wm-transition-fast),
    border-color var(--wm-transition-fast),
    color var(--wm-transition-fast);
}

.wm-tour-exit-btn:hover {
  background: rgba(240, 184, 93, 0.26);
  border-color: rgba(240, 184, 93, 0.52);
  color: #fff2d6;
}

/* Photo / Cinematic Drone Mode Viewfinder Control Bar */
.wm-photo-bar {
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  justify-content: center;
  gap: 8px;
  padding: 7px 12px;
  background: rgba(9, 13, 24, 0.8);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid rgba(240, 184, 93, 0.3);
  border-radius: var(--wm-radius-pill);
  box-shadow: 0 12px 34px rgba(0, 0, 0, 0.52),
    inset 0 1px 0 rgba(255, 244, 220, 0.12);
  pointer-events: auto;
  opacity: 0;
  transform: translateY(10px);
  transition: opacity 220ms cubic-bezier(0.22, 1, 0.36, 1),
    transform 220ms cubic-bezier(0.22, 1, 0.36, 1);
}

.wm-photo-bar.is-visible {
  opacity: 1;
  transform: translateY(0);
}

.wm-photo-bar.is-hidden {
  display: none;
}

.wm-photo-group {
  display: inline-flex;
  align-items: center;
  gap: 3px;
}

.wm-photo-label {
  font-family: var(--wm-font-mono);
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--wm-text-muted);
  margin: 0 5px 0 3px;
}

.wm-lens-btn {
  appearance: none;
  border: 1px solid transparent;
  background: rgba(255, 244, 224, 0.04);
  color: var(--wm-text-secondary);
  font-family: var(--wm-font-mono);
  font-size: 11.5px;
  font-weight: 600;
  padding: 5px 9px;
  border-radius: var(--wm-radius-pill);
  cursor: pointer;
  transition: background-color var(--wm-transition-fast),
    border-color var(--wm-transition-fast),
    color var(--wm-transition-fast);
}

.wm-lens-btn:hover {
  background: rgba(255, 228, 178, 0.12);
  color: var(--wm-text-primary);
}

.wm-lens-btn.is-active {
  background: rgba(240, 184, 93, 0.24);
  border-color: rgba(240, 184, 93, 0.55);
  color: #fee6b8;
}

.wm-shutter-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 11px;
  background: linear-gradient(
    180deg,
    rgba(244, 193, 102, 0.94) 0%,
    rgba(216, 148, 56, 0.92) 100%
  );
  border-color: rgba(252, 212, 134, 0.68);
  color: #191106;
  font-family: var(--wm-font-sans);
  font-weight: 650;
  box-shadow: 0 4px 14px rgba(240, 184, 93, 0.28),
    inset 0 1px 0 rgba(255, 250, 236, 0.52);
  transition: background var(--wm-transition-fast),
    border-color var(--wm-transition-fast),
    box-shadow var(--wm-transition-fast),
    transform var(--wm-transition-fast);
}

.wm-shutter-btn:hover {
  background: linear-gradient(
    180deg,
    rgba(250, 206, 122, 0.98) 0%,
    rgba(226, 158, 66, 0.96) 100%
  );
  border-color: rgba(255, 224, 156, 0.85);
  color: #140d04;
  box-shadow: 0 6px 18px rgba(240, 184, 93, 0.42),
    inset 0 1px 0 rgba(255, 250, 236, 0.64);
}

.wm-shutter-btn:active {
  transform: scale(0.96);
}

.wm-shutter-btn .wm-key-chip {
  color: rgba(25, 17, 6, 0.82);
  background: rgba(25, 17, 6, 0.12);
  border-radius: 4px;
  padding: 1px 4px;
  opacity: 1;
}

/* Bottom-Left Collapsible Controls Legend */
.wm-bottom-bar {
  display: flex;
  align-items: flex-end;
  justify-content: flex-start;
  width: 100%;
  pointer-events: none;
}

.wm-help-wrap {
  position: relative;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 8px;
  pointer-events: none;
}

.wm-help-panel {
  width: 302px;
  max-height: calc(100vh - 96px);
  overflow-y: auto;
  padding: 13px 15px;
  background: rgba(10, 15, 27, 0.78);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid rgba(255, 232, 194, 0.16);
  border-radius: var(--wm-radius-md);
  box-shadow: var(--wm-shadow-panel);
  pointer-events: auto;
  opacity: 0;
  transform: translateY(8px) scale(0.98);
  transform-origin: bottom left;
  visibility: hidden;
  transition: opacity 200ms cubic-bezier(0.22, 1, 0.36, 1),
    transform 200ms cubic-bezier(0.22, 1, 0.36, 1),
    visibility 200ms;
}

.wm-help-panel.is-open {
  opacity: 1;
  transform: translateY(0) scale(1);
  visibility: visible;
}

.wm-help-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 10px;
  padding-bottom: 7px;
  border-bottom: 1px solid rgba(255, 232, 194, 0.1);
}

.wm-help-title {
  font-family: var(--wm-font-serif);
  font-size: 13px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #f6ddb0;
}

.wm-help-list {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 5px 11px;
  align-items: center;
  margin: 0;
  padding: 0;
}

.wm-help-keys {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.wm-help-desc {
  font-size: 12px;
  color: var(--wm-text-secondary);
}

.wm-help-footer {
  margin-top: 10px;
  padding-top: 8px;
  border-top: 1px solid rgba(255, 232, 194, 0.1);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 11px;
  color: var(--wm-text-muted);
}

.wm-help-footer-val {
  color: #e9d2a4;
  font-weight: 500;
}

.wm-help-toggle {
  appearance: none;
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 6px 12px 6px 9px;
  background: rgba(10, 15, 27, 0.68);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid rgba(255, 232, 194, 0.16);
  border-radius: var(--wm-radius-pill);
  box-shadow: var(--wm-shadow-pill);
  color: var(--wm-text-secondary);
  font-family: var(--wm-font-sans);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  pointer-events: auto;
  transition: background-color var(--wm-transition-fast),
    border-color var(--wm-transition-fast),
    color var(--wm-transition-fast);
}

.wm-help-toggle:hover {
  background: rgba(18, 25, 42, 0.82);
  border-color: rgba(240, 184, 93, 0.34);
  color: var(--wm-text-primary);
}

.wm-help-chevron {
  display: inline-flex;
  transition: transform 200ms cubic-bezier(0.22, 1, 0.36, 1);
  opacity: 0.72;
}

.wm-help-toggle.is-open .wm-help-chevron {
  transform: rotate(180deg);
}

@media (max-width: 820px) {
  .wm-telemetry-pill {
    border-radius: var(--wm-radius-md);
    justify-content: flex-end;
  }
}

@media (max-width: 560px) {
  .wm-hud-layer {
    padding: 12px;
  }

  .wm-pill-label-hide-sm {
    display: none;
  }
}
`;

const stripLeadingEKey = (prompt: string): string =>
  prompt.replace(/^\s*\[\s*E\s*\]\s*/i, '').trim();

/**
 * Minimalist dark frosted-glass HUD for Wintermarkt 1898.
 * Manages welcome overlay, live telemetry & mood/weather bar, contextual
 * interaction reticle/pill, Winterbahn station indicator, photo/drone mode bar,
 * warm Glühwein steam overlay, collapsible controls legend, and toast alerts.
 */
export class HUD {
  private readonly container: HTMLElement;
  private readonly callbacks: HUDCallbacks;
  private readonly ownedNodes: Node[] = [];
  private styleEl: HTMLStyleElement | null = null;
  private disposed = false;

  // Root & ambient overlays
  private hudLayer!: HTMLDivElement;
  private gluhweinOverlay!: HTMLDivElement;
  private photoFrame!: HTMLDivElement;
  private photoFlashEl!: HTMLDivElement;
  private reticleEl!: HTMLDivElement;
  private toastEl!: HTMLDivElement;
  private toastTextEl!: HTMLSpanElement;

  // Welcome 2.5D parallax cover overlay
  private welcomeBackdrop!: HTMLDivElement;
  private enterBtn!: HTMLButtonElement;
  private loadingBlockEl!: HTMLDivElement;
  private loadingFillEl!: HTMLDivElement;
  private loadingTextEl!: HTMLSpanElement;

  // 2.5D welcome cover parallax & parting reveal state
  private coverParallaxTargetX = 0;
  private coverParallaxTargetY = 0;
  private coverParallaxX = 0;
  private coverParallaxY = 0;
  private coverParallaxRafId: number | null = null;
  private coverParallaxLastTs = 0;
  private coverParallaxAttached = false;
  private welcomeHideTimerId: number | null = null;
  private loadingProgressPct = 12;

  // Top-right telemetry & atmosphere controls
  private fpsWrapEl!: HTMLDivElement;
  private fpsValueEl!: HTMLSpanElement;
  private backendBadgeEl!: HTMLSpanElement;
  private backendTextEl!: HTMLSpanElement;
  private assetBadgeEl!: HTMLSpanElement;
  private qualityBtn!: HTMLButtonElement;
  private qualityTextEl!: HTMLSpanElement;
  private qualityScaleEl!: HTMLSpanElement;
  private moodButtons = new Map<TimeMood, HTMLButtonElement>();
  private weatherBtn!: HTMLButtonElement;
  private weatherIconEl!: HTMLSpanElement;
  private weatherTextEl!: HTMLSpanElement;
  private fireworksBtn!: HTMLButtonElement;
  private tourBtn!: HTMLButtonElement;
  private photoToggleBtn!: HTMLButtonElement;
  private carolBtn!: HTMLButtonElement;
  private carolIconEl!: HTMLSpanElement;
  private carolTextEl!: HTMLSpanElement;
  private muteBtn!: HTMLButtonElement;
  private muteIconEl!: HTMLSpanElement;

  // Bottom-center contextual stack
  private bottomCenterEl!: HTMLDivElement;
  private interactPillEl!: HTMLDivElement;
  private interactTextEl!: HTMLSpanElement;
  private trainPillEl!: HTMLDivElement;
  private trainTextEl!: HTMLSpanElement;
  private trainMetaEl!: HTMLSpanElement;
  private tourPillEl!: HTMLDivElement;
  private photoBarEl!: HTMLDivElement;
  private focalButtons = new Map<FocalLengthMm, HTMLButtonElement>();
  private apertureButtons = new Map<ApertureFStop, HTMLButtonElement>();

  // Bottom-left collapsible controls legend
  private helpPanelEl!: HTMLDivElement;
  private helpToggleBtn!: HTMLButtonElement;
  private helpTreeModeEl!: HTMLSpanElement;
  private helpHeadBobEl!: HTMLSpanElement;

  // UI state & frame-diff caches (prevents DOM thrashing at 60-120fps)
  private welcomeVisible = true;
  private loadingStage: string | null = null;
  private helpOpen = false;
  private toastTimerId: number | null = null;
  private photoFlashTimerId: number | null = null;
  private lastPhotoEnabled = false;
  private lastTourActive = false;
  private lastFocusedActive = false;

  private cachedFps: number | null = null;
  private cachedBackend: RendererBackend | null = null;
  private cachedAssetSource: string | null = null;
  private cachedQuality: QualityPreset | null = null;
  private cachedRenderScalePct: number | null = null;
  private cachedCarol: string | null = null;
  private cachedMood: TimeMood | null = null;
  private cachedWeather: WeatherIntensity | null = null;
  private cachedTreeMode: TreeLightMode | null = null;
  private cachedHoldingGluhwein: boolean | null = null;
  private cachedTrainKey: string | null = null;
  private cachedFocal: FocalLengthMm | null = null;
  private cachedAperture: ApertureFStop | null = null;
  private cachedFocusedPrompt: string | null = null;
  private cachedHeadBob: boolean | null = null;
  private cachedMuted: boolean | null = null;
  private cachedMusicMuted: boolean | null = null;
  private cachedTourActive: boolean | null = null;
  private cachedIsLocked: boolean | null = null;

  constructor(container: HTMLElement, callbacks: HUDCallbacks) {
    this.container = container;
    this.callbacks = callbacks;

    this.injectScopedStyles();
    this.buildDOM();
    this.attachCoverParallax();
    this.syncReticleVisibility();
  }

  public setLoading(stage: string | null): void {
    if (this.disposed) return;
    this.loadingStage = stage;

    if (stage === null || stage.trim().length === 0) {
      this.loadingProgressPct = 100;
      this.loadingFillEl.style.width = '100%';
      this.loadingBlockEl.classList.add('is-idle');
      this.loadingTextEl.textContent = '';
      this.enterBtn.disabled = false;
      this.enterBtn.classList.add('is-ready');
      this.enterBtn.setAttribute('aria-busy', 'false');
    } else {
      this.loadingTextEl.textContent = stage;
      this.loadingFillEl.style.width = `${this.estimateLoadingProgress(stage)}%`;
      this.loadingBlockEl.classList.remove('is-idle');
      this.enterBtn.disabled = true;
      this.enterBtn.classList.remove('is-ready');
      this.enterBtn.setAttribute('aria-busy', 'true');
    }
  }

  public showWelcome(visible = true): void {
    if (this.disposed) return;

    if (this.welcomeHideTimerId !== null) {
      window.clearTimeout(this.welcomeHideTimerId);
      this.welcomeHideTimerId = null;
    }

    if (visible) {
      this.welcomeVisible = true;
      this.welcomeBackdrop.classList.remove('is-gone', 'is-entering', 'is-hidden');
      this.welcomeBackdrop.setAttribute('aria-hidden', 'false');
      this.resetCoverParallax();
      this.attachCoverParallax();
    } else {
      const alreadyGone =
        !this.welcomeVisible &&
        this.welcomeBackdrop.classList.contains('is-gone');
      this.welcomeVisible = false;
      this.detachCoverParallax();
      this.welcomeBackdrop.classList.remove('is-parallax-active');
      this.welcomeBackdrop.setAttribute('aria-hidden', 'true');

      if (!alreadyGone) {
        const reducedMotion = this.prefersReducedMotion();
        if (reducedMotion) {
          this.welcomeBackdrop.classList.add('is-hidden');
          this.welcomeHideTimerId = window.setTimeout(() => {
            this.welcomeHideTimerId = null;
            if (!this.welcomeVisible && !this.disposed) {
              this.welcomeBackdrop.classList.add('is-gone');
            }
          }, 190);
        } else {
          // Force style commit before triggering the 0.75s parting zoom-through reveal
          void this.welcomeBackdrop.offsetWidth;
          this.welcomeBackdrop.classList.add('is-entering');
          this.welcomeHideTimerId = window.setTimeout(() => {
            this.welcomeHideTimerId = null;
            if (!this.welcomeVisible && !this.disposed) {
              this.welcomeBackdrop.classList.remove('is-entering');
              this.welcomeBackdrop.classList.add('is-hidden', 'is-gone');
            }
          }, 780);
        }
      }
    }

    this.syncReticleVisibility();
    this.syncOverlayDependents();
  }

  public update(state: HUDState): void {
    if (this.disposed) return;

    // 1. Live FPS readout
    const roundedFps = Math.max(0, Math.round(state.fps));
    if (roundedFps !== this.cachedFps) {
      this.cachedFps = roundedFps;
      this.fpsValueEl.textContent = String(roundedFps);
      this.fpsWrapEl.classList.toggle('is-good', roundedFps >= 50);
      this.fpsWrapEl.classList.toggle('is-mid', roundedFps >= 30 && roundedFps < 50);
      this.fpsWrapEl.classList.toggle('is-low', roundedFps < 30);
    }

    // 2. Renderer backend badge (WebGPU emerald/gold vs WebGL2 ice-blue)
    if (state.backend !== this.cachedBackend) {
      this.cachedBackend = state.backend;
      this.backendTextEl.textContent = state.backend;
      const isWebGPU = state.backend === 'WebGPU';
      this.backendBadgeEl.classList.toggle('wm-badge--webgpu', isWebGPU);
      this.backendBadgeEl.classList.toggle('wm-badge--webgl2', !isWebGPU);
    }

    // 3. Asset source badge (GLB / Procedural)
    if (state.assetSource !== this.cachedAssetSource) {
      this.cachedAssetSource = state.assetSource;
      this.assetBadgeEl.textContent = state.assetSource;
      this.assetBadgeEl.classList.toggle(
        'is-glb',
        state.assetSource.toLowerCase().includes('glb'),
      );
    }

    // 3b. Graphics quality preset & adaptive DRS scale pill
    const quality: QualityPreset = state.quality ?? 'balanced';
    const renderScalePct = Math.round(
      Math.max(0.5, Math.min(1, state.renderScale ?? 1)) * 100,
    );
    if (
      quality !== this.cachedQuality ||
      renderScalePct !== this.cachedRenderScalePct
    ) {
      this.cachedQuality = quality;
      this.cachedRenderScalePct = renderScalePct;
      const qualityLabel = QUALITY_LABELS[quality];
      this.qualityTextEl.textContent = qualityLabel;
      this.qualityBtn.classList.toggle('is-performance', quality === 'performance');
      this.qualityBtn.classList.toggle('is-balanced', quality === 'balanced');
      this.qualityBtn.classList.toggle('is-ultra', quality === 'ultra');
      const showScale = renderScalePct < 99;
      this.qualityScaleEl.classList.toggle('is-hidden', !showScale);
      if (showScale) {
        this.qualityScaleEl.textContent = `${renderScalePct}%`;
      }
      this.qualityBtn.title = showScale
        ? `Quality: ${qualityLabel} · DRS ${renderScalePct}% (Q)`
        : `Quality: ${qualityLabel} — Click or press Q to cycle`;
    }

    // 4. Mood selector
    if (state.mood !== this.cachedMood) {
      this.cachedMood = state.mood;
      for (const [moodId, btn] of this.moodButtons.entries()) {
        const active = moodId === state.mood;
        btn.classList.toggle('is-active', active);
        btn.setAttribute('aria-pressed', String(active));
      }
    }

    // 5. Weather indicator
    if (state.weather !== this.cachedWeather) {
      this.cachedWeather = state.weather;
      this.weatherTextEl.textContent = WEATHER_LABELS[state.weather];
      this.weatherIconEl.innerHTML =
        state.weather === 'calm'
          ? SVG_WEATHER_CALM
          : state.weather === 'snowfall'
            ? SVG_WEATHER_SNOW
            : SVG_WEATHER_BLIZZARD;
      this.weatherBtn.classList.toggle('is-active', state.weather === 'blizzard');
    }

    // 6. Audio mute icon, music-only mute indicator & active Christmas carol pill
    const musicMuted = Boolean(state.musicMuted);
    const mutedChanged = state.muted !== this.cachedMuted;
    const musicMutedChanged = musicMuted !== this.cachedMusicMuted;

    if (mutedChanged) {
      this.cachedMuted = state.muted;
      this.muteIconEl.innerHTML = state.muted ? SVG_SPEAKER_MUTED : SVG_SPEAKER_ON;
      this.muteBtn.classList.toggle('is-muted', state.muted);
      this.muteBtn.setAttribute('aria-pressed', String(state.muted));
      this.muteBtn.setAttribute(
        'title',
        state.muted
          ? 'Unmute Audio (M · Shift+M music)'
          : 'Mute Audio (M · Shift+M music)',
      );
    }

    if (musicMutedChanged) {
      this.cachedMusicMuted = musicMuted;
    }

    const carolTitle = state.currentCarol ?? 'O Tannenbaum';
    const carolChanged = carolTitle !== this.cachedCarol;
    if (carolChanged) {
      this.cachedCarol = carolTitle;
      const shortTitle =
        carolTitle.length > 16 ? `${carolTitle.slice(0, 15)}…` : carolTitle;
      this.carolTextEl.textContent = shortTitle;
    }

    if (mutedChanged || musicMutedChanged) {
      const effectiveMusicMuted = state.muted || musicMuted;
      this.carolBtn.classList.toggle('is-muted', effectiveMusicMuted);
      this.carolBtn.setAttribute('aria-pressed', String(musicMuted));
      this.carolIconEl.innerHTML = effectiveMusicMuted
        ? SVG_MUSIC_MUTED
        : SVG_MUSIC_NOTE;
    }

    if (carolChanged || mutedChanged || musicMutedChanged) {
      const pausedSuffix = musicMuted
        ? ' · Music Paused'
        : state.muted
          ? ' · Muted'
          : '';
      this.carolBtn.title = `Christmas Music: ${carolTitle}${pausedSuffix} (N next · Shift+M mute music)`;
    }

    // 6b. Live Cinematic Tour active state
    const tourActive = Boolean(state.tourActive);
    if (tourActive !== this.cachedTourActive) {
      this.cachedTourActive = tourActive;
      this.tourBtn.classList.toggle('is-active', tourActive);
      this.tourBtn.setAttribute('aria-pressed', String(tourActive));
      if (tourActive !== this.lastTourActive) {
        this.lastTourActive = tourActive;
        this.syncOverlayDependents();
        this.syncReticleVisibility();
      }
    }

    // 7. Tree lights & head-bob metadata inside help panel
    if (state.treeMode !== this.cachedTreeMode) {
      this.cachedTreeMode = state.treeMode;
      this.helpTreeModeEl.textContent = TREE_MODE_LABELS[state.treeMode];
    }

    if (state.headBobEnabled !== this.cachedHeadBob) {
      this.cachedHeadBob = state.headBobEnabled;
      this.helpHeadBobEl.textContent = state.headBobEnabled ? 'On' : 'Off';
    }

    // 8. Warm Glühwein steam overlay
    if (state.holdingGluhwein !== this.cachedHoldingGluhwein) {
      this.cachedHoldingGluhwein = state.holdingGluhwein;
      this.gluhweinOverlay.classList.toggle('is-active', state.holdingGluhwein);
    }

    // 9. Pointer-lock state attribute
    if (state.isLocked !== this.cachedIsLocked) {
      this.cachedIsLocked = state.isLocked;
      this.hudLayer.dataset.locked = state.isLocked ? 'true' : 'false';
    }

    // 10. Photo / Cinematic Drone mode bar & viewfinder brackets
    if (state.photoMode.enabled !== this.lastPhotoEnabled) {
      this.lastPhotoEnabled = state.photoMode.enabled;
      this.photoToggleBtn.classList.toggle('is-active', state.photoMode.enabled);
      this.photoToggleBtn.setAttribute(
        'aria-pressed',
        String(state.photoMode.enabled),
      );
      this.syncOverlayDependents();
      this.syncReticleVisibility();
    }

    if (state.photoMode.focalLength !== this.cachedFocal) {
      this.cachedFocal = state.photoMode.focalLength;
      for (const [mm, btn] of this.focalButtons.entries()) {
        const active = mm === state.photoMode.focalLength;
        btn.classList.toggle('is-active', active);
        btn.setAttribute('aria-pressed', String(active));
      }
    }

    if (state.photoMode.aperture !== this.cachedAperture) {
      this.cachedAperture = state.photoMode.aperture;
      for (const [fStop, btn] of this.apertureButtons.entries()) {
        const active = fStop === state.photoMode.aperture;
        btn.classList.toggle('is-active', active);
        btn.setAttribute('aria-pressed', String(active));
      }
    }

    // 11. Center reticle focus & bottom-center contextual interaction prompt
    const focused = state.focusedInteractable;
    const focusedPrompt = focused ? stripLeadingEKey(focused.prompt) : null;
    const focusedActive = focusedPrompt !== null && focusedPrompt.length > 0;

    if (
      focusedActive !== this.lastFocusedActive ||
      focusedPrompt !== this.cachedFocusedPrompt
    ) {
      this.lastFocusedActive = focusedActive;
      this.cachedFocusedPrompt = focusedPrompt;

      this.reticleEl.classList.toggle('is-focused', focusedActive);
      if (focusedActive && focusedPrompt) {
        this.interactTextEl.textContent = focusedPrompt;
      }
      this.syncInteractPillVisibility();
    }

    // 12. Winterbahn station / riding status indicator
    this.updateTrainStatus(
      state.ridingTrain,
      state.trainState,
      state.stationStopRemaining,
    );
  }

  public triggerPhotoFlash(): void {
    if (this.disposed) return;

    if (this.photoFlashTimerId !== null) {
      window.clearTimeout(this.photoFlashTimerId);
      this.photoFlashTimerId = null;
    }

    this.photoFlashEl.classList.remove('is-flashing');
    // Force reflow so consecutive postcard snaps replay the 260ms pulse cleanly
    void this.photoFlashEl.offsetWidth;
    this.photoFlashEl.classList.add('is-flashing');

    this.photoFlashTimerId = window.setTimeout(() => {
      this.photoFlashTimerId = null;
      this.photoFlashEl.classList.remove('is-flashing');
    }, 270);
  }

  public showToast(message: string, durationMs = 3200): void {
    if (this.disposed) return;

    if (this.toastTimerId !== null) {
      window.clearTimeout(this.toastTimerId);
      this.toastTimerId = null;
    }

    this.toastTextEl.textContent = message;
    this.toastEl.classList.add('is-visible');

    const safeDuration = Math.max(800, durationMs);
    this.toastTimerId = window.setTimeout(() => {
      this.toastTimerId = null;
      this.toastEl.classList.remove('is-visible');
    }, safeDuration);
  }

  public toggleHelp(visible?: boolean): void {
    if (this.disposed) return;
    this.helpOpen = typeof visible === 'boolean' ? visible : !this.helpOpen;
    this.helpPanelEl.classList.toggle('is-open', this.helpOpen);
    this.helpToggleBtn.classList.toggle('is-open', this.helpOpen);
    this.helpToggleBtn.setAttribute('aria-expanded', String(this.helpOpen));
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    this.detachCoverParallax();

    if (this.welcomeHideTimerId !== null) {
      window.clearTimeout(this.welcomeHideTimerId);
      this.welcomeHideTimerId = null;
    }

    if (this.toastTimerId !== null) {
      window.clearTimeout(this.toastTimerId);
      this.toastTimerId = null;
    }

    if (this.photoFlashTimerId !== null) {
      window.clearTimeout(this.photoFlashTimerId);
      this.photoFlashTimerId = null;
    }

    for (const node of this.ownedNodes) {
      if (node.parentNode) {
        node.parentNode.removeChild(node);
      }
    }
    this.ownedNodes.length = 0;

    if (this.styleEl && this.styleEl.parentNode) {
      this.styleEl.parentNode.removeChild(this.styleEl);
    }
    this.styleEl = null;

    this.moodButtons.clear();
    this.focalButtons.clear();
    this.apertureButtons.clear();
  }

  // ---------------------------------------------------------------------------
  // Private DOM construction & state sync helpers
  // ---------------------------------------------------------------------------

  private injectScopedStyles(): void {
    if (typeof document === 'undefined') return;
    const existing = document.getElementById(STYLE_ELEMENT_ID);
    if (existing) {
      return;
    }
    const style = document.createElement('style');
    style.id = STYLE_ELEMENT_ID;
    style.textContent = HUD_STYLES;
    document.head.appendChild(style);
    this.styleEl = style;
  }

  private buildDOM(): void {
    // 1. Warm Glühwein ambient radiance & animated rising steam wisps
    this.gluhweinOverlay = this.createEl('div', 'wm-gluhwein-overlay');
    this.gluhweinOverlay.setAttribute('aria-hidden', 'true');
    const glow = this.createEl('div', 'wm-gluhwein-glow');
    this.gluhweinOverlay.appendChild(glow);

    const wispConfigs = [
      { left: '26%', width: '160px', height: '140px', dur: '6.8s', delay: '0s', sway: '22px' },
      { left: '39%', width: '200px', height: '165px', dur: '7.6s', delay: '-2.1s', sway: '-18px' },
      { left: '50%', width: '185px', height: '155px', dur: '6.2s', delay: '-4.2s', sway: '16px' },
      { left: '61%', width: '210px', height: '170px', dur: '8.1s', delay: '-1.3s', sway: '-24px' },
      { left: '72%', width: '155px', height: '135px', dur: '7.1s', delay: '-3.5s', sway: '20px' },
    ];
    for (const cfg of wispConfigs) {
      const wisp = this.createEl('div', 'wm-steam-wisp');
      wisp.style.left = cfg.left;
      wisp.style.width = cfg.width;
      wisp.style.height = cfg.height;
      wisp.style.setProperty('--steam-dur', cfg.dur);
      wisp.style.setProperty('--steam-delay', cfg.delay);
      wisp.style.setProperty('--steam-sway', cfg.sway);
      this.gluhweinOverlay.appendChild(wisp);
    }

    // 2. Photo / Cinematic Drone Mode viewfinder corner brackets
    this.photoFrame = this.createEl('div', 'wm-photo-frame');
    this.photoFrame.setAttribute('aria-hidden', 'true');
    for (const corner of ['tl', 'tr', 'bl', 'br']) {
      this.photoFrame.appendChild(
        this.createEl('div', `wm-vf-corner wm-vf-corner--${corner}`),
      );
    }
    const vfTag = this.createEl('div', 'wm-vf-tag');
    vfTag.appendChild(this.createEl('span', 'wm-vf-dot'));
    const vfLabel = document.createElement('span');
    vfLabel.textContent = 'PHOTO · DRONE';
    vfTag.appendChild(vfLabel);
    this.photoFrame.appendChild(vfTag);

    // 2b. Warm Vintage Camera Flash Overlay
    this.photoFlashEl = this.createEl('div', 'wm-photo-flash');
    this.photoFlashEl.setAttribute('aria-hidden', 'true');

    // 3. Center Reticle
    this.reticleEl = this.createEl('div', 'wm-reticle');
    this.reticleEl.setAttribute('aria-hidden', 'true');

    // 4. Top-Center Toast Notification
    this.toastEl = this.createEl('div', 'wm-toast');
    this.toastEl.setAttribute('role', 'status');
    this.toastEl.appendChild(this.createEl('span', 'wm-toast-dot'));
    this.toastTextEl = document.createElement('span');
    this.toastEl.appendChild(this.toastTextEl);

    // 5. Main HUD Layer (Top bar + Bottom-left controls)
    this.hudLayer = this.createEl('div', 'wm-hud-layer');
    this.hudLayer.appendChild(this.buildTopBar());
    this.hudLayer.appendChild(this.buildBottomLeftControls());

    // 6. Bottom-Center Stack (Interact prompt + Train status + Photo bar)
    this.bottomCenterEl = this.buildBottomCenterStack();

    // 7. Welcome Overlay
    this.welcomeBackdrop = this.buildWelcomeOverlay();

    // Mount all nodes cleanly into container
    this.mountNode(this.gluhweinOverlay);
    this.mountNode(this.photoFrame);
    this.mountNode(this.photoFlashEl);
    this.mountNode(this.hudLayer);
    this.mountNode(this.reticleEl);
    this.mountNode(this.toastEl);
    this.mountNode(this.bottomCenterEl);
    this.mountNode(this.welcomeBackdrop);
  }

  private buildTopBar(): HTMLDivElement {
    const topBar = this.createEl('div', 'wm-top-bar');
    const pill = this.createEl('div', 'wm-telemetry-pill hud-interactive');

    // Live FPS readout
    this.fpsWrapEl = this.createEl('div', 'wm-fps is-good');
    this.fpsValueEl = this.createEl('span', 'wm-fps-value');
    this.fpsValueEl.textContent = '--';
    const fpsUnit = this.createEl('span', 'wm-fps-unit');
    fpsUnit.textContent = 'FPS';
    this.fpsWrapEl.append(this.fpsValueEl, fpsUnit);
    pill.appendChild(this.fpsWrapEl);

    // Renderer backend badge
    this.backendBadgeEl = this.createEl('span', 'wm-badge wm-badge--webgpu');
    this.backendBadgeEl.appendChild(this.createEl('span', 'wm-badge-dot'));
    this.backendTextEl = document.createElement('span');
    this.backendTextEl.textContent = 'WebGPU';
    this.backendBadgeEl.appendChild(this.backendTextEl);
    pill.appendChild(this.backendBadgeEl);

    // Asset source badge
    this.assetBadgeEl = this.createEl('span', 'wm-badge wm-badge--asset');
    this.assetBadgeEl.textContent = 'Procedural';
    pill.appendChild(this.assetBadgeEl);

    // Clickable Quality Preset Pill ([Q] 60 FPS / Balanced / Ultra)
    this.qualityBtn = this.createEl(
      'button',
      'wm-pill-btn wm-quality-btn is-balanced',
    ) as HTMLButtonElement;
    this.qualityBtn.type = 'button';
    this.qualityBtn.title = 'Quality: Balanced — Click or press Q to cycle';
    const qualityKey = this.createEl('span', 'wm-key-chip');
    qualityKey.textContent = 'Q';
    this.qualityTextEl = document.createElement('span');
    this.qualityTextEl.textContent = QUALITY_LABELS.balanced;
    this.qualityScaleEl = this.createEl('span', 'wm-quality-scale is-hidden');
    this.qualityBtn.append(qualityKey, this.qualityTextEl, this.qualityScaleEl);
    this.qualityBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      this.callbacks.onCycleQuality?.();
    });
    pill.appendChild(this.qualityBtn);

    pill.appendChild(this.createEl('span', 'wm-pill-divider'));

    // Clickable Mood Selector (1 Blue Hour / 2 Deep Night / 3 Blizzard)
    const moodGroup = this.createEl('div', 'wm-mood-group');
    moodGroup.setAttribute('role', 'group');
    moodGroup.setAttribute('aria-label', 'Atmosphere mood');

    for (const option of MOOD_OPTIONS) {
      const btn = this.createEl('button', 'wm-pill-btn') as HTMLButtonElement;
      btn.type = 'button';
      btn.setAttribute('aria-pressed', 'false');
      btn.title = `${option.label} (${option.key})`;

      const keyChip = this.createEl('span', 'wm-key-chip');
      keyChip.textContent = option.key;
      const label = this.createEl('span', 'wm-pill-label-hide-sm');
      label.textContent = option.label;

      btn.append(keyChip, label);
      btn.addEventListener('click', (event) => {
        event.stopPropagation();
        this.callbacks.onSelectMood(option.id);
      });

      this.moodButtons.set(option.id, btn);
      moodGroup.appendChild(btn);
    }
    pill.appendChild(moodGroup);

    pill.appendChild(this.createEl('span', 'wm-pill-divider'));

    // Weather Cycle Button (C)
    this.weatherBtn = this.createEl('button', 'wm-pill-btn') as HTMLButtonElement;
    this.weatherBtn.type = 'button';
    this.weatherBtn.title = 'Cycle Weather (C)';
    this.weatherIconEl = document.createElement('span');
    this.weatherIconEl.style.display = 'inline-flex';
    this.weatherIconEl.innerHTML = SVG_WEATHER_SNOW;
    this.weatherTextEl = this.createEl('span', 'wm-pill-label-hide-sm');
    this.weatherTextEl.textContent = 'Snowfall';
    const weatherKey = this.createEl('span', 'wm-key-chip');
    weatherKey.textContent = 'C';
    this.weatherBtn.append(this.weatherIconEl, this.weatherTextEl, weatherKey);
    this.weatherBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      this.callbacks.onCycleWeather();
    });
    pill.appendChild(this.weatherBtn);

    // Fireworks Launch Button (F)
    this.fireworksBtn = this.createEl(
      'button',
      'wm-pill-btn wm-pill-icon-btn',
    ) as HTMLButtonElement;
    this.fireworksBtn.type = 'button';
    this.fireworksBtn.title = 'Launch Christmas Eve Fireworks (F)';
    this.fireworksBtn.setAttribute('aria-label', 'Launch Christmas Eve Fireworks');
    const fireworksIcon = document.createElement('span');
    fireworksIcon.style.display = 'inline-flex';
    fireworksIcon.innerHTML = SVG_FIREWORKS;
    const fireworksKey = this.createEl('span', 'wm-key-chip');
    fireworksKey.textContent = 'F';
    this.fireworksBtn.append(fireworksIcon, fireworksKey);
    this.fireworksBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      this.callbacks.onLaunchFireworks?.();
    });
    pill.appendChild(this.fireworksBtn);

    // Live Cinematic Tour Toggle (T)
    this.tourBtn = this.createEl('button', 'wm-pill-btn') as HTMLButtonElement;
    this.tourBtn.type = 'button';
    this.tourBtn.title = 'Toggle Live Cinematic Tour (T)';
    this.tourBtn.setAttribute('aria-pressed', 'false');
    const tourIcon = document.createElement('span');
    tourIcon.style.display = 'inline-flex';
    tourIcon.innerHTML = SVG_TOUR;
    const tourLabel = this.createEl('span', 'wm-pill-label-hide-sm');
    tourLabel.textContent = 'Tour';
    const tourKey = this.createEl('span', 'wm-key-chip');
    tourKey.textContent = 'T';
    this.tourBtn.append(tourIcon, tourLabel, tourKey);
    this.tourBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      this.callbacks.onToggleTour?.();
    });
    pill.appendChild(this.tourBtn);

    // Photo Mode Quick Toggle (P)
    this.photoToggleBtn = this.createEl(
      'button',
      'wm-pill-btn wm-pill-icon-btn',
    ) as HTMLButtonElement;
    this.photoToggleBtn.type = 'button';
    this.photoToggleBtn.title = 'Toggle Photo / Drone Mode (P)';
    this.photoToggleBtn.setAttribute('aria-pressed', 'false');
    const photoIcon = document.createElement('span');
    photoIcon.style.display = 'inline-flex';
    photoIcon.innerHTML = SVG_CAMERA;
    const photoKey = this.createEl('span', 'wm-key-chip');
    photoKey.textContent = 'P';
    this.photoToggleBtn.append(photoIcon, photoKey);
    this.photoToggleBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      this.callbacks.onTogglePhotoMode();
    });
    pill.appendChild(this.photoToggleBtn);

    // Christmas Carol Switcher (N next · Shift+click / right-click / Shift+M mute music)
    this.carolBtn = this.createEl('button', 'wm-pill-btn') as HTMLButtonElement;
    this.carolBtn.type = 'button';
    this.carolBtn.title = 'Christmas Music (N next · Shift+M mute music)';
    this.carolBtn.setAttribute('aria-pressed', 'false');
    this.carolIconEl = document.createElement('span');
    this.carolIconEl.style.display = 'inline-flex';
    this.carolIconEl.innerHTML = SVG_MUSIC_NOTE;
    this.carolTextEl = this.createEl('span', 'wm-pill-label-hide-sm wm-carol-label');
    this.carolTextEl.textContent = 'O Tannenbaum';
    const carolKey = this.createEl('span', 'wm-key-chip');
    carolKey.textContent = 'N';
    this.carolBtn.append(this.carolIconEl, this.carolTextEl, carolKey);
    this.carolBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      if (event.shiftKey) {
        this.callbacks.onToggleMusic?.();
      } else {
        this.callbacks.onNextCarol?.();
      }
    });
    this.carolBtn.addEventListener('contextmenu', (event) => {
      event.preventDefault();
      event.stopPropagation();
      this.callbacks.onToggleMusic?.();
    });
    pill.appendChild(this.carolBtn);

    // Audio Mute Toggle (M master · Shift+M music-only)
    this.muteBtn = this.createEl(
      'button',
      'wm-pill-btn wm-pill-icon-btn',
    ) as HTMLButtonElement;
    this.muteBtn.type = 'button';
    this.muteBtn.title = 'Mute Audio (M · Shift+M music)';
    this.muteBtn.setAttribute('aria-pressed', 'false');
    this.muteIconEl = document.createElement('span');
    this.muteIconEl.style.display = 'inline-flex';
    this.muteIconEl.innerHTML = SVG_SPEAKER_ON;
    const muteKey = this.createEl('span', 'wm-key-chip');
    muteKey.textContent = 'M';
    this.muteBtn.append(this.muteIconEl, muteKey);
    this.muteBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      if (event.shiftKey && this.callbacks.onToggleMusic) {
        this.callbacks.onToggleMusic();
      } else {
        this.callbacks.onToggleMute();
      }
    });
    pill.appendChild(this.muteBtn);

    topBar.appendChild(pill);
    return topBar;
  }

  private buildBottomCenterStack(): HTMLDivElement {
    const stack = this.createEl('div', 'wm-bottom-center');

    // Contextual Interaction Pill: [E] <prompt>
    this.interactPillEl = this.createEl('div', 'wm-interact-pill is-hidden');
    const eKbd = this.createEl('kbd', 'wm-kbd');
    eKbd.textContent = 'E';
    this.interactTextEl = document.createElement('span');
    this.interactPillEl.append(eKbd, this.interactTextEl);
    stack.appendChild(this.interactPillEl);

    // Compact Winterbahn Station / Riding Status Pill
    this.trainPillEl = this.createEl('div', 'wm-train-pill is-hidden');
    const trainIcon = this.createEl('span', 'wm-train-icon');
    trainIcon.innerHTML = SVG_TRAIN;
    this.trainTextEl = document.createElement('span');
    this.trainMetaEl = this.createEl('span', 'wm-train-meta');
    this.trainPillEl.append(trainIcon, this.trainTextEl, this.trainMetaEl);
    stack.appendChild(this.trainPillEl);

    // Subtle Live Cinematic Tour Banner Pill
    this.tourPillEl = this.createEl(
      'div',
      'wm-tour-pill hud-interactive is-hidden',
    );
    this.tourPillEl.setAttribute('role', 'status');
    const tourDot = this.createEl('span', 'wm-tour-dot');
    const tourBannerIcon = this.createEl('span', 'wm-tour-icon');
    tourBannerIcon.innerHTML = SVG_TOUR;
    const tourBannerText = document.createElement('span');
    tourBannerText.textContent = 'Live Cinematic Tour';
    const tourExitBtn = this.createEl(
      'button',
      'wm-tour-exit-btn',
    ) as HTMLButtonElement;
    tourExitBtn.type = 'button';
    tourExitBtn.textContent = '[T] Exit';
    tourExitBtn.title = 'Exit Live Cinematic Tour (T)';
    tourExitBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      this.callbacks.onToggleTour?.();
    });
    this.tourPillEl.append(tourDot, tourBannerIcon, tourBannerText, tourExitBtn);
    stack.appendChild(this.tourPillEl);

    // Photo / Cinematic Drone Mode Bar
    this.photoBarEl = this.createEl(
      'div',
      'wm-photo-bar hud-interactive is-hidden',
    );
    this.photoBarEl.setAttribute('role', 'toolbar');
    this.photoBarEl.setAttribute('aria-label', 'Photo mode camera settings');

    const focalGroup = this.createEl('div', 'wm-photo-group');
    const focalLabel = this.createEl('span', 'wm-photo-label');
    focalLabel.textContent = 'Lens';
    focalGroup.appendChild(focalLabel);

    for (const mm of FOCAL_LENGTHS) {
      const btn = this.createEl('button', 'wm-lens-btn') as HTMLButtonElement;
      btn.type = 'button';
      btn.textContent = `${mm}mm`;
      btn.setAttribute('aria-pressed', 'false');
      btn.addEventListener('click', (event) => {
        event.stopPropagation();
        this.callbacks.onSelectFocalLength(mm);
      });
      this.focalButtons.set(mm, btn);
      focalGroup.appendChild(btn);
    }

    const apertureGroup = this.createEl('div', 'wm-photo-group');
    const apertureLabel = this.createEl('span', 'wm-photo-label');
    apertureLabel.textContent = 'DOF';
    apertureGroup.appendChild(apertureLabel);

    for (const fStop of APERTURES) {
      const btn = this.createEl('button', 'wm-lens-btn') as HTMLButtonElement;
      btn.type = 'button';
      btn.textContent = `f/${fStop}`;
      btn.setAttribute('aria-pressed', 'false');
      btn.addEventListener('click', (event) => {
        event.stopPropagation();
        this.callbacks.onSelectAperture(fStop);
      });
      this.apertureButtons.set(fStop, btn);
      apertureGroup.appendChild(btn);
    }

    const shutterBtn = this.createEl(
      'button',
      'wm-lens-btn wm-shutter-btn',
    ) as HTMLButtonElement;
    shutterBtn.type = 'button';
    shutterBtn.title = 'Capture Postcard PNG (K)';
    shutterBtn.setAttribute('aria-label', 'Capture Postcard PNG');
    const shutterIcon = document.createElement('span');
    shutterIcon.style.display = 'inline-flex';
    shutterIcon.innerHTML = SVG_CAMERA;
    const shutterLabel = document.createElement('span');
    shutterLabel.textContent = 'Snap';
    const shutterKey = this.createEl('span', 'wm-key-chip');
    shutterKey.textContent = 'K';
    shutterBtn.append(shutterIcon, shutterLabel, shutterKey);
    shutterBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      this.callbacks.onCapturePhoto?.();
    });

    const exitBtn = this.createEl('button', 'wm-pill-btn') as HTMLButtonElement;
    exitBtn.type = 'button';
    const exitKey = this.createEl('span', 'wm-key-chip');
    exitKey.textContent = 'P';
    const exitLabel = document.createElement('span');
    exitLabel.textContent = 'Exit';
    exitBtn.append(exitKey, exitLabel);
    exitBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      this.callbacks.onTogglePhotoMode();
    });

    this.photoBarEl.append(
      focalGroup,
      this.createEl('span', 'wm-pill-divider'),
      apertureGroup,
      this.createEl('span', 'wm-pill-divider'),
      shutterBtn,
      exitBtn,
    );
    stack.appendChild(this.photoBarEl);

    return stack;
  }

  private buildBottomLeftControls(): HTMLDivElement {
    const bottomBar = this.createEl('div', 'wm-bottom-bar');
    const wrap = this.createEl('div', 'wm-help-wrap');

    // Expandable Controls Card
    this.helpPanelEl = this.createEl('div', 'wm-help-panel hud-interactive');
    const header = this.createEl('div', 'wm-help-header');
    const title = this.createEl('span', 'wm-help-title');
    title.textContent = 'Market Controls';
    header.appendChild(title);
    this.helpPanelEl.appendChild(header);

    const list = this.createEl('div', 'wm-help-list');
    const rows: readonly [readonly string[], string][] = [
      [['W', 'A', 'S', 'D'], 'Walk / Drone Move'],
      [['Shift'], 'Sprint / Fast Fly'],
      [['E'], 'Interact / Board Train'],
      [['R'], 'Sip Hot Glühwein'],
      [['G'], 'Toss Snowball'],
      [['F'], 'Christmas Fireworks'],
      [['1', '2', '3'], 'Blue Hour / Night / Blizzard'],
      [['C'], 'Cycle Snowfall Weather'],
      [['Q'], 'Quality Preset'],
      [['T'], 'Live Cinematic Tour'],
      [['P'], 'Photo / Drone Mode'],
      [['K'], 'Snap Postcard (Photo Mode)'],
      [['N'], 'Next Carol (Shift+M Music)'],
      [['M'], 'Mute / Unmute Audio'],
      [['H', '?'], 'Toggle Controls'],
      [['Esc'], 'Pause / Release Cursor'],
    ];

    for (const [keys, desc] of rows) {
      const keyCell = this.createEl('div', 'wm-help-keys');
      for (const key of keys) {
        const kbd = this.createEl('kbd', 'wm-kbd');
        kbd.textContent = key;
        keyCell.appendChild(kbd);
      }
      const descCell = this.createEl('div', 'wm-help-desc');
      descCell.textContent = desc;
      list.append(keyCell, descCell);
    }
    this.helpPanelEl.appendChild(list);

    // Subtle footer readout for tree lights & head bob
    const footer = this.createEl('div', 'wm-help-footer');
    const treeSpan = document.createElement('span');
    treeSpan.textContent = 'Tree: ';
    this.helpTreeModeEl = this.createEl('span', 'wm-help-footer-val');
    this.helpTreeModeEl.textContent = TREE_MODE_LABELS['classic-warm'];
    treeSpan.appendChild(this.helpTreeModeEl);

    const bobSpan = document.createElement('span');
    bobSpan.textContent = 'Bob: ';
    this.helpHeadBobEl = this.createEl('span', 'wm-help-footer-val');
    this.helpHeadBobEl.textContent = 'On';
    bobSpan.appendChild(this.helpHeadBobEl);

    footer.append(treeSpan, bobSpan);
    this.helpPanelEl.appendChild(footer);

    // Toggle Chip Button (? / H)
    this.helpToggleBtn = this.createEl(
      'button',
      'wm-help-toggle hud-interactive',
    ) as HTMLButtonElement;
    this.helpToggleBtn.type = 'button';
    this.helpToggleBtn.setAttribute('aria-expanded', 'false');
    this.helpToggleBtn.title = 'Toggle Controls Legend (H or ?)';

    const kbdH = this.createEl('kbd', 'wm-kbd');
    kbdH.textContent = 'H';
    const kbdQ = this.createEl('kbd', 'wm-kbd');
    kbdQ.textContent = '?';
    const btnText = document.createElement('span');
    btnText.textContent = 'Controls';
    const chevron = this.createEl('span', 'wm-help-chevron');
    chevron.innerHTML = SVG_CHEVRON;

    this.helpToggleBtn.append(kbdH, kbdQ, btnText, chevron);
    this.helpToggleBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      this.toggleHelp();
    });

    wrap.append(this.helpPanelEl, this.helpToggleBtn);
    bottomBar.appendChild(wrap);
    return bottomBar;
  }

  private buildWelcomeOverlay(): HTMLDivElement {
    const backdrop = this.createEl('div', 'wm-welcome-backdrop');
    backdrop.setAttribute('role', 'dialog');
    backdrop.setAttribute('aria-modal', 'true');
    backdrop.setAttribute('aria-label', 'Welcome to Wintermarkt 1898');

    const rawBase = import.meta.env.BASE_URL ?? '/';
    const coverBase = `${rawBase.endsWith('/') ? rawBase : `${rawBase}/`}textures/cover/`;

    const buildImagePlane = (
      modifier: 'scene' | 'mid' | 'near',
      fileName: string,
      highPriority = false,
    ): HTMLDivElement => {
      const plane = this.createEl('div', `wm-cover-plane wm-cover-plane--${modifier}`);
      plane.setAttribute('aria-hidden', 'true');

      const img = document.createElement('img');
      img.className = 'wm-cover-img';
      img.alt = '';
      img.draggable = false;
      if (highPriority) {
        img.setAttribute('fetchpriority', 'high');
      }

      const markLoaded = (): void => {
        img.classList.add('is-loaded');
        img.classList.remove('is-missing');
      };
      const markMissing = (): void => {
        img.classList.add('is-missing');
        img.classList.remove('is-loaded');
      };

      img.addEventListener('load', markLoaded, { once: true });
      img.addEventListener('error', markMissing, { once: true });
      img.src = `${coverBase}${fileName}`;
      if (img.complete && img.naturalWidth > 0) {
        markLoaded();
      }

      plane.appendChild(img);
      return plane;
    };

    // Plane 1 (z=1): Base Twilight Panorama (z-scene) + subtle atmospheric vignette
    const scenePlane = buildImagePlane('scene', 'cover_scene.webp', true);
    const atmosphere = this.createEl('div', 'wm-cover-atmosphere');
    atmosphere.setAttribute('aria-hidden', 'true');

    // Plane 2 (z=2): Monumental Z-Sandwiched Cover Typography (behind z-mid & z-near!)
    const titleLayer = this.createEl('div', 'wm-cover-title-layer');

    const crest = this.createEl('div', 'wm-cover-crest');
    crest.setAttribute('aria-hidden', 'true');
    const starWrap = document.createElement('span');
    starWrap.style.display = 'inline-flex';
    starWrap.innerHTML = SVG_STAR_CREST;
    crest.append(
      this.createEl('span', 'wm-cover-rule'),
      starWrap,
      this.createEl('span', 'wm-cover-rule'),
    );

    const title = this.createEl('h1', 'wm-cover-title');
    const wordmark = this.createEl('span', 'wm-cover-wordmark');
    wordmark.textContent = 'WINTERMARKT';

    const yearRow = this.createEl('span', 'wm-cover-year-row');
    const yearRuleL = this.createEl('span', 'wm-cover-year-rule');
    yearRuleL.setAttribute('aria-hidden', 'true');
    const yearText = this.createEl('span', 'wm-cover-year');
    yearText.textContent = '1898';
    const yearRuleR = this.createEl('span', 'wm-cover-year-rule wm-cover-year-rule--right');
    yearRuleR.setAttribute('aria-hidden', 'true');
    yearRow.append(yearRuleL, yearText, yearRuleR);

    title.append(wordmark, yearRow);
    titleLayer.append(crest, title);

    // Plane 3 (z=3): Grounded Midground Glühwein Stall Counter (z-mid RGBA)
    const midPlane = buildImagePlane('mid', 'cover_mid.webp');

    // Plane 4 (z=4): Subtle Drifting Ambient Snowflakes (between z-mid & z-near!)
    const snowLayer = this.createEl('div', 'wm-cover-snow');
    snowLayer.setAttribute('aria-hidden', 'true');
    const flakeCount = 26;
    for (let i = 0; i < flakeCount; i++) {
      const flake = this.createEl('span', 'wm-cover-flake');
      // Deterministic golden-ratio spread so snowfall reads naturally across the 16:9 stage
      const xPct = ((i * 38.1966 + 7.5) % 98) + 1;
      const depthNorm = (i % 5) / 4; // 0 = distant fine flake, 1 = softer near-bokeh flake
      const sizePx = (2.4 + depthNorm * 4.6).toFixed(1);
      const durSec = (15.5 - depthNorm * 6.2 + (i % 3) * 0.9).toFixed(2);
      const delaySec = (-((i * 1.73) % 14.5)).toFixed(2);
      const swayPx = ((i % 2 === 0 ? 1 : -1) * (14 + depthNorm * 24)).toFixed(0);
      const opacity = (0.28 + depthNorm * 0.44).toFixed(2);
      const blurPx = depthNorm > 0.72 ? '1.1px' : '0px';

      flake.style.setProperty('--flake-x', `${xPct.toFixed(2)}%`);
      flake.style.setProperty('--flake-size', `${sizePx}px`);
      flake.style.setProperty('--flake-dur', `${durSec}s`);
      flake.style.setProperty('--flake-delay', `${delaySec}s`);
      flake.style.setProperty('--flake-sway', `${swayPx}px`);
      flake.style.setProperty('--flake-opacity', opacity);
      flake.style.setProperty('--flake-blur', blurPx);
      snowLayer.appendChild(flake);
    }

    // Plane 5 (z=5): Ultra-Close Spruce Boughs & Wrought-Iron Archway Lantern (z-near RGBA)
    const nearPlane = buildImagePlane('near', 'cover_near.webp');

    // Plane 6 (z=6): Lower-Center Edgeless Cinema Entry CTA & Loading Status
    const entry = this.createEl('div', 'wm-cover-entry');

    const subtitle = this.createEl('p', 'wm-welcome-subtitle');
    subtitle.textContent = 'Bavarian Alpine Christmas Market · WebGPU 3D';

    this.enterBtn = this.createEl('button', 'wm-enter-btn') as HTMLButtonElement;
    this.enterBtn.type = 'button';
    this.enterBtn.textContent = 'Click to Enter Market';
    this.enterBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      if (this.loadingStage !== null) return;
      this.callbacks.onEnterMarket();
    });

    this.loadingBlockEl = this.createEl('div', 'wm-loading-block is-idle');
    const loadingTrack = this.createEl('div', 'wm-loading-track');
    this.loadingFillEl = this.createEl('div', 'wm-loading-fill');
    loadingTrack.appendChild(this.loadingFillEl);

    const loadingLine = this.createEl('div', 'wm-loading-line');
    loadingLine.appendChild(this.createEl('span', 'wm-loading-spinner'));
    this.loadingTextEl = document.createElement('span');
    loadingLine.appendChild(this.loadingTextEl);
    this.loadingBlockEl.append(loadingTrack, loadingLine);

    const hints = this.createEl('div', 'wm-cover-hints');
    const hintItems: readonly [readonly string[], string, boolean?][] = [
      [['WASD'], 'Walk'],
      [['E'], 'Stalls & Train'],
      [['1–3'], 'Mood'],
      [['P'], 'Photo Mode', true],
      [['M'], 'Audio', true],
      [['H'], 'Controls', true],
    ];

    for (const [keys, caption, hideSm] of hintItems) {
      const item = this.createEl(
        'span',
        hideSm ? 'wm-cover-hint-item wm-cover-hint-hide-sm' : 'wm-cover-hint-item',
      );
      for (const k of keys) {
        const kbd = this.createEl('kbd', 'wm-kbd');
        kbd.textContent = k;
        item.appendChild(kbd);
      }
      const label = document.createElement('span');
      label.textContent = caption;
      item.appendChild(label);
      hints.appendChild(item);
    }

    entry.append(subtitle, this.enterBtn, this.loadingBlockEl, hints);

    backdrop.append(
      scenePlane,
      atmosphere,
      titleLayer,
      midPlane,
      snowLayer,
      nearPlane,
      entry,
    );

    return backdrop;
  }

  private prefersReducedMotion(): boolean {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return false;
    }
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  }

  private isCoarsePointer(): boolean {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return false;
    }
    return window.matchMedia('(pointer: coarse)').matches;
  }

  private estimateLoadingProgress(stage: string): number {
    const lower = stage.toLowerCase();
    let next = Math.min(94, this.loadingProgressPct + 8);
    if (lower.includes('initializing')) next = 14;
    else if (lower.includes('synthesiz') || lower.includes('hdri')) next = 28;
    else if (lower.includes('compil') || lower.includes('shader')) next = 44;
    else if (
      lower.includes('loading') ||
      lower.includes('market') ||
      lower.includes('glb') ||
      lower.includes('train')
    ) {
      next = 64;
    } else if (
      lower.includes('welcom') ||
      lower.includes('townsfolk') ||
      lower.includes('fauna') ||
      lower.includes('reindeer')
    ) {
      next = 80;
    } else if (
      lower.includes('post-process') ||
      lower.includes('configur') ||
      lower.includes('audio')
    ) {
      next = 92;
    }
    this.loadingProgressPct = Math.max(this.loadingProgressPct, next);
    return this.loadingProgressPct;
  }

  private readonly handleCoverPointerMove = (event: PointerEvent): void => {
    if (!this.welcomeVisible || this.disposed) return;
    if (event.pointerType === 'touch') return;
    const vw = Math.max(1, window.innerWidth);
    const vh = Math.max(1, window.innerHeight);
    const nx = Math.max(-1, Math.min(1, (event.clientX / vw) * 2 - 1));
    const ny = Math.max(-1, Math.min(1, (event.clientY / vh) * 2 - 1));
    this.coverParallaxTargetX = nx;
    this.coverParallaxTargetY = ny;
    this.scheduleCoverParallaxTick();
  };

  private readonly handleCoverPointerReset = (): void => {
    this.coverParallaxTargetX = 0;
    this.coverParallaxTargetY = 0;
    this.scheduleCoverParallaxTick();
  };

  private readonly tickCoverParallax = (ts: number): void => {
    this.coverParallaxRafId = null;
    if (!this.welcomeVisible || this.disposed) return;

    const dt =
      this.coverParallaxLastTs > 0
        ? Math.min(0.05, Math.max(0.001, (ts - this.coverParallaxLastTs) / 1000))
        : 0.016;
    this.coverParallaxLastTs = ts;

    const alpha = 1 - Math.exp(-7.5 * dt);
    this.coverParallaxX += (this.coverParallaxTargetX - this.coverParallaxX) * alpha;
    this.coverParallaxY += (this.coverParallaxTargetY - this.coverParallaxY) * alpha;

    const dx = Math.abs(this.coverParallaxTargetX - this.coverParallaxX);
    const dy = Math.abs(this.coverParallaxTargetY - this.coverParallaxY);
    if (dx < 0.0006 && dy < 0.0006) {
      this.coverParallaxX = this.coverParallaxTargetX;
      this.coverParallaxY = this.coverParallaxTargetY;
    }

    this.welcomeBackdrop.style.setProperty('--wm-px', this.coverParallaxX.toFixed(4));
    this.welcomeBackdrop.style.setProperty('--wm-py', this.coverParallaxY.toFixed(4));

    if (dx >= 0.0006 || dy >= 0.0006) {
      this.coverParallaxRafId = window.requestAnimationFrame(this.tickCoverParallax);
    } else {
      this.coverParallaxLastTs = 0;
    }
  };

  private scheduleCoverParallaxTick(): void {
    if (this.coverParallaxRafId !== null || !this.welcomeVisible || this.disposed) {
      return;
    }
    this.coverParallaxLastTs = 0;
    this.coverParallaxRafId = window.requestAnimationFrame(this.tickCoverParallax);
  }

  private resetCoverParallax(): void {
    this.coverParallaxTargetX = 0;
    this.coverParallaxTargetY = 0;
    this.coverParallaxX = 0;
    this.coverParallaxY = 0;
    this.welcomeBackdrop.style.setProperty('--wm-px', '0');
    this.welcomeBackdrop.style.setProperty('--wm-py', '0');
  }

  private attachCoverParallax(): void {
    if (
      typeof window === 'undefined' ||
      this.coverParallaxAttached ||
      this.prefersReducedMotion() ||
      this.isCoarsePointer()
    ) {
      return;
    }
    this.coverParallaxAttached = true;
    this.welcomeBackdrop.classList.add('is-parallax-active');
    window.addEventListener('pointermove', this.handleCoverPointerMove, { passive: true });
    document.addEventListener('pointerleave', this.handleCoverPointerReset, { passive: true });
    window.addEventListener('blur', this.handleCoverPointerReset);
  }

  private detachCoverParallax(): void {
    if (this.coverParallaxRafId !== null) {
      window.cancelAnimationFrame(this.coverParallaxRafId);
      this.coverParallaxRafId = null;
    }
    this.coverParallaxLastTs = 0;
    if (!this.coverParallaxAttached || typeof window === 'undefined') {
      return;
    }
    this.coverParallaxAttached = false;
    window.removeEventListener('pointermove', this.handleCoverPointerMove);
    document.removeEventListener('pointerleave', this.handleCoverPointerReset);
    window.removeEventListener('blur', this.handleCoverPointerReset);
  }

  private updateTrainStatus(
    ridingTrain: boolean,
    trainState: TrainState,
    stationStopRemaining: number,
  ): void {
    const secs = Math.max(0, Math.ceil(stationStopRemaining));
    const shouldShow =
      !this.welcomeVisible &&
      (ridingTrain || trainState === 'stopped' || trainState === 'decelerating');

    const key = shouldShow
      ? `${ridingTrain ? 1 : 0}|${trainState}|${trainState === 'stopped' ? secs : -1}`
      : 'hidden';

    if (key === this.cachedTrainKey) return;
    this.cachedTrainKey = key;

    if (!shouldShow) {
      this.trainPillEl.classList.remove('is-visible');
      this.trainPillEl.classList.add('is-hidden');
      return;
    }

    if (ridingTrain) {
      if (trainState === 'stopped') {
        this.trainTextEl.textContent = 'Aboard Winterbahn · Platform 1';
        this.trainMetaEl.textContent =
          secs > 0 ? `Departs ${secs}s · [E] Exit` : '[E] Disembark';
      } else if (trainState === 'decelerating') {
        this.trainTextEl.textContent = 'Aboard Winterbahn · Approaching Station';
        this.trainMetaEl.textContent = '[E] Exit';
      } else if (trainState === 'accelerating') {
        this.trainTextEl.textContent = 'Aboard Winterbahn · Departing Plaza';
        this.trainMetaEl.textContent = '[E] Exit';
      } else {
        this.trainTextEl.textContent = 'Aboard Winterbahn Express';
        this.trainMetaEl.textContent = '[E] Exit';
      }
      this.trainMetaEl.style.display = '';
    } else if (trainState === 'stopped') {
      this.trainTextEl.textContent = 'Winterbahn · Boarding at Platform 1';
      if (secs > 0) {
        this.trainMetaEl.textContent = `${secs}s`;
        this.trainMetaEl.style.display = '';
      } else {
        this.trainMetaEl.textContent = 'Now Boarding';
        this.trainMetaEl.style.display = '';
      }
    } else {
      this.trainTextEl.textContent = 'Winterbahn · Arriving at Platform 1';
      this.trainMetaEl.textContent = 'Approaching';
      this.trainMetaEl.style.display = '';
    }

    this.trainPillEl.classList.remove('is-hidden');
    // Force frame transition cleanly when coming out of display:none
    void this.trainPillEl.offsetWidth;
    this.trainPillEl.classList.add('is-visible');
  }

  private syncReticleVisibility(): void {
    const hide =
      this.welcomeVisible || this.lastPhotoEnabled || this.lastTourActive;
    this.reticleEl.classList.toggle('is-hidden', hide);
  }

  private syncInteractPillVisibility(): void {
    const show =
      !this.welcomeVisible &&
      !this.lastPhotoEnabled &&
      !this.lastTourActive &&
      this.lastFocusedActive;
    if (show) {
      this.interactPillEl.classList.remove('is-hidden');
      void this.interactPillEl.offsetWidth;
      this.interactPillEl.classList.add('is-visible');
    } else {
      this.interactPillEl.classList.remove('is-visible');
      this.interactPillEl.classList.add('is-hidden');
    }
  }

  private syncOverlayDependents(): void {
    const showPhoto = !this.welcomeVisible && this.lastPhotoEnabled;
    this.photoFrame.classList.toggle('is-active', showPhoto);

    if (showPhoto) {
      if (this.photoBarEl.classList.contains('is-hidden')) {
        this.photoBarEl.classList.remove('is-hidden');
        void this.photoBarEl.offsetWidth;
      }
      this.photoBarEl.classList.add('is-visible');
    } else {
      this.photoBarEl.classList.remove('is-visible');
      this.photoBarEl.classList.add('is-hidden');
    }

    const showTour =
      !this.welcomeVisible && this.lastTourActive && !this.lastPhotoEnabled;
    if (showTour) {
      if (this.tourPillEl.classList.contains('is-hidden')) {
        this.tourPillEl.classList.remove('is-hidden');
        void this.tourPillEl.offsetWidth;
      }
      this.tourPillEl.classList.add('is-visible');
    } else {
      this.tourPillEl.classList.remove('is-visible');
      this.tourPillEl.classList.add('is-hidden');
    }

    this.syncInteractPillVisibility();
    // Invalidate train cache so show/hide responds immediately to welcome toggle
    this.cachedTrainKey = null;
    if (this.welcomeVisible) {
      this.trainPillEl.classList.remove('is-visible');
      this.trainPillEl.classList.add('is-hidden');
    }
  }

  private createEl<K extends keyof HTMLElementTagNameMap>(
    tag: K,
    className: string,
  ): HTMLElementTagNameMap[K] {
    const el = document.createElement(tag);
    el.className = className;
    return el;
  }

  private mountNode(node: Node): void {
    this.container.appendChild(node);
    this.ownedNodes.push(node);
  }
}
