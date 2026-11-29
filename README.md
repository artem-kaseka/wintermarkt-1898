<img src="assets/icon.svg" width="64" height="64" alt="Wintermarkt 1898 emblem">

# Wintermarkt 1898

An interactive 3D Alpine Christmas market built with **Three.js r187 (`WebGPURenderer` + TSL)**, a **Blender 5.x** headless architectural & locomotive asset pipeline, GPU-instanced snowfall and steam plumes, and a pure Web Audio API 3D spatial soundscape.

Stroll across a snow-dusted 1898 alpine town square illuminated by 1,500 twinkling fairy bulbs, warm timber stalls, crackling wrought-iron fire baskets, and a live narrow-gauge **0-4-0T steam locomotive** circling the perimeter that you can board and ride.

---

## Quick Start

```bash
npm install
npm run dev
```

Open the local Vite URL printed in your terminal.

### Production Build & Verification

```bash
npm run typecheck   # Strict TypeScript check (tsc --noEmit)
npm run build       # Type-check + Vite production bundle (copies offline Draco decoders to dist/draco/)
npm run preview     # Preview the production dist/ bundle locally
```

---

## Asset Modes: Blender GLB vs. Procedural Fallback

Wintermarkt 1898 automatically detects and loads its Blender-authored assets from `public/models/` with offline Draco decoding served from `/draco/`:

| Mode | URL | Assets Loaded |
| :--- | :--- | :--- |
| **Blender GLB (Default)** | `/` | `public/models/christmas_market.glb`, `public/models/steam_train.glb`, `public/models/track_spline.json`, upgraded live to TSL PBR shaders & instanced fairy lights |
| **Procedural Fallback** | `/?procedural=1` | Full in-browser procedural 60m × 60m plaza, 6 themed stalls, 14m Hero Christmas Tree, and 0-4-0T locomotive with identical colliders, sockets, and interactions |

If any GLB file is absent, the loader falls back seamlessly per-asset without error.

---

## Interactive Controls & Winterbahn Schedule

### Movement & Camera

| Control | Action |
| :--- | :--- |
| `W` `A` `S` `D` / Arrow Keys | Walk around the market plaza (or fly 6-DOF in Photo Mode) |
| `Shift` | Jog / Fast drone flight |
| `Mouse` | Look around (Pointer Lock after clicking **Enter Market**, double-click canvas to re-lock, or click-drag anytime) |
| `E` | Interact with focused stall, fire basket, switchbox, station bell, or board / disembark the Winterbahn |
| `H` | Toggle walking head-bob |
| `Esc` | Release pointer lock to click HUD pills |

### Atmosphere, Audio & Photo / Drone Mode

| Control | Action |
| :--- | :--- |
| `1` / `2` / `3` | Switch atmosphere mood: **Blue Hour Twilight** / **Deep Alpine Night** / **Heavy Alpine Blizzard** |
| `C` | Cycle snowfall weather intensity: **Calm** → **Snowfall** → **Blizzard** |
| `P` | Toggle **Photo / Cinematic Drone Mode** (detaches into free flight with camera lens & depth-of-field controls) |
| `Space` / `Q` (or `Ctrl`) | Ascend / Descend in Photo Mode |
| `[` `]` or `7` `8` | Step Photo Mode focal length (`24mm`, `35mm`, `50mm`, `85mm`) |
| `9` `0` or `-` `=` | Step Photo Mode aperture Depth of Field (`f/1.4`, `f/2.8`, `f/5.6`, `f/11`) |
| `M` | Mute / unmute 3D spatial soundscape |
| `?` or `Tab` | Toggle controls legend panel |

### Stalls, Props & Rideable Winterbahn 1898

- **Stall 1 — Glühwein & Hot Cocoa Tavern (`E`)**: Pour and carry a steaming mug of spiced Glühwein (activates warm rising steam HUD ambience & pouring foley).
- **Stall 2 — Glasbläserei Ornaments (`E`)**: Cycle hand-blown glass bauble displays across 3 festive color themes (*Royal Alpine Crimson & Gold*, *Nordic Frost & Sapphire*, *Candied Sugarplum & Copper*).
- **Stall 3 — Holzspielzeug & Carousel (`E`)**: Wind up the carved Erzgebirge miniature wooden carousel with a festive music-box arpeggio chime.
- **Stall 4 — Maroni & Lebkuchen Bakery (`E`)**: Sample warm roasted chestnuts & stoke the glowing chestnut roasting brazier.
- **Stall 5 — Winterlaternen (`E`)**: Cycle pierced-brass star lanterns across *Cozy Candle*, *Radiant Starlight*, and *Festive Pulse* modes.
- **Stall 6 — Winterbahn Station Bell (`E`)**: Ring the cast-bronze station bell and hear the live arrival/departure schedule for Platform 1.
- **Hero Christmas Tree Switchbox (`E`)**: Cycle the 1,500 instanced TSL fairy lights across *Classic Warm Glow*, *Twinkling Cascade*, and *Nordic Ice & Gold*.
- **4 Plaza Wrought-Iron Fire Baskets (`E`)**: Stoke any fire basket to surge its ember glow and send bright HDR orange-gold sparks whirling skyward.
- **Rideable Winterbahn Express (`E` near carriage or walk aboard at station)**: The 0-4-0T steam locomotive continuously loops the 60m plaza on narrow-gauge steel rails, braking smoothly with lateral cylinder steam jets into **Platform 1** for a **12-second boarding stop** before sounding its dual-chime departure whistle. You can walk freely along the wooden carriage deck while riding and step off safely onto the plaza at any time.

---

## Technical Architecture

```text
├── blender/
│   └── generate_christmas_market.py    # Headless Blender 5.x procedural PBR & Cycles AO asset generator
├── public/models/                      # Generated Draco-compressed GLBs + track_spline.json
├── src/
│   ├── main.ts                         # Bootstrap, lifecycle cleanup & fatal-error fallback card
│   ├── App.ts                          # WebGPURenderer, PMREM HDRI, sky/stars/Alps, lighting rig, RenderPipeline & gameplay wiring
│   ├── effects/WinterParticles.ts      # 16k GPU TSL snowflakes, 260 locomotive steam puffs, cocoa steam & 180 HDR embers
│   ├── materials/
│   │   ├── ProceduralTextures.ts       # Offscreen 2D canvas PBR texture synthesis (albedo/normal/roughness/height/signs)
│   │   └── TSLShaders.ts               # TSL node materials: diamond snow sparkle, wet puddle ripples, window parallax, fairy bulbs, embers
│   ├── world/
│   │   ├── MarketLoader.ts             # Safe GLB/Draco loader, UCX_* collider extraction & GLB-to-TSL material upgrades
│   │   ├── ProceduralFallbackBuilder.ts# Full architectural & locomotive fallback generator matching canonical coordinates
│   │   └── SteamTrainController.ts     # 1200-sample arc-length Catmull-Rom spline, bogie alignment, wheels/rods & station schedule
│   ├── player/FirstPersonController.ts # Capsule sliding collisions, surface footsteps, rideable carriage frame & 6-DOF photo drone
│   ├── audio/WinterSoundscape.ts       # Pure Web Audio API HRTF spatial synthesis (footsteps, train chuffs/whistle, wind, fires, waltz)
│   ├── ui/HUD.ts                       # Minimalist dark frosted-glass HUD, telemetry, Photo Mode viewfinder & toasts
│   └── types/MarketTypes.ts            # Shared TypeScript contracts across all subsystems
└── vite.config.ts                      # Offline Draco decoder dev middleware & build asset copier
```

### Rendering & Shader Highlights

- **WebGPU with Seamless WebGL 2 Fallback**: Built on `THREE.WebGPURenderer` (`three@0.187.0`) and Three.js Shading Language (TSL) node materials — running identically on native WebGPU and WebGL 2 backends without writing hand-maintained GLSL/WGSL duplicates.
- **Node-Based Post-Processing (`THREE.RenderPipeline`)**: Combines MRT view-normal GTAO, thresholded warm HDR Bloom, autofocus aperture-driven Depth of Field in Photo Mode, and subtle TSL vignette & shadow-weighted film grain, with automatic graceful fallback to lean bloom or direct rendering on constrained GPUs.
- **Dynamic Headlamp & Market Illumination on Snow**: Both the plaza snow surface shader and the 16,000 GPU-animated falling snowflakes evaluate the moving locomotive's world-space headlamp cone (`uHeadlampPos` / `uHeadlampDir`), creating warm tungsten crystal glints and illuminated snow corridors as the train sweeps around the square.
- **Zero-Asset 3D Spatial Audio**: Every sound — crunchy snow, damp cobblestones, wet slush, wooden deck planks, wheel-synchronized steam chuffs, twin rail-joint clacks, dual-chime brass whistles, crackling fire baskets, wind gusts, and an original 3/4 alpine music-box waltz — is synthesized in real time using the Web Audio API and HRTF panners.

---

## Regenerating Blender Assets Headlessly

To rebuild `public/models/christmas_market.glb`, `public/models/steam_train.glb`, and `public/models/track_spline.json` using Blender 5.x:

```bash
# Standard 1024px PBR textures + Cycles AO bake
blender --background --python blender/generate_christmas_market.py

# High-resolution 2048px PBR textures + higher-sample Cycles AO bake
blender --background --python blender/generate_christmas_market.py -- --high-res

# Optional deterministic seed override (default: 1898)
blender --background --python blender/generate_christmas_market.py -- --high-res --seed 1898
```
