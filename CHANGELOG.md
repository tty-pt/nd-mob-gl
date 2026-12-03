# Changelog

## [0.1.1] - 2026-12-02

### Changed
- Updated README with full 9/9 platform install matrix and published updated software docs.

## [0.1.0] - 2026-12-02

### Added
- **Cross-Platform 9/9 Packaging (`Makefile`, `.github/workflows/ci.yml`)**:
  - Added Windows MinGW64 link flags (`-lstele`, `-Wl,--export-all-symbols`) and enabled Arch Linux (`pacman`), Windows (`winget` + Scoop), Android (`android-lib`), and iOS (`ios-lib` + SwiftPM XCFramework) packaging alongside `deb`, `apk`, `rpm`, `brew`, and `openbsd`.
- **Async Procedural Atlas Placeholders & Incremental Per-Tile Upload (`include/nd/mob-gl-types.h`, `include/nd/mob-gl.h`, `src/libnd-mob-gl.c`)**:
  - Added `ND_MOB_GL_FLAG_ASYNC_ATLAS` init flag to bind instant 1×1 placeholder atlas textures at startup without blocking initial frame presentation (`8bf6731`).
  - Exported `nd_mob_gl_upload_atlas_tile(tile, alb_mips, nrm_mips)` to stream individual `512×512` tiles (plus full 10-level mipchains) into the 2048×2048 albedo (`GL_TEXTURE13`) and normal/roughness/AO (`GL_TEXTURE15`) atlases as background workers finish (`8bf6731`).
- **2048×2048 PBR Atlas, 8-Shell Volumetric Fur, Slope IK & Hair Shading (`include/nd/mob-gl-types.h`, `src/libnd-mob-gl.c`, `src/mob_gl_shaders.h`)**:
  - Upgraded GPU PBR atlas upload to 2048×2048 albedo + tangent-space normal/roughness/AO maps (`dca2418`).
  - Added an 8-pass grazing-attenuated volumetric fur/fleece shell extrusion shader (`nd_mob_gl_fur_vs_src()` / `nd_mob_gl_fur_fs_src()`) with combed directional fur strands and tightened predator fur shell height (`dca2418`, `26f6e87`, `29e5d1d`).
  - Wired per-actor terrain slope normals, 4-foot ground-height probes (`nd_mob_actor_in_t.foot_dz[4]`, `ik_active`) for 2-bone slope IK, secondary cloth/hair/beard springs, and `MOB_SURF_ANISO_V`-gated Kajiya-Kay hair specular shading (`dca2418`).
- **Per-Pixel `MOB_SURF_SPOTTED`, Dermal SSS & Forged Steel PBR (`src/mob_gl_shaders.h`)**:
  - Added flat `vPalSec` varying (staying within the 15-varying GLSL ES 3.00 budget) to render crisp organic coat spots on `MOB_SURF_SPOTTED` surfaces (`9265718`).
  - Added weathered, dark, and isotropic micro-relief forged steel PBR shading, eyelid cast shadows, dermal subsurface scattering (SSS), warm shadow tinting for skin/hair/wool, and cloth moiré elimination (`26f6e87`, `29e5d1d`, `9265718`).
- **Core Skinned Renderer & Skyrim PBR Baseline (`src/libnd-mob-gl.c`, `src/mob_gl_shaders.h`)**:
  - Initial `nd-mob-gl` module with 64-byte vertex/instance layouts, 100×256 `GL_RGBA32F` 32-bone + 4-palette LUT, dynamic `geom_hash` mesh cache, `nd_mob_gl_get_bone_matrix()` bone socket API, 2048px atlas wrap, Skyrim PBR shaders, and weapon stance passthrough (`369d01e`..`3babde0`).

### Fixed
- **Fur Shell Stencil & Alpha Write Isolation (`src/libnd-mob-gl.c`)**:
  - Disabled stencil and alpha-channel writes during the 8-shell fur extrusion pass to prevent fur shells from corrupting stencil masks or framebuffer alpha (`9ff3d4e`).
- **Shadow Acne & NaN-Safe TBN (`src/mob_gl_shaders.h`)**:
  - Added normal-offset shadow sampling bias to eliminate self-shadow acne and guarded TBN tangent/bitangent denominators against zero-length NaN black pixels (`29e5d1d`).

### Changed
- **Portable `libstele/mk` Build Modernization (`Makefile`)**:
  - Migrated to `include ttypt/include.mk` via Make search paths and dropped legacy `../mk` fallback (`7335819`, `ac67982`, `5a34611`, `81bd10f`).
