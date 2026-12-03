/* mob-gl-types.h — Shared types & invariants for external/nd-mob-gl.
 *
 * Two-header XY contract:
 *   - Implementer (libnd-mob-gl.c) includes ONLY <nd/mob-gl-types.h>.
 *   - Callers (mods/nd/seven, apps/nd-native, tests) include <nd/mob-gl.h>.
 *
 * Pure data layout & host-neutral structs; zero dependency on Seven or torus math.
 */

#ifndef ND_MOB_GL_TYPES_H
#define ND_MOB_GL_TYPES_H

#include <stdint.h>
#include <nd/mob_dna.h>
#include <nd/mob_mesh3d.h>
#include <nd/mob_anim.h>

/* Capacity & GPU texture dimensions */
#define ND_MOB_GL_MAX_ACTORS         256u
#define ND_MOB_GL_INIT_SPECIES_CAP   32u                  /* grows dynamically; no hard cap */
#define ND_MOB_GL_PAL_TEXELS         4u                   /* 4 RGBA32F palette slots per actor */
#define ND_MOB_GL_BONE_TEX_W         (MOB_MAX_BONES * 3u) /* 96 RGBA32F texels (32 bones) */
#define ND_MOB_GL_ACTOR_TEX_W        (ND_MOB_GL_BONE_TEX_W + ND_MOB_GL_PAL_TEXELS) /* 100 texels */
#define ND_MOB_GL_BONE_TEX_H         ND_MOB_GL_MAX_ACTORS /* 256 rows */
#define ND_MOB_GL_ATLAS_TEX_UNIT     13u                  /* isolated GL_TEXTURE13: 1024x1024 albedo+alpha */
#define ND_MOB_GL_BONE_TEX_UNIT      14u                  /* isolated GL_TEXTURE14: 100x256 bones+palette */
#define ND_MOB_GL_NORM_TEX_UNIT      15u                  /* isolated GL_TEXTURE15: 1024x1024 normal+rough+AO */

/* Init flags for nd_mob_gl_init(flags) */
#define ND_MOB_GL_FLAG_ASYNC_ATLAS   (1 << 0)             /* upload 1x1 placeholders; stream 16 tiles via nd_mob_gl_upload_atlas_tile */

/* Per-actor behavioral / visual flags */
#define ND_MOB_ACT_LOCAL_PLAYER      (1u << 0)
#define ND_MOB_ACT_OWNER_GLOW        (1u << 1)
#define ND_MOB_ACT_IN_WATER          (1u << 2)
#define ND_MOB_ACT_HAS_ANIM_PARAMS   (1u << 3)
#define ND_MOB_ACT_AIRBORNE          (1u << 4)
#define ND_MOB_ACT_CUSTOM_PREVIEW    (1u << 5) /* reuse dedicated live-preview VBO slice (zero leak) */

/* Input actor descriptor submitted by a host renderer each frame. */
typedef struct {
	uint64_t          ref;             /* stable entity ref (0 = local player) */
	creature_dna_t    dna;             /* biological blueprint */
	creature_state_t  state;           /* age / wool / life state */
	float             world_x;         /* world-grid position (shadow & water depth) */
	float             world_y;
	float             world_z;
	float             rel_x;           /* camera-origin-relative 3D scene position */
	float             rel_y;
	float             rel_z;
	float             yaw_rad;         /* facing angle in tangent plane (+Y forward) */
	float             ground_gx;       /* terrain slope dZ/dX */
	float             ground_gy;       /* terrain slope dZ/dY */
	float             scale_wu_per_m;  /* world units per anatomical meter */
	float             water_z;         /* local water surface height (<= -900 if none) */
	float             alpha;           /* distance fade / visibility [0..1] */
	uint32_t          flags;           /* ND_MOB_ACT_* bitmask */
	mob_anim_params_t anim;            /* used directly when ND_MOB_ACT_HAS_ANIM_PARAMS */
	float             foot_dz[4];      /* ground height delta (m) under each foot vs world_z */
	uint8_t           ik_active;       /* 1 when foot_dz[] terrain probes are populated */
} nd_mob_actor_in_t;

/* Pass A: directional depth-only shadow pass parameters (world-grid frame). */
typedef struct {
	float light_vp[16];      /* column-major orthographic light view-projection */
	float shadow_origin[3];  /* texel-snapped world-grid shadow origin */
	float sea_level;         /* world sea level (<= -900 if none) */
} nd_mob_shadow_pass_t;

/* Pass C1: main color pass frame parameters (origin-relative tangent frame). */
typedef struct {
	float    mvp[16];           /* column-major scene view-projection */
	float    shadow_vp[16];     /* column-major shadow map lookup matrix */
	float    shadow_origin[3];  /* world-grid shadow origin matching shadow_vp */
	float    cam_pos[3];        /* camera position in origin-relative space */
	float    sun_dir[3];        /* unit vector toward sun in world space */
	float    moon_dir[3];       /* unit vector toward moon in world space */
	float    sky_col[3];        /* linear/sRGB sky color (matching host uSkyColor) */
	float    east[3];           /* unit East tangent basis vector at frame origin */
	float    south[3];          /* unit South tangent basis vector at frame origin */
	float    up[3];             /* unit Zenith up vector at frame origin */
	float    owner_light[4];    /* xyz = world-grid owner/player light pos, w = intensity [0..1.5] */
	float    fog_start;         /* fog start distance (wu) */
	float    fog_end;           /* fog end distance (wu) */
	float    sea_level;         /* world sea level (<= -900 if none) */
	float    time_s;            /* monotonic animation clock (seconds) */
	float    atmo_intensity;    /* [0..1] atmospheric fog/tint weight */
	uint8_t  shadow_active;     /* 1 when shadow map is bound and valid */
	uint8_t  shadow_tex_unit;   /* GL texture unit index holding shadow depth map */
	uint8_t  _pad[2];
} nd_mob_frame_t;

/* Runtime diagnostics for tests and HUD telemetry. */
typedef struct {
	uint32_t active_actors;
	uint32_t cached_species;
	uint32_t draw_calls_shadow;
	uint32_t draw_calls_color;
	uint32_t total_verts;
	uint32_t total_indices;
	uint8_t  gl_ready;
	uint8_t  _pad[3];
} nd_mob_gl_stats_t;

/* Registers nd-mob-gl hooks into libxylem in-memory on native statically-linked hosts.
 * No-op returning 0 on __wasm__ (where XY_IMPL AUTO_INIT binds hooks directly). */
int nd_mob_gl_register_mem(void);

/* Read-only GLSL ES 3.00 shader source getters (for offline glslangValidator unit tests). */
const char *nd_mob_gl_shadow_vs_src(void);
const char *nd_mob_gl_shadow_fs_src(void);
const char *nd_mob_gl_color_vs_src(void);
const char *nd_mob_gl_color_fs_src(void);
const char *nd_mob_gl_fur_vs_src(void);
const char *nd_mob_gl_fur_fs_src(void);

#endif /* ND_MOB_GL_TYPES_H */
