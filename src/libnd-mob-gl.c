/* libnd-mob-gl.c — Generalized GPU-skinned instanced 3D creature renderer.
 *
 * Implements the external/nd-mob-gl XY hook contract:
 *   - nd_mob_gl_init
 *   - nd_mob_gl_reset_context
 *   - nd_mob_gl_sync
 *   - nd_mob_gl_draw_shadow
 *   - nd_mob_gl_draw_color
 *   - nd_mob_gl_get_stats
 *   - nd_mob_gl_get_bone_matrix
 *
 * Architecture:
 *   - Dynamically grown structural-geometry mesh cache keyed by creature_dna_geom_hash()
 *     (static mega-VBO + mega-IBO, zero per-frame mesh upload)
 *   - 100 x 256 GL_RGBA32F actor LUT texture (32 bones x 3 row-major vec4 + 4 palette vec4)
 *   - 64-byte per-instance descriptors (1 cache line) grouped by geometry -> 1 instanced draw call per build
 *   - Dedicated GLSL ES 3.00 depth-only shadow & branchless 7-material PBR color shaders
 */

#include <nd/mob-gl-types.h>
#include "mob_gl_shaders.h"

#ifdef ND_MOB_GL_STANDALONE_MOD
#include <ttypt/xy-mod.h>
#else
#include <ttypt/xy.h>
#endif

#include <ttypt/webgl.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef GL_RGBA32F
#define GL_RGBA32F 0x8814
#endif

#ifndef GL_LINEAR_MIPMAP_LINEAR
#define GL_LINEAR_MIPMAP_LINEAR 0x2703
#endif

#ifndef GL_COMPLETION_STATUS_KHR
#define GL_COMPLETION_STATUS_KHR 0x91B1
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * GPU Data Layouts (strictly asserted)
 * ========================================================================= */

typedef struct {
	float   pos[3];
	float   nrm[3];
	float   col[4];     /* rgb = tint/baked sRGB color, a = baked AO */
	uint8_t bone0;
	uint8_t bone1;
	uint8_t mat_id;     /* mob_mat_t: WOOL..HAIR (0..6) */
	uint8_t part_flags; /* mob_pal_slot_t: 0=baked, 1..4=palette[0..3], 16..255=ventral mix */
	float   bone_w;     /* weight for bone0 (bone1 gets 1 - bone_w) */
	float   uv[2];      /* location 9.xy: anatomical/tiling UV */
	float   uv_scale;   /* location 9.z:  repeat scale */
	uint8_t uv_tile;    /* location 10.x: mob_atlas_tile_t (0..11) */
	uint8_t surf_flags; /* location 10.y: MOB_SURF_* bitmask */
	uint8_t aux0;       /* location 10.z: eyelid blink travel / card gradient */
	uint8_t aux1;       /* location 10.w: reserved */
} nd_mob_gl_vert_t;

_Static_assert(sizeof(nd_mob_gl_vert_t) == 64, "nd_mob_gl_vert_t must be 64 bytes (1 cache line)");

typedef struct {
	float rel_pos_scale[4]; /* location 5: xyz = origin-relative pos, w = scale_wu_per_m */
	float world_pos_yaw[4]; /* location 6: xyz = world-grid pos, w = yaw_rad */
	float bone_meta[4];     /* location 7: x = actor_slot, y = coat_density, z = owner_glow, w = alpha */
	float tint_water[4];    /* location 8: rgb = micro-tint, w = actor_age */
} nd_mob_gl_inst_t;

_Static_assert(sizeof(nd_mob_gl_inst_t) == 64, "nd_mob_gl_inst_t must be 64 bytes (1 cache line)");

#define ND_MOB_GL_ROW_FLOATS (ND_MOB_GL_ACTOR_TEX_W * 4u) /* 400 floats = 32*12 + 4*4 */

/* =========================================================================
 * Species Cache & Actor Pool State
 * ========================================================================= */

typedef struct {
	uint8_t      used;
	uint8_t      archetype;
	uint8_t      species;
	uint8_t      age_bucket;
	uint8_t      coat_bucket;
	uint8_t      pattern_type;
	uint8_t      is_preview;
	uint8_t      has_cutout;
	uint32_t     geom_hash;
	uint32_t     first_vert;
	uint32_t     vert_count;
	uint32_t     first_idx;
	uint32_t     idx_count;
	uint32_t     fur_first_idx;
	uint32_t     fur_idx_count;
	mob_skel3d_t skel;
} mob_species_entry_t;

typedef struct {
	uint8_t  used;
	uint64_t ref;
	uint32_t last_frame;
	float    prev_wx, prev_wy, prev_wz;
	float    cur_yaw;
	float    gait_phase;
	float    speed_norm;
	float    turn_rate;
	float    idle_sec;
	float    anim_sec;
	float    phase_seed;
	/* Phase 4 living-motion spring, blink & gaze saccade channels */
	float    cloak_pitch, cloak_pitch_v;
	float    cloak_roll,  cloak_roll_v;
	float    hair_pitch,  hair_pitch_v;
	float    hair_roll,   hair_roll_v;
	float    blink_timer;
	float    blink_period;
	float    saccade_timer;
	float    eye_yaw;
	float    eye_yaw_tgt;
	uint32_t rng_state;
} mob_actor_track_t;

typedef struct {
	uint32_t first_inst;
	uint32_t inst_count;
} mob_batch_slice_t;

typedef struct {
	GLuint  prog;
	GLuint  pending_prog;
	uint8_t link_failed;
	GLint   uBoneTex;
	GLint   uAtlasTex;
	GLint   uLightVP;
	GLint   uShadowOrigin;
	GLint   uSeaLevel;
} mob_shadow_pipe_t;

typedef struct {
	GLuint  prog;
	GLuint  pending_prog;
	uint8_t link_failed;
	GLint   uBoneTex;
	GLint   uAtlasTex;
	GLint   uNormTex;
	GLint   uMVP;
	GLint   uCamPos;
	GLint   uSunDir;
	GLint   uEast;
	GLint   uSouth;
	GLint   uUp;
	GLint   uShadowTex;
	GLint   uShadowVP;
	GLint   uShadowOrigin;
	GLint   uShadowActive;
	GLint   uSkyCol;
	GLint   uOwnerLight;
	GLint   uFogStart;
	GLint   uFogEnd;
	GLint   uSeaLevel;
	GLint   uAtmoIntensity;
	GLint   uCutoutPass;
} mob_color_pipe_t;

typedef struct {
	GLuint  prog;
	GLuint  pending_prog;
	uint8_t link_failed;
	GLint   uBoneTex;
	GLint   uMVP;
	GLint   uCamPos;
	GLint   uSunDir;
	GLint   uEast;
	GLint   uSouth;
	GLint   uUp;
	GLint   uSkyCol;
	GLint   uFogStart;
	GLint   uFogEnd;
	GLint   uSeaLevel;
	GLint   uAtmoIntensity;
	GLint   uShellFrac;
} mob_fur_pipe_t;

static struct {
	uint8_t              inited;
	uint8_t              gl_buffers_ready;
	uint8_t              gl_ready;
	uint8_t              mesh_gpu_dirty;
	uint8_t              preview_gpu_dirty;
	uint8_t              inst_gpu_dirty;
	uint32_t             frame_seq;

	/* Structural geometry cache (dynamically grown, static GPU mega-buffers) */
	mob_species_entry_t *species;
	mob_batch_slice_t   *batches;
	uint32_t            *sp_counts;
	uint32_t             species_count;
	uint32_t             species_cap;
	int32_t              preview_slot;
	uint32_t             preview_vert_cap;
	uint32_t             preview_idx_cap;
	nd_mob_gl_vert_t    *cpu_verts;
	uint32_t             cpu_vert_count;
	uint32_t             cpu_vert_cap;
	uint32_t            *cpu_indices;
	uint32_t             cpu_idx_count;
	uint32_t             cpu_idx_cap;

	/* Per-actor kinematic tracking & current frame sorted draw data */
	mob_actor_track_t    tracks[ND_MOB_GL_MAX_ACTORS];
	uint32_t             active_actors;
	uint64_t             actor_refs[ND_MOB_GL_MAX_ACTORS];
	uint8_t              actor_bone_counts[ND_MOB_GL_MAX_ACTORS];
	nd_mob_gl_inst_t     inst_buf[ND_MOB_GL_MAX_ACTORS];
	float                bone_cpu[ND_MOB_GL_MAX_ACTORS * ND_MOB_GL_ROW_FLOATS];

	/* Frame draw counters */
	uint32_t             draw_calls_shadow;
	uint32_t             draw_calls_color;

	/* WebGL2 / OpenGL 3.3 handles */
	GLuint               vao;
	GLuint               vbo;
	GLuint               ibo;
	GLuint               inst_vbo;
	GLuint               bone_tex;
	GLuint               atlas_tex;
	GLuint               norm_tex;
	GLuint               staging_atlas_tex;
	GLuint               staging_norm_tex;
	uint8_t              async_atlas;
	uint8_t              atlas_ready;
	uint16_t             atlas_tile_mask;
	uint8_t              atlas_l9_alb[16 * 4];
	uint8_t              atlas_l9_nrm[16 * 4];
	mob_shadow_pipe_t    shadow_pipe;
	mob_color_pipe_t     color_pipe;
	mob_fur_pipe_t       fur_pipe;
} s_mg;

/* =========================================================================
 * Shader Source Getters (for offline glslangValidator unit tests)
 * ========================================================================= */

const char *nd_mob_gl_shadow_vs_src(void) { return s_mob_shadow_vs; }
const char *nd_mob_gl_shadow_fs_src(void) { return s_mob_shadow_fs; }

const char *
nd_mob_gl_fur_vs_src(void)
{
	_Static_assert(sizeof(s_mob_fur_vs_a) + sizeof(s_mob_fur_vs_b) <= 8192u,
	               "s_mob_fur_vs chunks exceed static buffer");
	static char buf[8192];
	static int built = 0;
	if (!built) {
		size_t la = sizeof(s_mob_fur_vs_a) - 1u;
		size_t lb = sizeof(s_mob_fur_vs_b) - 1u;
		memcpy(buf, s_mob_fur_vs_a, la);
		memcpy(buf + la, s_mob_fur_vs_b, lb + 1u);
		built = 1;
	}
	return buf;
}

const char *
nd_mob_gl_fur_fs_src(void)
{
	_Static_assert(sizeof(s_mob_fur_fs_a) + sizeof(s_mob_fur_fs_b) <= 8192u,
	               "s_mob_fur_fs chunks exceed static buffer");
	static char buf[8192];
	static int built = 0;
	if (!built) {
		size_t la = sizeof(s_mob_fur_fs_a) - 1u;
		size_t lb = sizeof(s_mob_fur_fs_b) - 1u;
		memcpy(buf, s_mob_fur_fs_a, la);
		memcpy(buf + la, s_mob_fur_fs_b, lb + 1u);
		built = 1;
	}
	return buf;
}

const char *
nd_mob_gl_color_vs_src(void)
{
	_Static_assert(sizeof(s_mob_color_vs_a) + sizeof(s_mob_color_vs_b) <= 8192u,
	               "s_mob_color_vs chunks exceed static concatenation buffer");
	static char buf[8192];
	static int built = 0;
	if (!built) {
		size_t la = sizeof(s_mob_color_vs_a) - 1u;
		size_t lb = sizeof(s_mob_color_vs_b) - 1u;
		memcpy(buf, s_mob_color_vs_a, la);
		memcpy(buf + la, s_mob_color_vs_b, lb + 1u);
		built = 1;
	}
	return buf;
}

const char *
nd_mob_gl_color_fs_src(void)
{
	_Static_assert(sizeof(s_mob_color_fs_a) + sizeof(s_mob_color_fs_b1) +
	               sizeof(s_mob_color_fs_b2) + sizeof(s_mob_color_fs_c1) +
	               sizeof(s_mob_color_fs_c2) + sizeof(s_mob_color_fs_c3) +
	               sizeof(s_mob_color_fs_d1) + sizeof(s_mob_color_fs_d2) <= 24576u,
	               "s_mob_color_fs chunks exceed static concatenation buffer");
	static char buf[24576];
	static int built = 0;
	if (!built) {
		size_t off = 0;
		size_t n;
		n = sizeof(s_mob_color_fs_a)  - 1u; memcpy(buf + off, s_mob_color_fs_a,  n); off += n;
		n = sizeof(s_mob_color_fs_b1) - 1u; memcpy(buf + off, s_mob_color_fs_b1, n); off += n;
		n = sizeof(s_mob_color_fs_b2) - 1u; memcpy(buf + off, s_mob_color_fs_b2, n); off += n;
		n = sizeof(s_mob_color_fs_c1) - 1u; memcpy(buf + off, s_mob_color_fs_c1, n); off += n;
		n = sizeof(s_mob_color_fs_c2) - 1u; memcpy(buf + off, s_mob_color_fs_c2, n); off += n;
		n = sizeof(s_mob_color_fs_c3) - 1u; memcpy(buf + off, s_mob_color_fs_c3, n); off += n;
		n = sizeof(s_mob_color_fs_d1) - 1u; memcpy(buf + off, s_mob_color_fs_d1, n); off += n;
		n = sizeof(s_mob_color_fs_d2) - 1u; memcpy(buf + off, s_mob_color_fs_d2, n + 1u);
		built = 1;
	}
	return buf;
}

/* =========================================================================
 * Internal Helpers: Angle Wrapping, Species Cache, Shader Compilation
 * ========================================================================= */

static inline float
mg_wrap_pi(float a)
{
	while (a >  (float)M_PI) a -= 2.0f * (float)M_PI;
	while (a < -(float)M_PI) a += 2.0f * (float)M_PI;
	return a;
}

static inline uint8_t
mg_age_bucket(float age_ratio)
{
	return creature_age_bucket(age_ratio);
}

static inline uint8_t
mg_coat_bucket(float coat_density)
{
	if (coat_density <= 0.45f) return 0u;
	if (coat_density <= 0.75f) return 1u;
	return 2u;
}

static int
mg_reserve_cpu_mesh(uint32_t add_verts, uint32_t add_idxs)
{
	if (s_mg.cpu_vert_count + add_verts > s_mg.cpu_vert_cap) {
		uint32_t ncap = s_mg.cpu_vert_cap ? s_mg.cpu_vert_cap * 2u : 4096u;
		while (ncap < s_mg.cpu_vert_count + add_verts)
			ncap *= 2u;
		nd_mob_gl_vert_t *nv = (nd_mob_gl_vert_t *)realloc(
			s_mg.cpu_verts, (size_t)ncap * sizeof(*nv));
		if (!nv) return -1;
		s_mg.cpu_verts = nv;
		s_mg.cpu_vert_cap = ncap;
	}
	if (s_mg.cpu_idx_count + add_idxs > s_mg.cpu_idx_cap) {
		uint32_t ncap = s_mg.cpu_idx_cap ? s_mg.cpu_idx_cap * 2u : 16384u;
		while (ncap < s_mg.cpu_idx_count + add_idxs)
			ncap *= 2u;
		uint32_t *ni = (uint32_t *)realloc(
			s_mg.cpu_indices, (size_t)ncap * sizeof(*ni));
		if (!ni) return -1;
		s_mg.cpu_indices = ni;
		s_mg.cpu_idx_cap = ncap;
	}
	return 0;
}

static int
mg_reserve_species(uint32_t need)
{
	if (need <= s_mg.species_cap)
		return 0;
	uint32_t ncap = s_mg.species_cap ? s_mg.species_cap * 2u : ND_MOB_GL_INIT_SPECIES_CAP;
	while (ncap < need)
		ncap *= 2u;
	mob_species_entry_t *ns = (mob_species_entry_t *)realloc(
		s_mg.species, (size_t)ncap * sizeof(*ns));
	if (!ns) return -1;
	s_mg.species = ns;
	mob_batch_slice_t *nb = (mob_batch_slice_t *)realloc(
		s_mg.batches, (size_t)ncap * sizeof(*nb));
	if (!nb) return -1;
	s_mg.batches = nb;
	uint32_t *nc = (uint32_t *)realloc(
		s_mg.sp_counts, (size_t)ncap * sizeof(*nc));
	if (!nc) return -1;
	s_mg.sp_counts = nc;
	memset(&s_mg.species[s_mg.species_cap], 0,
	       (size_t)(ncap - s_mg.species_cap) * sizeof(*ns));
	memset(&s_mg.batches[s_mg.species_cap], 0,
	       (size_t)(ncap - s_mg.species_cap) * sizeof(*nb));
	memset(&s_mg.sp_counts[s_mg.species_cap], 0,
	       (size_t)(ncap - s_mg.species_cap) * sizeof(*nc));
	s_mg.species_cap = ncap;
	return 0;
}

static void
mg_copy_mesh_verts(nd_mob_gl_vert_t *dv, uint32_t *di, uint32_t base_v,
                   const mob_mesh3d_t *tmp)
{
	for (uint32_t v = 0; v < tmp->vtx_count; v++) {
		const mob_vtx3d_t *sv = &tmp->vtx[v];
		dv[v].pos[0]     = sv->x;
		dv[v].pos[1]     = sv->y;
		dv[v].pos[2]     = sv->z;
		dv[v].nrm[0]     = sv->nx;
		dv[v].nrm[1]     = sv->ny;
		dv[v].nrm[2]     = sv->nz;
		dv[v].col[0]     = sv->r;
		dv[v].col[1]     = sv->g;
		dv[v].col[2]     = sv->b;
		dv[v].col[3]     = sv->ao;
		dv[v].bone0      = (sv->bone_idx  < MOB_MAX_BONES) ? sv->bone_idx  : 0u;
		dv[v].bone1      = (sv->bone_idx2 < MOB_MAX_BONES) ? sv->bone_idx2 : 0u;
		dv[v].mat_id     = sv->mat_id;
		dv[v].part_flags = sv->pal_slot;
		dv[v].bone_w     = sv->bone_weight;
		dv[v].uv[0]      = sv->u;
		dv[v].uv[1]      = sv->v;
		dv[v].uv_scale   = (sv->uv_scale > 0.01f) ? sv->uv_scale : 1.0f;
		dv[v].uv_tile    = sv->uv_tile;
		dv[v].surf_flags = sv->surf_flags;
		dv[v].aux0       = sv->aux0;
		dv[v].aux1       = sv->aux1;
	}
	for (uint32_t k = 0; k < tmp->idx_count; k++)
		di[k] = base_v + (uint32_t)tmp->idx[k];
}

static uint32_t
mg_count_fur_indices(const mob_mesh3d_t *tmp)
{
	uint32_t fc = 0u;
	for (uint32_t k = 0; k + 2u < tmp->idx_count; k += 3u) {
		uint16_t i0 = tmp->idx[k + 0u];
		uint16_t i1 = tmp->idx[k + 1u];
		uint16_t i2 = tmp->idx[k + 2u];
		if ((tmp->vtx[i0].surf_flags & MOB_SURF_FUR_SHELL) &&
		    (tmp->vtx[i1].surf_flags & MOB_SURF_FUR_SHELL) &&
		    (tmp->vtx[i2].surf_flags & MOB_SURF_FUR_SHELL)) {
			fc += 3u;
		}
	}
	return fc;
}

static uint32_t
mg_copy_fur_indices(uint32_t *di, uint32_t base_v, const mob_mesh3d_t *tmp)
{
	uint32_t out_n = 0u;
	for (uint32_t k = 0; k + 2u < tmp->idx_count; k += 3u) {
		uint16_t i0 = tmp->idx[k + 0u];
		uint16_t i1 = tmp->idx[k + 1u];
		uint16_t i2 = tmp->idx[k + 2u];
		if ((tmp->vtx[i0].surf_flags & MOB_SURF_FUR_SHELL) &&
		    (tmp->vtx[i1].surf_flags & MOB_SURF_FUR_SHELL) &&
		    (tmp->vtx[i2].surf_flags & MOB_SURF_FUR_SHELL)) {
			di[out_n++] = base_v + (uint32_t)i0;
			di[out_n++] = base_v + (uint32_t)i1;
			di[out_n++] = base_v + (uint32_t)i2;
		}
	}
	return out_n;
}

static int
mg_get_or_build_species(const creature_dna_t *dna, const creature_state_t *st, int is_preview)
{
	uint8_t  arch  = dna->archetype;
	uint8_t  sp    = dna->species;
	float    eff_coat = dna->coat_density * ((st && st->coat_state) ? 0.25f : 1.0f);
	uint8_t  ab    = mg_age_bucket(st ? st->age : 1.0f);
	uint8_t  cb    = mg_coat_bucket(eff_coat);
	uint8_t  pat   = dna->pattern_type;
	uint32_t ghash = creature_dna_geom_hash(dna, st);

	if (is_preview) {
		if (s_mg.preview_slot >= 0 && (uint32_t)s_mg.preview_slot < s_mg.species_count) {
			const mob_species_entry_t *pe = &s_mg.species[s_mg.preview_slot];
			if (pe->used && pe->geom_hash == ghash &&
			    pe->archetype == arch && pe->species == sp &&
			    pe->age_bucket == ab && pe->coat_bucket == cb && pe->pattern_type == pat) {
				return (int)s_mg.preview_slot;
			}
		}
	} else {
		for (uint32_t i = 0; i < s_mg.species_count; i++) {
			const mob_species_entry_t *e = &s_mg.species[i];
			if (e->used && !e->is_preview && e->geom_hash == ghash &&
			    e->archetype == arch && e->species == sp &&
			    e->age_bucket == ab && e->coat_bucket == cb && e->pattern_type == pat) {
				return (int)i;
			}
		}
	}

	enum { SCRATCH_MAX_VTX = 24576u, SCRATCH_MAX_IDX = 131072u };
	mob_vtx3d_t *svtx = (mob_vtx3d_t *)malloc(SCRATCH_MAX_VTX * sizeof(*svtx));
	uint16_t    *sidx = (uint16_t *)malloc(SCRATCH_MAX_IDX * sizeof(*sidx));
	if (!svtx || !sidx) {
		free(svtx);
		free(sidx);
		return -1;
	}

	mob_mesh3d_t tmp;
	memset(&tmp, 0, sizeof(tmp));
	tmp.vtx     = svtx;
	tmp.idx     = sidx;
	tmp.max_vtx = SCRATCH_MAX_VTX;
	tmp.max_idx = SCRATCH_MAX_IDX;

	mob_build_mesh(dna, st, &tmp);
	if (tmp.vtx_count == 0 || tmp.idx_count == 0) {
		free(svtx);
		free(sidx);
		return -1;
	}

	uint32_t fur_ic = mg_count_fur_indices(&tmp);
	uint32_t total_ic = tmp.idx_count + fur_ic;

	if (is_preview) {
		uint32_t slot;
		if (s_mg.preview_slot < 0) {
			if (mg_reserve_species(s_mg.species_count + 1u) != 0) {
				free(svtx);
				free(sidx);
				return -1;
			}
			uint32_t vcap = (tmp.vtx_count + 2048u > 12288u) ? (tmp.vtx_count + 2048u) : 12288u;
			uint32_t icap = (total_ic + 12288u > 81920u) ? (total_ic + 12288u) : 81920u;
			if (mg_reserve_cpu_mesh(vcap, icap) != 0) {
				free(svtx);
				free(sidx);
				return -1;
			}
			slot = s_mg.species_count++;
			mob_species_entry_t *e = &s_mg.species[slot];
			memset(e, 0, sizeof(*e));
			e->first_vert = s_mg.cpu_vert_count;
			e->first_idx  = s_mg.cpu_idx_count;
			memset(&s_mg.cpu_verts[e->first_vert], 0, (size_t)vcap * sizeof(nd_mob_gl_vert_t));
			memset(&s_mg.cpu_indices[e->first_idx], 0, (size_t)icap * sizeof(uint32_t));
			s_mg.cpu_vert_count += vcap;
			s_mg.cpu_idx_count  += icap;
			s_mg.preview_slot     = (int32_t)slot;
			s_mg.preview_vert_cap = vcap;
			s_mg.preview_idx_cap  = icap;
			s_mg.mesh_gpu_dirty   = 1u;
		} else {
			slot = (uint32_t)s_mg.preview_slot;
			mob_species_entry_t *e = &s_mg.species[slot];
			if (tmp.vtx_count > s_mg.preview_vert_cap || total_ic > s_mg.preview_idx_cap) {
				uint32_t vcap = (tmp.vtx_count + 2048u > s_mg.preview_vert_cap * 2u)
					? (tmp.vtx_count + 2048u) : (s_mg.preview_vert_cap * 2u);
				uint32_t icap = (total_ic + 12288u > s_mg.preview_idx_cap * 2u)
					? (total_ic + 12288u) : (s_mg.preview_idx_cap * 2u);
				if (mg_reserve_cpu_mesh(vcap, icap) != 0) {
					free(svtx);
					free(sidx);
					return -1;
				}
				e->first_vert = s_mg.cpu_vert_count;
				e->first_idx  = s_mg.cpu_idx_count;
				memset(&s_mg.cpu_verts[e->first_vert], 0, (size_t)vcap * sizeof(nd_mob_gl_vert_t));
				memset(&s_mg.cpu_indices[e->first_idx], 0, (size_t)icap * sizeof(uint32_t));
				s_mg.cpu_vert_count += vcap;
				s_mg.cpu_idx_count  += icap;
				s_mg.preview_vert_cap = vcap;
				s_mg.preview_idx_cap  = icap;
				s_mg.mesh_gpu_dirty   = 1u;
			} else {
				s_mg.preview_gpu_dirty = 1u;
			}
		}
		mob_species_entry_t *e = &s_mg.species[slot];
		e->used         = 1u;
		e->is_preview   = 1u;
		e->archetype    = arch;
		e->species      = sp;
		e->age_bucket   = ab;
		e->coat_bucket  = cb;
		e->pattern_type = pat;
		e->geom_hash    = ghash;
		e->vert_count    = tmp.vtx_count;
		e->idx_count     = tmp.idx_count;
		e->fur_first_idx = e->first_idx + tmp.idx_count;
		e->fur_idx_count = fur_ic;
		e->skel          = tmp.skel;
		uint8_t hc = 0u;
		for (uint32_t vi = 0; vi < tmp.vtx_count; vi++) {
			if (tmp.vtx[vi].surf_flags & MOB_SURF_CUTOUT) { hc = 1u; break; }
		}
		e->has_cutout = hc;
		mg_copy_mesh_verts(&s_mg.cpu_verts[e->first_vert],
		                   &s_mg.cpu_indices[e->first_idx],
		                   e->first_vert, &tmp);
		if (fur_ic > 0u)
			(void)mg_copy_fur_indices(&s_mg.cpu_indices[e->fur_first_idx], e->first_vert, &tmp);
		free(svtx);
		free(sidx);
		return (int)slot;
	}

	if (mg_reserve_species(s_mg.species_count + 1u) != 0 ||
	    mg_reserve_cpu_mesh(tmp.vtx_count, total_ic) != 0) {
		free(svtx);
		free(sidx);
		return -1;
	}

	uint32_t slot = s_mg.species_count++;
	mob_species_entry_t *e = &s_mg.species[slot];
	memset(e, 0, sizeof(*e));
	e->used         = 1u;
	e->is_preview   = 0u;
	e->archetype    = arch;
	e->species      = sp;
	e->age_bucket   = ab;
	e->coat_bucket  = cb;
	e->pattern_type = pat;
	e->geom_hash    = ghash;
	e->first_vert    = s_mg.cpu_vert_count;
	e->vert_count    = tmp.vtx_count;
	e->first_idx     = s_mg.cpu_idx_count;
	e->idx_count     = tmp.idx_count;
	e->fur_first_idx = e->first_idx + tmp.idx_count;
	e->fur_idx_count = fur_ic;
	e->skel          = tmp.skel;
	for (uint32_t vi = 0; vi < tmp.vtx_count; vi++) {
		if (tmp.vtx[vi].surf_flags & MOB_SURF_CUTOUT) { e->has_cutout = 1u; break; }
	}

	mg_copy_mesh_verts(&s_mg.cpu_verts[e->first_vert],
	                   &s_mg.cpu_indices[e->first_idx],
	                   e->first_vert, &tmp);
	if (fur_ic > 0u)
		(void)mg_copy_fur_indices(&s_mg.cpu_indices[e->fur_first_idx], e->first_vert, &tmp);

	s_mg.cpu_vert_count += tmp.vtx_count;
	s_mg.cpu_idx_count  += total_ic;
	s_mg.mesh_gpu_dirty  = 1u;

	free(svtx);
	free(sidx);
	return (int)slot;
}

static mob_actor_track_t *
mg_find_or_alloc_track(uint64_t ref, float wx, float wy, float wz, float yaw)
{
	int free_idx = -1;
	int oldest_idx = 0;
	uint32_t oldest_frame = 0xFFFFFFFFu;

	for (int i = 0; i < (int)ND_MOB_GL_MAX_ACTORS; i++) {
		if (s_mg.tracks[i].used) {
			if (s_mg.tracks[i].ref == ref)
				return &s_mg.tracks[i];
			if (s_mg.tracks[i].last_frame < oldest_frame) {
				oldest_frame = s_mg.tracks[i].last_frame;
				oldest_idx = i;
			}
		} else if (free_idx < 0) {
			free_idx = i;
		}
	}

	int slot = (free_idx >= 0) ? free_idx : oldest_idx;
	mob_actor_track_t *t = &s_mg.tracks[slot];
	memset(t, 0, sizeof(*t));
	t->used       = 1u;
	t->ref        = ref;
	t->last_frame = s_mg.frame_seq;
	t->prev_wx    = wx;
	t->prev_wy    = wy;
	t->prev_wz    = wz;
	t->cur_yaw    = yaw;
	t->phase_seed = (float)((ref * 2654435761u) & 0xFFFFu) * (6.2831853f / 65536.0f);
	uint32_t rs   = (uint32_t)((ref ^ (ref >> 32)) * 2654435761u) ^ 0xA511E9B3u;
	t->rng_state  = rs ? rs : 1u;
	t->blink_period  = 3.0f + (float)(t->rng_state & 0xFFu) * (2.2f / 255.0f);
	t->blink_timer   = (float)((t->rng_state >> 8) & 0xFFu) * (t->blink_period / 255.0f);
	t->saccade_timer = 1.6f + (float)((t->rng_state >> 16) & 0xFFu) * (2.2f / 255.0f);
	return t;
}

static float
mg_track_rand01(mob_actor_track_t *t)
{
	uint32_t x = t->rng_state;
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	t->rng_state = x ? x : 1u;
	return (float)(t->rng_state & 0xFFFFu) * (1.0f / 65535.0f);
}

static void
mg_step_spring(float *val, float *vel, float target, float k, float c,
               float dt, float lo, float hi)
{
	/* Sub-stepped semi-implicit Euler guarantees unconditional stability for dt <= 0.12s */
	int steps = (dt > 0.025f) ? 4 : 2;
	float h = dt / (float)steps;
	for (int i = 0; i < steps; i++) {
		float acc = k * (target - *val) - c * (*vel);
		*vel += acc * h;
		*val += (*vel) * h;
		if (*val < lo) { *val = lo; if (*vel < 0.0f) *vel = 0.0f; }
		if (*val > hi) { *val = hi; if (*vel > 0.0f) *vel = 0.0f; }
	}
}

static void
mg_step_living_motion(mob_actor_track_t *tr, float dt,
                      float speed_norm, float turn_rate, float hop_vel,
                      float *out_blink_t, float *out_breath_t, float *out_eye_yaw)
{
	/* 2nd-order damped angular springs for cloak/tail and hair/beard/mane */
	float tgt_cp = mob_clampf(-speed_norm * 0.48f - fmaxf(0.0f, hop_vel) * 0.08f, -0.78f, 0.35f);
	float tgt_cr = mob_clampf(-turn_rate * 0.14f, -0.45f, 0.45f);
	float tgt_hp = mob_clampf(-speed_norm * 0.28f - fmaxf(0.0f, hop_vel) * 0.06f, -0.50f, 0.35f);
	float tgt_hr = mob_clampf(-turn_rate * 0.10f, -0.38f, 0.38f);

	mg_step_spring(&tr->cloak_pitch, &tr->cloak_pitch_v, tgt_cp, 42.0f, 8.5f, dt, -0.85f, 0.45f);
	mg_step_spring(&tr->cloak_roll,  &tr->cloak_roll_v,  tgt_cr, 38.0f, 8.0f, dt, -0.55f, 0.55f);
	mg_step_spring(&tr->hair_pitch,  &tr->hair_pitch_v,  tgt_hp, 65.0f, 11.0f, dt, -0.55f, 0.45f);
	mg_step_spring(&tr->hair_roll,   &tr->hair_roll_v,   tgt_hr, 60.0f, 10.5f, dt, -0.45f, 0.45f);

	/* Deterministic 3.0-5.2 s eyelid blink (140 ms smooth close/open bell) */
	const float k_blink_dur = 0.14f;
	tr->blink_timer += dt;
	if (tr->blink_timer >= tr->blink_period) {
		tr->blink_timer -= tr->blink_period;
		tr->blink_period = 3.0f + mg_track_rand01(tr) * 2.2f;
	}
	float blink_t = 0.0f;
	if (tr->blink_timer < k_blink_dur) {
		float u = tr->blink_timer / k_blink_dur;
		float s = sinf(u * 3.14159265f);
		blink_t = s * s;
	}

	/* Micro gaze saccade (subtle eye darting every 1.8-4.2 s) */
	tr->saccade_timer -= dt;
	if (tr->saccade_timer <= 0.0f) {
		tr->saccade_timer = 1.8f + mg_track_rand01(tr) * 2.4f;
		float r = mg_track_rand01(tr);
		tr->eye_yaw_tgt = (r < 0.35f) ? 0.0f : ((r - 0.675f) * 0.85f);
		tr->eye_yaw_tgt = mob_clampf(tr->eye_yaw_tgt, -0.32f, 0.32f);
	}
	float sb = 1.0f - expf(-dt * 14.0f);
	tr->eye_yaw += (tr->eye_yaw_tgt - tr->eye_yaw) * sb;

	/* Living breathing cycle [0..1] */
	float breath_t = 0.5f + 0.5f * sinf(tr->anim_sec * 2.1f + tr->phase_seed);

	*out_blink_t  = blink_t;
	*out_breath_t = breath_t;
	*out_eye_yaw  = tr->eye_yaw;
}

static GLuint
mg_compile_shader_async(GLenum type, const char *src)
{
	GLuint sh = glCreateShader(type);
	if (!sh) return 0;
	glShaderSource(sh, src, strlen(src));
	glCompileShader(sh);
	return sh;
}

static GLuint
mg_create_program_async(const char *vs_src, const char *fs_src)
{
	GLuint vs = mg_compile_shader_async(GL_VERTEX_SHADER, vs_src);
	if (!vs) return 0;
	GLuint fs = mg_compile_shader_async(GL_FRAGMENT_SHADER, fs_src);
	if (!fs) {
		glDeleteShader(vs);
		return 0;
	}
	GLuint prog = glCreateProgram();
	if (!prog) {
		glDeleteShader(vs);
		glDeleteShader(fs);
		return 0;
	}
	glAttachShader(prog, vs);
	glAttachShader(prog, fs);
	glLinkProgram(prog);
	glDeleteShader(vs);
	glDeleteShader(fs);
	return prog;
}

static GLint
mg_uloc(GLuint prog, const char *name)
{
	return glGetUniformLocation(prog, name, strlen(name));
}

static int
mg_poll_program(GLuint *prog, GLuint *pending_prog, uint8_t *link_failed)
{
	if (*prog) return 1;
	if (!*pending_prog) return 0;
	if (!glGetProgramParameter(*pending_prog, GL_COMPLETION_STATUS_KHR))
		return 0;
	if (!glGetProgramParameter(*pending_prog, GL_LINK_STATUS)) {
		glDeleteProgram(*pending_prog);
		*pending_prog = 0;
		*link_failed = 1u;
		return -1;
	}
	*prog = *pending_prog;
	*pending_prog = 0;
	return 1;
}

static void
mg_init_shadow_locs(void)
{
	GLuint p = s_mg.shadow_pipe.prog;
	s_mg.shadow_pipe.uBoneTex      = mg_uloc(p, "uBoneTex");
	s_mg.shadow_pipe.uAtlasTex     = mg_uloc(p, "uAtlasTex");
	s_mg.shadow_pipe.uLightVP      = mg_uloc(p, "uLightVP");
	s_mg.shadow_pipe.uShadowOrigin = mg_uloc(p, "uShadowOrigin");
	s_mg.shadow_pipe.uSeaLevel     = mg_uloc(p, "uSeaLevel");
}

static void
mg_init_color_locs(void)
{
	GLuint p = s_mg.color_pipe.prog;
	s_mg.color_pipe.uBoneTex       = mg_uloc(p, "uBoneTex");
	s_mg.color_pipe.uAtlasTex      = mg_uloc(p, "uAtlasTex");
	s_mg.color_pipe.uNormTex       = mg_uloc(p, "uNormTex");
	s_mg.color_pipe.uMVP           = mg_uloc(p, "uMVP");
	s_mg.color_pipe.uCamPos        = mg_uloc(p, "uCamPos");
	s_mg.color_pipe.uSunDir        = mg_uloc(p, "uSunDir");
	s_mg.color_pipe.uEast          = mg_uloc(p, "uEast");
	s_mg.color_pipe.uSouth         = mg_uloc(p, "uSouth");
	s_mg.color_pipe.uUp            = mg_uloc(p, "uUp");
	s_mg.color_pipe.uShadowTex     = mg_uloc(p, "uShadowTex");
	s_mg.color_pipe.uShadowVP      = mg_uloc(p, "uShadowVP");
	s_mg.color_pipe.uShadowOrigin  = mg_uloc(p, "uShadowOrigin");
	s_mg.color_pipe.uShadowActive  = mg_uloc(p, "uShadowActive");
	s_mg.color_pipe.uSkyCol        = mg_uloc(p, "uSkyCol");
	s_mg.color_pipe.uOwnerLight    = mg_uloc(p, "uOwnerLight");
	s_mg.color_pipe.uFogStart      = mg_uloc(p, "uFogStart");
	s_mg.color_pipe.uFogEnd        = mg_uloc(p, "uFogEnd");
	s_mg.color_pipe.uSeaLevel      = mg_uloc(p, "uSeaLevel");
	s_mg.color_pipe.uAtmoIntensity = mg_uloc(p, "uAtmoIntensity");
	s_mg.color_pipe.uCutoutPass    = mg_uloc(p, "uCutoutPass");
}

static void
mg_init_fur_locs(void)
{
	GLuint p = s_mg.fur_pipe.prog;
	s_mg.fur_pipe.uBoneTex       = mg_uloc(p, "uBoneTex");
	s_mg.fur_pipe.uMVP           = mg_uloc(p, "uMVP");
	s_mg.fur_pipe.uCamPos        = mg_uloc(p, "uCamPos");
	s_mg.fur_pipe.uSunDir        = mg_uloc(p, "uSunDir");
	s_mg.fur_pipe.uEast          = mg_uloc(p, "uEast");
	s_mg.fur_pipe.uSouth         = mg_uloc(p, "uSouth");
	s_mg.fur_pipe.uUp            = mg_uloc(p, "uUp");
	s_mg.fur_pipe.uSkyCol        = mg_uloc(p, "uSkyCol");
	s_mg.fur_pipe.uFogStart      = mg_uloc(p, "uFogStart");
	s_mg.fur_pipe.uFogEnd        = mg_uloc(p, "uFogEnd");
	s_mg.fur_pipe.uSeaLevel      = mg_uloc(p, "uSeaLevel");
	s_mg.fur_pipe.uAtmoIntensity = mg_uloc(p, "uAtmoIntensity");
	s_mg.fur_pipe.uShellFrac     = mg_uloc(p, "uShellFrac");
}

static void
mg_setup_vao_attribs(size_t inst_base_bytes)
{
	glBindBuffer(GL_ARRAY_BUFFER, s_mg.vbo);
	glEnableVertexAttribArray(0);
	glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(nd_mob_gl_vert_t), offsetof(nd_mob_gl_vert_t, pos));
	glVertexAttribDivisor(0, 0);

	glEnableVertexAttribArray(1);
	glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(nd_mob_gl_vert_t), offsetof(nd_mob_gl_vert_t, nrm));
	glVertexAttribDivisor(1, 0);

	glEnableVertexAttribArray(2);
	glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(nd_mob_gl_vert_t), offsetof(nd_mob_gl_vert_t, col));
	glVertexAttribDivisor(2, 0);

	glEnableVertexAttribArray(3);
	glVertexAttribPointer(3, 4, GL_UNSIGNED_BYTE, GL_FALSE, sizeof(nd_mob_gl_vert_t), offsetof(nd_mob_gl_vert_t, bone0));
	glVertexAttribDivisor(3, 0);

	glEnableVertexAttribArray(4);
	glVertexAttribPointer(4, 1, GL_FLOAT, GL_FALSE, sizeof(nd_mob_gl_vert_t), offsetof(nd_mob_gl_vert_t, bone_w));
	glVertexAttribDivisor(4, 0);

	glEnableVertexAttribArray(9);
	glVertexAttribPointer(9, 3, GL_FLOAT, GL_FALSE, sizeof(nd_mob_gl_vert_t), offsetof(nd_mob_gl_vert_t, uv));
	glVertexAttribDivisor(9, 0);

	glEnableVertexAttribArray(10);
	glVertexAttribPointer(10, 4, GL_UNSIGNED_BYTE, GL_FALSE, sizeof(nd_mob_gl_vert_t), offsetof(nd_mob_gl_vert_t, uv_tile));
	glVertexAttribDivisor(10, 0);

	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_mg.ibo);

	glBindBuffer(GL_ARRAY_BUFFER, s_mg.inst_vbo);
	for (GLuint a = 0; a < 4u; a++) {
		glEnableVertexAttribArray(5u + a);
		glVertexAttribPointer(5u + a, 4, GL_FLOAT, GL_FALSE, sizeof(nd_mob_gl_inst_t),
		                      inst_base_bytes + (size_t)(a * 16u));
		glVertexAttribDivisor(5u + a, 1);
	}
}

static void
mg_bind_instance_base(size_t inst_base_bytes)
{
	glBindBuffer(GL_ARRAY_BUFFER, s_mg.inst_vbo);
	for (GLuint a = 0; a < 4u; a++) {
		glVertexAttribPointer(5u + a, 4, GL_FLOAT, GL_FALSE, sizeof(nd_mob_gl_inst_t),
		                      inst_base_bytes + (size_t)(a * 16u));
	}
}

static int
mg_ensure_gl(void)
{
	if (!s_mg.gl_buffers_ready) {
		s_mg.vbo       = glCreateBuffer();
		s_mg.ibo       = glCreateBuffer();
		s_mg.inst_vbo  = glCreateBuffer();
		s_mg.vao       = glCreateVertexArray();
		s_mg.bone_tex  = glCreateTexture();
		s_mg.atlas_tex = glCreateTexture();
		s_mg.norm_tex  = glCreateTexture();
		if (!s_mg.vbo || !s_mg.ibo || !s_mg.inst_vbo ||
		    !s_mg.bone_tex || !s_mg.atlas_tex || !s_mg.norm_tex)
			return -1;

		glBindBuffer(GL_ARRAY_BUFFER, s_mg.inst_vbo);
		glBufferData(GL_ARRAY_BUFFER, NULL, sizeof(s_mg.inst_buf), GL_DYNAMIC_DRAW);

		glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_BONE_TEX_UNIT);
		glBindTexture(GL_TEXTURE_2D, s_mg.bone_tex);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F,
		             (GLsizei)ND_MOB_GL_ACTOR_TEX_W, (GLsizei)ND_MOB_GL_BONE_TEX_H,
		             0, GL_RGBA, GL_FLOAT, s_mg.bone_cpu);

		if (s_mg.async_atlas) {
			/* Placeholder-first async boot: upload 1x1 neutral textures in <0.1 ms.
			 * Full 2048x2048 mip pyramid arrives tile-by-tile via nd_mob_gl_upload_atlas_tile(). */
			static const uint8_t k_ph_alb[4] = { 255u, 255u, 255u, 255u };
			static const uint8_t k_ph_nrm[4] = { 128u, 128u, 128u, 255u };
			glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_ATLAS_TEX_UNIT);
			glBindTexture(GL_TEXTURE_2D, s_mg.atlas_tex);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, k_ph_alb);

			glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_NORM_TEX_UNIT);
			glBindTexture(GL_TEXTURE_2D, s_mg.norm_tex);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, k_ph_nrm);
			glActiveTexture(GL_TEXTURE0);
			s_mg.atlas_ready = 0u;
			s_mg.atlas_tile_mask = 0u;
		} else {
			/* Synthesize & upload 2048x2048 procedural albedo/alpha + normal/rough/cavity atlases
			 * with custom pure-C coverage-preserving & unit-normal-preserving mip pyramid (levels 0..11) */
			size_t atlas_bytes = (size_t)MOB_ATLAS_SIZE * (size_t)MOB_ATLAS_SIZE * 4u;
			uint8_t *alb_buf = (uint8_t *)malloc(atlas_bytes);
			uint8_t *nrm_buf = (uint8_t *)malloc(atlas_bytes);
			uint8_t *mip_buf = (uint8_t *)malloc(atlas_bytes >> 2u);
			if (!alb_buf || !nrm_buf || !mip_buf) {
				free(alb_buf);
				free(nrm_buf);
				free(mip_buf);
				return -1;
			}
			mob_atlas_generate(alb_buf, nrm_buf);

			glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_ATLAS_TEX_UNIT);
			glBindTexture(GL_TEXTURE_2D, s_mg.atlas_tex);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
			{
				uint32_t mw = MOB_ATLAS_SIZE, mh = MOB_ATLAS_SIZE;
				uint8_t *cur = alb_buf;
				for (GLint lvl = 0; mw >= 1u && mh >= 1u; lvl++) {
					glTexImage2D(GL_TEXTURE_2D, lvl, GL_RGBA,
					             (GLsizei)mw, (GLsizei)mh,
					             0, GL_RGBA, GL_UNSIGNED_BYTE, cur);
					if (mw == 1u && mh == 1u) break;
					mob_atlas_downsample_albedo(cur, mw, mh, mip_buf);
					mw = (mw > 1u) ? (mw >> 1u) : 1u;
					mh = (mh > 1u) ? (mh >> 1u) : 1u;
					memcpy(alb_buf, mip_buf, (size_t)mw * (size_t)mh * 4u);
					cur = alb_buf;
				}
			}

			glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_NORM_TEX_UNIT);
			glBindTexture(GL_TEXTURE_2D, s_mg.norm_tex);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
			{
				uint32_t mw = MOB_ATLAS_SIZE, mh = MOB_ATLAS_SIZE;
				uint8_t *cur = nrm_buf;
				for (GLint lvl = 0; mw >= 1u && mh >= 1u; lvl++) {
					glTexImage2D(GL_TEXTURE_2D, lvl, GL_RGBA,
					             (GLsizei)mw, (GLsizei)mh,
					             0, GL_RGBA, GL_UNSIGNED_BYTE, cur);
					if (mw == 1u && mh == 1u) break;
					mob_atlas_downsample_norm(cur, mw, mh, mip_buf);
					mw = (mw > 1u) ? (mw >> 1u) : 1u;
					mh = (mh > 1u) ? (mh >> 1u) : 1u;
					memcpy(nrm_buf, mip_buf, (size_t)mw * (size_t)mh * 4u);
					cur = nrm_buf;
				}
			}

			free(mip_buf);
			free(alb_buf);
			free(nrm_buf);
			glActiveTexture(GL_TEXTURE0);
			s_mg.atlas_ready = 1u;
			s_mg.atlas_tile_mask = 0xFFFFu;
		}

		if (s_mg.vao) {
			glBindVertexArray(s_mg.vao);
			mg_setup_vao_attribs(0);
			glBindVertexArray(0);
		}

		s_mg.mesh_gpu_dirty    = 1u;
		s_mg.preview_gpu_dirty = 0u;
		s_mg.inst_gpu_dirty    = 1u;
		s_mg.gl_buffers_ready  = 1u;
	}

	if (!s_mg.shadow_pipe.prog && !s_mg.shadow_pipe.pending_prog && !s_mg.shadow_pipe.link_failed)
		s_mg.shadow_pipe.pending_prog = mg_create_program_async(s_mob_shadow_vs, s_mob_shadow_fs);
	if (!s_mg.color_pipe.prog && !s_mg.color_pipe.pending_prog && !s_mg.color_pipe.link_failed)
		s_mg.color_pipe.pending_prog = mg_create_program_async(nd_mob_gl_color_vs_src(), nd_mob_gl_color_fs_src());
	if (!s_mg.fur_pipe.prog && !s_mg.fur_pipe.pending_prog && !s_mg.fur_pipe.link_failed)
		s_mg.fur_pipe.pending_prog = mg_create_program_async(nd_mob_gl_fur_vs_src(), nd_mob_gl_fur_fs_src());

	if (!s_mg.shadow_pipe.prog &&
	    mg_poll_program(&s_mg.shadow_pipe.prog, &s_mg.shadow_pipe.pending_prog, &s_mg.shadow_pipe.link_failed) > 0) {
		mg_init_shadow_locs();
	}
	if (!s_mg.color_pipe.prog &&
	    mg_poll_program(&s_mg.color_pipe.prog, &s_mg.color_pipe.pending_prog, &s_mg.color_pipe.link_failed) > 0) {
		mg_init_color_locs();
	}
	if (!s_mg.fur_pipe.prog &&
	    mg_poll_program(&s_mg.fur_pipe.prog, &s_mg.fur_pipe.pending_prog, &s_mg.fur_pipe.link_failed) > 0) {
		mg_init_fur_locs();
	}

	s_mg.gl_ready = (s_mg.gl_buffers_ready && s_mg.color_pipe.prog != 0) ? 1u : 0u;
	return 0;
}

static void
mg_upload_dirty_gpu(void)
{
	if (s_mg.mesh_gpu_dirty && s_mg.cpu_vert_count > 0 && s_mg.cpu_idx_count > 0) {
		glBindBuffer(GL_ARRAY_BUFFER, s_mg.vbo);
		glBufferData(GL_ARRAY_BUFFER, s_mg.cpu_verts,
		             (size_t)s_mg.cpu_vert_count * sizeof(nd_mob_gl_vert_t),
		             GL_STATIC_DRAW);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_mg.ibo);
		glBufferData(GL_ELEMENT_ARRAY_BUFFER, s_mg.cpu_indices,
		             (size_t)s_mg.cpu_idx_count * sizeof(uint32_t),
		             GL_STATIC_DRAW);
		s_mg.mesh_gpu_dirty    = 0u;
		s_mg.preview_gpu_dirty = 0u;
	} else if (s_mg.preview_gpu_dirty && s_mg.preview_slot >= 0 &&
	           (uint32_t)s_mg.preview_slot < s_mg.species_count) {
		const mob_species_entry_t *pe = &s_mg.species[s_mg.preview_slot];
		if (pe->vert_count > 0 && pe->idx_count > 0) {
			glBindBuffer(GL_ARRAY_BUFFER, s_mg.vbo);
			glBufferSubData(GL_ARRAY_BUFFER,
			                (size_t)pe->first_vert * sizeof(nd_mob_gl_vert_t),
			                (size_t)pe->vert_count * sizeof(nd_mob_gl_vert_t),
			                &s_mg.cpu_verts[pe->first_vert]);
			glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_mg.ibo);
			glBufferSubData(GL_ELEMENT_ARRAY_BUFFER,
			                (size_t)pe->first_idx * sizeof(uint32_t),
			                (size_t)(pe->idx_count + pe->fur_idx_count) * sizeof(uint32_t),
			                &s_mg.cpu_indices[pe->first_idx]);
		}
		s_mg.preview_gpu_dirty = 0u;
	}
	if (s_mg.inst_gpu_dirty && s_mg.active_actors > 0) {
		glBindBuffer(GL_ARRAY_BUFFER, s_mg.inst_vbo);
		glBufferSubData(GL_ARRAY_BUFFER, 0,
		                (size_t)s_mg.active_actors * sizeof(nd_mob_gl_inst_t),
		                s_mg.inst_buf);

		glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_BONE_TEX_UNIT);
		glBindTexture(GL_TEXTURE_2D, s_mg.bone_tex);
		glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
		glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0,
		                (GLsizei)ND_MOB_GL_ACTOR_TEX_W, (GLsizei)s_mg.active_actors,
		                GL_RGBA, GL_FLOAT, s_mg.bone_cpu);
		glActiveTexture(GL_TEXTURE0);
		s_mg.inst_gpu_dirty = 0u;
	}
}

/* =========================================================================
 * XY Hook Implementations
 * ========================================================================= */

XY_IMPL(int, nd_mob_gl_init, int, flags)
{
	if (!s_mg.inited) {
		memset(&s_mg, 0, sizeof(s_mg));
		s_mg.preview_slot = -1;
		/* Initialize actor LUT rows to identity bones + white default palette (blink_t = 0) */
		for (uint32_t a = 0; a < ND_MOB_GL_MAX_ACTORS; a++) {
			float *row = &s_mg.bone_cpu[a * ND_MOB_GL_ROW_FLOATS];
			for (uint32_t b = 0; b < MOB_MAX_BONES; b++) {
				float *m = &row[b * 12u];
				m[0] = 1.0f; m[5] = 1.0f; m[10] = 1.0f;
			}
			float *pal = &row[MOB_MAX_BONES * 12u];
			for (uint32_t pc = 0; pc < ND_MOB_GL_PAL_TEXELS; pc++) {
				pal[pc * 4u + 0u] = 1.0f;
				pal[pc * 4u + 1u] = 1.0f;
				pal[pc * 4u + 2u] = 1.0f;
				pal[pc * 4u + 3u] = 0.0f;
			}
		}
		s_mg.async_atlas = (flags & ND_MOB_GL_FLAG_ASYNC_ATLAS) ? 1u : 0u;
		s_mg.inited = 1u;
	} else if (!s_mg.gl_buffers_ready && (flags & ND_MOB_GL_FLAG_ASYNC_ATLAS)) {
		s_mg.async_atlas = 1u;
	}
	return 0;
}

XY_IMPL(int, nd_mob_gl_shutdown, int, flags)
{
	if (flags && s_mg.gl_buffers_ready) {
		if (s_mg.shadow_pipe.prog)         glDeleteProgram(s_mg.shadow_pipe.prog);
		if (s_mg.shadow_pipe.pending_prog) glDeleteProgram(s_mg.shadow_pipe.pending_prog);
		if (s_mg.color_pipe.prog)          glDeleteProgram(s_mg.color_pipe.prog);
		if (s_mg.color_pipe.pending_prog)  glDeleteProgram(s_mg.color_pipe.pending_prog);
		if (s_mg.fur_pipe.prog)            glDeleteProgram(s_mg.fur_pipe.prog);
		if (s_mg.fur_pipe.pending_prog)    glDeleteProgram(s_mg.fur_pipe.pending_prog);
		if (s_mg.vao)                      glDeleteVertexArray(s_mg.vao);
		if (s_mg.vbo)                      glDeleteBuffer(s_mg.vbo);
		if (s_mg.ibo)                      glDeleteBuffer(s_mg.ibo);
		if (s_mg.inst_vbo)                 glDeleteBuffer(s_mg.inst_vbo);
		if (s_mg.bone_tex)                 glDeleteTexture(s_mg.bone_tex);
		if (s_mg.atlas_tex)                glDeleteTexture(s_mg.atlas_tex);
		if (s_mg.norm_tex)                 glDeleteTexture(s_mg.norm_tex);
		if (s_mg.staging_atlas_tex)        glDeleteTexture(s_mg.staging_atlas_tex);
		if (s_mg.staging_norm_tex)         glDeleteTexture(s_mg.staging_norm_tex);
	}
	free(s_mg.species);
	free(s_mg.batches);
	free(s_mg.sp_counts);
	free(s_mg.cpu_verts);
	free(s_mg.cpu_indices);
	memset(&s_mg, 0, sizeof(s_mg));
	s_mg.preview_slot = -1;
	return 0;
}

XY_IMPL(int, nd_mob_gl_reset_context, int, flags)
{
	(void)flags;
	s_mg.gl_buffers_ready = 0u;
	s_mg.gl_ready = 0u;
	s_mg.vao = 0;
	s_mg.vbo = 0;
	s_mg.ibo = 0;
	s_mg.inst_vbo = 0;
	s_mg.bone_tex = 0;
	s_mg.atlas_tex = 0;
	s_mg.norm_tex = 0;
	s_mg.staging_atlas_tex = 0;
	s_mg.staging_norm_tex = 0;
	s_mg.atlas_ready = 0u;
	s_mg.atlas_tile_mask = 0u;
	memset(&s_mg.shadow_pipe, 0, sizeof(s_mg.shadow_pipe));
	memset(&s_mg.color_pipe, 0, sizeof(s_mg.color_pipe));
	memset(&s_mg.fur_pipe, 0, sizeof(s_mg.fur_pipe));
	s_mg.mesh_gpu_dirty = 1u;
	s_mg.preview_gpu_dirty = 0u;
	s_mg.inst_gpu_dirty = 1u;
	return 0;
}

XY_IMPL(int, nd_mob_gl_upload_atlas_tile, uint32_t, tile, const uint8_t *, alb_mips, const uint8_t *, nrm_mips)
{
	if (tile >= (MOB_ATLAS_GRID * MOB_ATLAS_GRID) || !alb_mips || !nrm_mips)
		return -1;
	if (!s_mg.inited)
		nd_mob_gl_init(ND_MOB_GL_FLAG_ASYNC_ATLAS);
	if (!s_mg.gl_buffers_ready && mg_ensure_gl() != 0)
		return -1;
	if (s_mg.atlas_ready)
		return 0;

	if (!s_mg.staging_atlas_tex || !s_mg.staging_norm_tex) {
		if (!s_mg.staging_atlas_tex)
			s_mg.staging_atlas_tex = glCreateTexture();
		if (!s_mg.staging_norm_tex)
			s_mg.staging_norm_tex = glCreateTexture();
		if (!s_mg.staging_atlas_tex || !s_mg.staging_norm_tex)
			return -1;

		GLuint texs[2] = { s_mg.staging_atlas_tex, s_mg.staging_norm_tex };
		for (int t = 0; t < 2; t++) {
			glActiveTexture(GL_TEXTURE0 + (t == 0 ? ND_MOB_GL_ATLAS_TEX_UNIT : ND_MOB_GL_NORM_TEX_UNIT));
			glBindTexture(GL_TEXTURE_2D, texs[t]);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
			uint32_t mw = MOB_ATLAS_SIZE, mh = MOB_ATLAS_SIZE;
			for (GLint lvl = 0; mw >= 1u && mh >= 1u; lvl++) {
				glTexImage2D(GL_TEXTURE_2D, lvl, GL_RGBA,
				             (GLsizei)mw, (GLsizei)mh,
				             0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
				if (mw == 1u && mh == 1u) break;
				mw >>= 1u;
				mh >>= 1u;
			}
		}
	}

	uint32_t gx = tile % MOB_ATLAS_GRID;
	uint32_t gy = tile / MOB_ATLAS_GRID;
	glPixelStorei(GL_UNPACK_ALIGNMENT, 4);

	size_t off = 0u;
	uint32_t tdim = MOB_ATLAS_TILE_PX;
	for (GLint lvl = 0; lvl < (GLint)MOB_ATLAS_TILE_MIP_LEVELS; lvl++) {
		glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_ATLAS_TEX_UNIT);
		glBindTexture(GL_TEXTURE_2D, s_mg.staging_atlas_tex);
		glTexSubImage2D(GL_TEXTURE_2D, lvl,
		                (GLint)(gx * tdim), (GLint)(gy * tdim),
		                (GLsizei)tdim, (GLsizei)tdim,
		                GL_RGBA, GL_UNSIGNED_BYTE, alb_mips + off);

		glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_NORM_TEX_UNIT);
		glBindTexture(GL_TEXTURE_2D, s_mg.staging_norm_tex);
		glTexSubImage2D(GL_TEXTURE_2D, lvl,
		                (GLint)(gx * tdim), (GLint)(gy * tdim),
		                (GLsizei)tdim, (GLsizei)tdim,
		                GL_RGBA, GL_UNSIGNED_BYTE, nrm_mips + off);

		if (lvl == MOB_ATLAS_TILE_MIP_LEVELS - 1) {
			memcpy(&s_mg.atlas_l9_alb[tile * 4u], alb_mips + off, 4u);
			memcpy(&s_mg.atlas_l9_nrm[tile * 4u], nrm_mips + off, 4u);
		}
		off += (size_t)tdim * (size_t)tdim * 4u;
		tdim >>= 1u;
	}

	s_mg.atlas_tile_mask |= (uint16_t)(1u << tile);

	if (s_mg.atlas_tile_mask == 0xFFFFu) {
		uint8_t l10_alb[2u * 2u * 4u];
		uint8_t l11_alb[1u * 1u * 4u];
		uint8_t l10_nrm[2u * 2u * 4u];
		uint8_t l11_nrm[1u * 1u * 4u];
		mob_atlas_downsample_albedo(s_mg.atlas_l9_alb, 4u, 4u, l10_alb);
		mob_atlas_downsample_albedo(l10_alb, 2u, 2u, l11_alb);
		mob_atlas_downsample_norm(s_mg.atlas_l9_nrm, 4u, 4u, l10_nrm);
		mob_atlas_downsample_norm(l10_nrm, 2u, 2u, l11_nrm);

		glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_ATLAS_TEX_UNIT);
		glBindTexture(GL_TEXTURE_2D, s_mg.staging_atlas_tex);
		glTexSubImage2D(GL_TEXTURE_2D, 10, 0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, l10_alb);
		glTexSubImage2D(GL_TEXTURE_2D, 11, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, l11_alb);

		glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_NORM_TEX_UNIT);
		glBindTexture(GL_TEXTURE_2D, s_mg.staging_norm_tex);
		glTexSubImage2D(GL_TEXTURE_2D, 10, 0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, l10_nrm);
		glTexSubImage2D(GL_TEXTURE_2D, 11, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, l11_nrm);

		if (s_mg.atlas_tex) glDeleteTexture(s_mg.atlas_tex);
		if (s_mg.norm_tex)  glDeleteTexture(s_mg.norm_tex);
		s_mg.atlas_tex = s_mg.staging_atlas_tex;
		s_mg.norm_tex  = s_mg.staging_norm_tex;
		s_mg.staging_atlas_tex = 0;
		s_mg.staging_norm_tex  = 0;
		s_mg.atlas_ready = 1u;

		glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_ATLAS_TEX_UNIT);
		glBindTexture(GL_TEXTURE_2D, s_mg.atlas_tex);
		glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_NORM_TEX_UNIT);
		glBindTexture(GL_TEXTURE_2D, s_mg.norm_tex);
		glActiveTexture(GL_TEXTURE0);
		return 1;
	}

	/* Re-bind placeholder active textures so draws remain valid until swap */
	glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_ATLAS_TEX_UNIT);
	glBindTexture(GL_TEXTURE_2D, s_mg.atlas_tex);
	glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_NORM_TEX_UNIT);
	glBindTexture(GL_TEXTURE_2D, s_mg.norm_tex);
	glActiveTexture(GL_TEXTURE0);
	return 0;
}

XY_IMPL(int, nd_mob_gl_sync, const nd_mob_actor_in_t *, actors, unsigned, count, float, dt)
{
	if (!s_mg.inited)
		nd_mob_gl_init(0);

	if (dt < 0.0f) dt = 0.0f;
	if (dt > 0.12f) dt = 0.12f;

	s_mg.frame_seq++;
	s_mg.active_actors = 0;
	s_mg.draw_calls_shadow = 0;
	s_mg.draw_calls_color = 0;
	if (s_mg.batches && s_mg.species_cap > 0)
		memset(s_mg.batches, 0, (size_t)s_mg.species_cap * sizeof(*s_mg.batches));

	if (!actors || count == 0)
		return 0;

	uint32_t n = (count > ND_MOB_GL_MAX_ACTORS) ? ND_MOB_GL_MAX_ACTORS : count;

	int sp_ids[ND_MOB_GL_MAX_ACTORS];
	for (uint32_t i = 0; i < n; i++) {
		int is_prev = (actors[i].flags & ND_MOB_ACT_CUSTOM_PREVIEW) ? 1 : 0;
		sp_ids[i] = mg_get_or_build_species(&actors[i].dna, &actors[i].state, is_prev);
	}

	if (s_mg.sp_counts && s_mg.species_count > 0)
		memset(s_mg.sp_counts, 0, (size_t)s_mg.species_count * sizeof(*s_mg.sp_counts));

	for (uint32_t i = 0; i < n; i++) {
		int sp = sp_ids[i];
		if (sp >= 0 && (uint32_t)sp < s_mg.species_count)
			s_mg.sp_counts[sp]++;
	}

	uint32_t cursor = 0;
	for (uint32_t s = 0; s < s_mg.species_count; s++) {
		s_mg.batches[s].first_inst = cursor;
		s_mg.batches[s].inst_count = 0;
		cursor += s_mg.sp_counts[s];
	}

	mob_pose3d_t pose;
	for (uint32_t i = 0; i < n; i++) {
		int sp = sp_ids[i];
		if (sp < 0 || (uint32_t)sp >= s_mg.species_count)
			continue;

		const nd_mob_actor_in_t *in = &actors[i];
		const mob_species_entry_t *se = &s_mg.species[sp];
		uint32_t slot = s_mg.batches[sp].first_inst + s_mg.batches[sp].inst_count++;

		mob_anim_params_t ap;
		float yaw = in->yaw_rad;
		mob_actor_track_t *tr = mg_find_or_alloc_track(
			in->ref, in->world_x, in->world_y, in->world_z, in->yaw_rad);
		tr->last_frame = s_mg.frame_seq;
		tr->anim_sec += dt;

		if (in->flags & ND_MOB_ACT_HAS_ANIM_PARAMS) {
			ap = in->anim;
			if (in->flags & ND_MOB_ACT_AIRBORNE) {
				if (ap.hop_z < 0.35f) ap.hop_z = 0.35f;
				if (in->dna.archetype == CREATURE_ARCH_AVIAN && ap.speed_norm < 0.68f)
					ap.speed_norm = 0.68f;
			}
			tr->prev_wx = in->world_x;
			tr->prev_wy = in->world_y;
			tr->prev_wz = in->world_z;
			tr->cur_yaw = yaw;
		} else {
			float dx = in->world_x - tr->prev_wx;
			float dy = in->world_y - tr->prev_wy;
			float dist = sqrtf(dx * dx + dy * dy);
			tr->prev_wx = in->world_x;
			tr->prev_wy = in->world_y;
			tr->prev_wz = in->world_z;

			float inst_speed = (dt > 1e-4f) ? (dist / (dt * fmaxf(8.0f, in->scale_wu_per_m))) : 0.0f;
			float tgt_speed = mob_clampf(inst_speed * 0.25f, 0.0f, 1.0f);
			float blend = 1.0f - expf(-dt * 7.0f);
			tr->speed_norm += (tgt_speed - tr->speed_norm) * blend;

			/* Vertex shader maps local +Y forward to (-sin(yaw), +cos(yaw)) */
			float tgt_yaw = (dist > 0.05f) ? atan2f(-dx, dy) : tr->cur_yaw;
			if (in->dna.archetype == CREATURE_ARCH_PISCINE && tr->speed_norm < 0.15f) {
				/* Gentle figure-8 / ambient heading drift for stationary swimming fish */
				tgt_yaw = in->yaw_rad + sinf(tr->anim_sec * 0.55f + tr->phase_seed) * 0.45f;
			}
			float dyaw = mg_wrap_pi(tgt_yaw - tr->cur_yaw);
			float max_turn = dt * 6.0f;
			float step_yaw = mob_clampf(dyaw, -max_turn, max_turn);
			tr->cur_yaw = mg_wrap_pi(tr->cur_yaw + step_yaw);
			float inst_tr = (dt > 1e-4f) ? mob_clampf(step_yaw / dt, -3.5f, 3.5f) : 0.0f;
			tr->turn_rate += (inst_tr - tr->turn_rate) * blend;
			yaw = tr->cur_yaw;

			float eff_speed = tr->speed_norm;
			if (in->dna.archetype == CREATURE_ARCH_PISCINE) {
				if (eff_speed < 0.28f) eff_speed = 0.28f;
			} else if (in->dna.archetype == CREATURE_ARCH_AVIAN &&
			           (in->flags & ND_MOB_ACT_AIRBORNE)) {
				if (eff_speed < 0.68f) eff_speed = 0.68f;
			}

			if (eff_speed > 0.05f) {
				tr->idle_sec = 0.0f;
				tr->gait_phase += dt * (4.5f + eff_speed * 6.5f);
			} else {
				tr->idle_sec += dt;
			}

			memset(&ap, 0, sizeof(ap));
			ap.gait_phase  = tr->gait_phase + tr->phase_seed;
			ap.speed_norm  = eff_speed;
			ap.turn_rate   = tr->turn_rate;
			ap.idle_sec    = tr->idle_sec;
			ap.anim_sec    = tr->anim_sec + tr->phase_seed;
			ap.in_water    = (in->flags & ND_MOB_ACT_IN_WATER) ? 1u : 0u;
			ap.hop_z       = (in->flags & ND_MOB_ACT_AIRBORNE) ? 1.5f : 0.0f;

			/* Forward (+Y) is (-sin(yaw), +cos(yaw)); Right (+X) is (+cos(yaw), +sin(yaw)) */
			float sy = sinf(yaw), cy = cosf(yaw);
			ap.slope_pitch = mob_clampf(atanf(in->ground_gx * (-sy) + in->ground_gy * cy), -0.45f, 0.45f);
			ap.slope_roll  = mob_clampf(atanf(in->ground_gx * cy    + in->ground_gy * sy), -0.35f, 0.35f);
		}

		float blink_t = 0.0f, breath_t = 0.5f, eye_yaw = 0.0f;
		mg_step_living_motion(tr, dt, ap.speed_norm, ap.turn_rate, ap.hop_vel,
		                      &blink_t, &breath_t, &eye_yaw);
		if (fabsf(ap.cloak_pitch) < 1e-6f) ap.cloak_pitch = tr->cloak_pitch;
		if (fabsf(ap.cloak_roll)  < 1e-6f) ap.cloak_roll  = tr->cloak_roll;
		if (fabsf(ap.hair_pitch)  < 1e-6f) ap.hair_pitch  = tr->hair_pitch;
		if (fabsf(ap.hair_roll)   < 1e-6f) ap.hair_roll   = tr->hair_roll;
		if (fabsf(ap.breath_t)    < 1e-6f) ap.breath_t    = breath_t;
		if (in->dna.archetype == CREATURE_ARCH_BIPED) {
			ap.weapon_r = in->dna.arch.biped.weapon_r;
			ap.weapon_l = in->dna.arch.biped.weapon_l;
		}
		if (in->ik_active) {
			ap.ik_active = 1u;
			for (int fi = 0; fi < 4; fi++)
				ap.foot_dz[fi] = in->foot_dz[fi];
		}

		mob_eval_pose(in->dna.archetype, &se->skel, &ap, &pose);

		/* Copy active row-major 3x4 bone matrices + 4 unpacked palette colors into slot's RGBA32F row */
		float *dst_row = &s_mg.bone_cpu[slot * ND_MOB_GL_ROW_FLOATS];
		uint32_t bc = (pose.count <= MOB_MAX_BONES) ? (uint32_t)pose.count : MOB_MAX_BONES;
		if (bc > 0u)
			memcpy(dst_row, pose.m, bc * 12u * sizeof(float));
		float *pal_dst = &dst_row[MOB_MAX_BONES * 12u];
		for (uint32_t pc = 0; pc < ND_MOB_GL_PAL_TEXELS; pc++) {
			float pr, pg, pb, pa;
			mob_rgba_u32(in->dna.palette[pc], &pr, &pg, &pb, &pa);
			pal_dst[pc * 4u + 0u] = pr;
			pal_dst[pc * 4u + 1u] = pg;
			pal_dst[pc * 4u + 2u] = pb;
			pal_dst[pc * 4u + 3u] = 0.0f;
		}
		/* pal0.a=blink_t, pal1.a=breath_t, pal2.a=eye_yaw, pal3.a=var_seed */
		pal_dst[0u * 4u + 3u] = blink_t;
		pal_dst[1u * 4u + 3u] = breath_t;
		pal_dst[2u * 4u + 3u] = eye_yaw;
		pal_dst[3u * 4u + 3u] = (float)((in->ref * 2654435761u) & 0xFFFFu) * (1.0f / 65536.0f);

		s_mg.actor_refs[slot]        = in->ref;
		s_mg.actor_bone_counts[slot] = (uint8_t)bc;

		float scale = (in->scale_wu_per_m > 0.01f) ? in->scale_wu_per_m : 45.0f;
		float alpha = (in->alpha > 0.0f) ? mob_clampf(in->alpha, 0.0f, 1.0f) : 1.0f;
		float eff_coat = in->dna.coat_density * (in->state.coat_state ? 0.25f : 1.0f);
		float actor_age = mob_clampf(in->state.age, 0.0f, 1.0f);

		nd_mob_gl_inst_t *inst = &s_mg.inst_buf[slot];
		inst->rel_pos_scale[0] = in->rel_x;
		inst->rel_pos_scale[1] = in->rel_y;
		inst->rel_pos_scale[2] = in->rel_z;
		inst->rel_pos_scale[3] = scale;

		inst->world_pos_yaw[0] = in->world_x;
		inst->world_pos_yaw[1] = in->world_y;
		inst->world_pos_yaw[2] = in->world_z;
		inst->world_pos_yaw[3] = yaw;

		inst->bone_meta[0]     = (float)slot;
		inst->bone_meta[1]     = eff_coat;
		inst->bone_meta[2]     = (in->flags & ND_MOB_ACT_OWNER_GLOW) ? 1.0f : 0.0f;
		inst->bone_meta[3]     = alpha;

		inst->tint_water[0]    = 1.0f;
		inst->tint_water[1]    = 1.0f;
		inst->tint_water[2]    = 1.0f;
		inst->tint_water[3]    = actor_age;

		s_mg.active_actors++;
	}

	s_mg.inst_gpu_dirty = 1u;
	return (int)s_mg.active_actors;
}

XY_IMPL(int, nd_mob_gl_draw_shadow, const nd_mob_shadow_pass_t *, pass)
{
	if (!pass || s_mg.active_actors == 0)
		return 0;
	if (mg_ensure_gl() != 0)
		return -1;
	if (!s_mg.shadow_pipe.prog)
		return 0;
	mg_upload_dirty_gpu();

	glDisable(GL_CULL_FACE);
	glUseProgram(s_mg.shadow_pipe.prog);

	glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_BONE_TEX_UNIT);
	glBindTexture(GL_TEXTURE_2D, s_mg.bone_tex);
	if (s_mg.shadow_pipe.uBoneTex >= 0)
		glUniform1i(s_mg.shadow_pipe.uBoneTex, (GLint)ND_MOB_GL_BONE_TEX_UNIT);

	glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_ATLAS_TEX_UNIT);
	glBindTexture(GL_TEXTURE_2D, s_mg.atlas_tex);
	if (s_mg.shadow_pipe.uAtlasTex >= 0)
		glUniform1i(s_mg.shadow_pipe.uAtlasTex, (GLint)ND_MOB_GL_ATLAS_TEX_UNIT);

	if (s_mg.shadow_pipe.uLightVP >= 0)
		glUniformMatrix4fv(s_mg.shadow_pipe.uLightVP, 1, GL_FALSE, pass->light_vp);
	if (s_mg.shadow_pipe.uShadowOrigin >= 0)
		glUniform3fv(s_mg.shadow_pipe.uShadowOrigin, 1, pass->shadow_origin);
	if (s_mg.shadow_pipe.uSeaLevel >= 0)
		glUniform1f(s_mg.shadow_pipe.uSeaLevel, pass->sea_level);

	if (s_mg.vao) {
		glBindVertexArray(s_mg.vao);
	} else {
		mg_setup_vao_attribs(0);
	}

	uint32_t draws = 0;
	for (uint32_t s = 0; s < s_mg.species_count; s++) {
		uint32_t icnt = s_mg.batches[s].inst_count;
		if (icnt == 0) continue;
		const mob_species_entry_t *se = &s_mg.species[s];
		if (se->idx_count == 0) continue;

		mg_bind_instance_base((size_t)s_mg.batches[s].first_inst * sizeof(nd_mob_gl_inst_t));
		glDrawElementsInstanced(GL_TRIANGLES, (GLsizei)se->idx_count, GL_UNSIGNED_INT,
		                        (size_t)se->first_idx * sizeof(uint32_t), (GLsizei)icnt);
		draws++;
	}

	if (s_mg.vao) {
		glBindVertexArray(0);
	} else {
		for (GLuint a = 0; a < 11u; a++) {
			if (a >= 5u && a <= 8u) glVertexAttribDivisor(a, 0);
			glDisableVertexAttribArray(a);
		}
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
	}
	glActiveTexture(GL_TEXTURE0);
	glUseProgram(0);

	s_mg.draw_calls_shadow += draws;
	return (int)draws;
}

XY_IMPL(int, nd_mob_gl_draw_color, const nd_mob_frame_t *, frame)
{
	if (!frame || s_mg.active_actors == 0)
		return 0;
	if (mg_ensure_gl() != 0)
		return -1;
	if (!s_mg.color_pipe.prog)
		return 0;
	mg_upload_dirty_gpu();

	glDisable(GL_CULL_FACE);
	glUseProgram(s_mg.color_pipe.prog);

	glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_BONE_TEX_UNIT);
	glBindTexture(GL_TEXTURE_2D, s_mg.bone_tex);
	if (s_mg.color_pipe.uBoneTex >= 0)
		glUniform1i(s_mg.color_pipe.uBoneTex, (GLint)ND_MOB_GL_BONE_TEX_UNIT);

	glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_ATLAS_TEX_UNIT);
	glBindTexture(GL_TEXTURE_2D, s_mg.atlas_tex);
	if (s_mg.color_pipe.uAtlasTex >= 0)
		glUniform1i(s_mg.color_pipe.uAtlasTex, (GLint)ND_MOB_GL_ATLAS_TEX_UNIT);

	glActiveTexture(GL_TEXTURE0 + ND_MOB_GL_NORM_TEX_UNIT);
	glBindTexture(GL_TEXTURE_2D, s_mg.norm_tex);
	if (s_mg.color_pipe.uNormTex >= 0)
		glUniform1i(s_mg.color_pipe.uNormTex, (GLint)ND_MOB_GL_NORM_TEX_UNIT);

	if (s_mg.color_pipe.uMVP >= 0)
		glUniformMatrix4fv(s_mg.color_pipe.uMVP, 1, GL_FALSE, frame->mvp);
	if (s_mg.color_pipe.uCamPos >= 0)
		glUniform3fv(s_mg.color_pipe.uCamPos, 1, frame->cam_pos);
	if (s_mg.color_pipe.uSunDir >= 0)
		glUniform3fv(s_mg.color_pipe.uSunDir, 1, frame->sun_dir);
	if (s_mg.color_pipe.uEast >= 0)
		glUniform3fv(s_mg.color_pipe.uEast, 1, frame->east);
	if (s_mg.color_pipe.uSouth >= 0)
		glUniform3fv(s_mg.color_pipe.uSouth, 1, frame->south);
	if (s_mg.color_pipe.uUp >= 0)
		glUniform3fv(s_mg.color_pipe.uUp, 1, frame->up);
	if (s_mg.color_pipe.uShadowTex >= 0)
		glUniform1i(s_mg.color_pipe.uShadowTex, (GLint)frame->shadow_tex_unit);
	if (s_mg.color_pipe.uShadowVP >= 0)
		glUniformMatrix4fv(s_mg.color_pipe.uShadowVP, 1, GL_FALSE, frame->shadow_vp);
	if (s_mg.color_pipe.uShadowOrigin >= 0)
		glUniform3fv(s_mg.color_pipe.uShadowOrigin, 1, frame->shadow_origin);
	if (s_mg.color_pipe.uShadowActive >= 0)
		glUniform1f(s_mg.color_pipe.uShadowActive, frame->shadow_active ? 1.0f : 0.0f);
	if (s_mg.color_pipe.uSkyCol >= 0)
		glUniform3fv(s_mg.color_pipe.uSkyCol, 1, frame->sky_col);
	if (s_mg.color_pipe.uOwnerLight >= 0)
		glUniform4f(s_mg.color_pipe.uOwnerLight,
		            frame->owner_light[0], frame->owner_light[1],
		            frame->owner_light[2], frame->owner_light[3]);
	if (s_mg.color_pipe.uFogStart >= 0)
		glUniform1f(s_mg.color_pipe.uFogStart, frame->fog_start);
	if (s_mg.color_pipe.uFogEnd >= 0)
		glUniform1f(s_mg.color_pipe.uFogEnd, frame->fog_end);
	if (s_mg.color_pipe.uSeaLevel >= 0)
		glUniform1f(s_mg.color_pipe.uSeaLevel, frame->sea_level);
	if (s_mg.color_pipe.uAtmoIntensity >= 0)
		glUniform1f(s_mg.color_pipe.uAtmoIntensity, frame->atmo_intensity);

	if (s_mg.vao) {
		glBindVertexArray(s_mg.vao);
	} else {
		mg_setup_vao_attribs(0);
	}

	uint32_t draws = 0;
	uint8_t any_cutout = 0u;
	uint8_t any_fur = 0u;
	if (s_mg.color_pipe.uCutoutPass >= 0)
		glUniform1f(s_mg.color_pipe.uCutoutPass, 0.0f);
	for (uint32_t s = 0; s < s_mg.species_count; s++) {
		uint32_t icnt = s_mg.batches[s].inst_count;
		if (icnt == 0) continue;
		const mob_species_entry_t *se = &s_mg.species[s];
		if (se->idx_count == 0) continue;
		if (se->has_cutout) any_cutout = 1u;
		if (se->fur_idx_count > 0u) any_fur = 1u;

		mg_bind_instance_base((size_t)s_mg.batches[s].first_inst * sizeof(nd_mob_gl_inst_t));
		glDrawElementsInstanced(GL_TRIANGLES, (GLsizei)se->idx_count, GL_UNSIGNED_INT,
		                        (size_t)se->first_idx * sizeof(uint32_t), (GLsizei)icnt);
		draws++;
	}

	if (any_cutout && s_mg.color_pipe.uCutoutPass >= 0) {
		glUniform1f(s_mg.color_pipe.uCutoutPass, 1.0f);
		glDepthMask(GL_FALSE);
		glEnable(GL_BLEND);
		glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
		for (uint32_t s = 0; s < s_mg.species_count; s++) {
			uint32_t icnt = s_mg.batches[s].inst_count;
			if (icnt == 0) continue;
			const mob_species_entry_t *se = &s_mg.species[s];
			if (!se->has_cutout || se->idx_count == 0) continue;

			mg_bind_instance_base((size_t)s_mg.batches[s].first_inst * sizeof(nd_mob_gl_inst_t));
			glDrawElementsInstanced(GL_TRIANGLES, (GLsizei)se->idx_count, GL_UNSIGNED_INT,
			                        (size_t)se->first_idx * sizeof(uint32_t), (GLsizei)icnt);
			draws++;
		}
		glDisable(GL_BLEND);
		glDepthMask(GL_TRUE);
	}

	if (any_fur && s_mg.fur_pipe.prog) {
		glUseProgram(s_mg.fur_pipe.prog);
		if (s_mg.fur_pipe.uBoneTex >= 0)
			glUniform1i(s_mg.fur_pipe.uBoneTex, (GLint)ND_MOB_GL_BONE_TEX_UNIT);
		if (s_mg.fur_pipe.uMVP >= 0)
			glUniformMatrix4fv(s_mg.fur_pipe.uMVP, 1, GL_FALSE, frame->mvp);
		if (s_mg.fur_pipe.uCamPos >= 0)
			glUniform3fv(s_mg.fur_pipe.uCamPos, 1, frame->cam_pos);
		if (s_mg.fur_pipe.uSunDir >= 0)
			glUniform3fv(s_mg.fur_pipe.uSunDir, 1, frame->sun_dir);
		if (s_mg.fur_pipe.uEast >= 0)
			glUniform3fv(s_mg.fur_pipe.uEast, 1, frame->east);
		if (s_mg.fur_pipe.uSouth >= 0)
			glUniform3fv(s_mg.fur_pipe.uSouth, 1, frame->south);
		if (s_mg.fur_pipe.uUp >= 0)
			glUniform3fv(s_mg.fur_pipe.uUp, 1, frame->up);
		if (s_mg.fur_pipe.uSkyCol >= 0)
			glUniform3fv(s_mg.fur_pipe.uSkyCol, 1, frame->sky_col);
		if (s_mg.fur_pipe.uFogStart >= 0)
			glUniform1f(s_mg.fur_pipe.uFogStart, frame->fog_start);
		if (s_mg.fur_pipe.uFogEnd >= 0)
			glUniform1f(s_mg.fur_pipe.uFogEnd, frame->fog_end);
		if (s_mg.fur_pipe.uSeaLevel >= 0)
			glUniform1f(s_mg.fur_pipe.uSeaLevel, frame->sea_level);
		if (s_mg.fur_pipe.uAtmoIntensity >= 0)
			glUniform1f(s_mg.fur_pipe.uAtmoIntensity, frame->atmo_intensity);

		glDepthMask(GL_FALSE);
		glStencilMask(0x00);
		glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_FALSE);
		glEnable(GL_BLEND);
		glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
		const int n_shells = 8;
		for (int sh = 0; sh < n_shells; sh++) {
			float frac = (float)(sh + 1) / (float)n_shells;
			if (s_mg.fur_pipe.uShellFrac >= 0)
				glUniform1f(s_mg.fur_pipe.uShellFrac, frac);
			for (uint32_t s = 0; s < s_mg.species_count; s++) {
				uint32_t icnt = s_mg.batches[s].inst_count;
				if (icnt == 0) continue;
				const mob_species_entry_t *se = &s_mg.species[s];
				if (se->fur_idx_count == 0u) continue;
				mg_bind_instance_base((size_t)s_mg.batches[s].first_inst * sizeof(nd_mob_gl_inst_t));
				glDrawElementsInstanced(GL_TRIANGLES, (GLsizei)se->fur_idx_count, GL_UNSIGNED_INT,
				                        (size_t)se->fur_first_idx * sizeof(uint32_t), (GLsizei)icnt);
				draws++;
			}
		}
		glDisable(GL_BLEND);
		glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
		glDepthMask(GL_TRUE);
	}

	if (s_mg.vao) {
		glBindVertexArray(0);
	} else {
		for (GLuint a = 0; a < 11u; a++) {
			if (a >= 5u && a <= 8u) glVertexAttribDivisor(a, 0);
			glDisableVertexAttribArray(a);
		}
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
	}
	glActiveTexture(GL_TEXTURE0);
	glUseProgram(0);

	s_mg.draw_calls_color += draws;
	return (int)draws;
}

XY_IMPL(int, nd_mob_gl_get_stats, nd_mob_gl_stats_t *, out)
{
	if (!out) return -1;
	out->active_actors     = s_mg.active_actors;
	out->cached_species    = s_mg.species_count;
	out->draw_calls_shadow = s_mg.draw_calls_shadow;
	out->draw_calls_color  = s_mg.draw_calls_color;
	out->total_verts       = s_mg.cpu_vert_count;
	out->total_indices     = s_mg.cpu_idx_count;
	out->gl_ready          = s_mg.gl_ready;
	return 0;
}

XY_IMPL(int, nd_mob_gl_get_bone_matrix, uint64_t, ref, uint8_t, bone_idx, float *, out_m34)
{
	if (!out_m34 || bone_idx >= MOB_MAX_BONES)
		return -1;
	for (uint32_t slot = 0; slot < s_mg.active_actors; slot++) {
		if (s_mg.actor_refs[slot] == ref) {
			if (bone_idx >= s_mg.actor_bone_counts[slot])
				return -1;
			const float *src = &s_mg.bone_cpu[slot * ND_MOB_GL_ROW_FLOATS + (uint32_t)bone_idx * 12u];
			memcpy(out_m34, src, 12u * sizeof(float));
			return 0;
		}
	}
	return -1;
}

/* =========================================================================
 * Module Registration (Dynamic .so OR Statically-Hosted xy_load_mem / WASM)
 * ========================================================================= */

#ifdef ND_MOB_GL_STANDALONE_MOD

XY_MODULE_API void
xy_install(void)
{
	nd_mob_gl_init(0);
}

#endif

#if !defined(__wasm__) && !defined(ND_MOB_GL_STANDALONE_MOD)

static struct xy_ctx s_mg_xy_ctx;

static int
mg_mem_entry(const xy_mem_reg_t *reg)
{
	if (!reg || !reg->bind_ctx || !reg->bind_hook)
		return XY_ERR_INVALID;
	int r = reg->bind_ctx(&s_mg_xy_ctx, XY_CTX_ABI_DESC);
	if (r != XY_OK)
		return r;
	r |= reg->bind_hook("nd_mob_gl_init",            &nd_mob_gl_init_adapter,            (void *)(uintptr_t)&nd_mob_gl_init);
	r |= reg->bind_hook("nd_mob_gl_shutdown",        &nd_mob_gl_shutdown_adapter,        (void *)(uintptr_t)&nd_mob_gl_shutdown);
	r |= reg->bind_hook("nd_mob_gl_reset_context",   &nd_mob_gl_reset_context_adapter,   (void *)(uintptr_t)&nd_mob_gl_reset_context);
	r |= reg->bind_hook("nd_mob_gl_sync",            &nd_mob_gl_sync_adapter,            (void *)(uintptr_t)&nd_mob_gl_sync);
	r |= reg->bind_hook("nd_mob_gl_draw_shadow",     &nd_mob_gl_draw_shadow_adapter,     (void *)(uintptr_t)&nd_mob_gl_draw_shadow);
	r |= reg->bind_hook("nd_mob_gl_draw_color",      &nd_mob_gl_draw_color_adapter,      (void *)(uintptr_t)&nd_mob_gl_draw_color);
	r |= reg->bind_hook("nd_mob_gl_get_stats",        &nd_mob_gl_get_stats_adapter,        (void *)(uintptr_t)&nd_mob_gl_get_stats);
	r |= reg->bind_hook("nd_mob_gl_get_bone_matrix",  &nd_mob_gl_get_bone_matrix_adapter,  (void *)(uintptr_t)&nd_mob_gl_get_bone_matrix);
	r |= reg->bind_hook("nd_mob_gl_upload_atlas_tile", &nd_mob_gl_upload_atlas_tile_adapter, (void *)(uintptr_t)&nd_mob_gl_upload_atlas_tile);
	return r;
}

int
nd_mob_gl_register_mem(void)
{
	static int s_registered = 0;
	if (s_registered)
		return XY_OK;
	xy_mem_mod_t desc = {
		.name    = "nd/mob-gl",
		.addr_lo = NULL,
		.addr_hi = NULL,
		.entry   = mg_mem_entry,
		.release = NULL,
		.ud      = NULL,
	};
	int rc = xy_load_mem(&desc);
	if (rc == XY_OK)
		s_registered = 1;
	return rc;
}

#else

int
nd_mob_gl_register_mem(void)
{
	return 0;
}

#endif
