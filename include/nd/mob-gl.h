/* mob-gl.h — Caller XY hook declarations for external/nd-mob-gl.
 *
 * Callers include <nd/mob-gl.h> and invoke hooks like normal C functions.
 * Implementer (libnd-mob-gl.c) MUST NOT include this file.
 */

#ifndef ND_MOB_GL_H
#define ND_MOB_GL_H

#include <nd/mob-gl-types.h>
#include <ttypt/xy.h>

XY_DECL(int, nd_mob_gl_init, int, flags);
XY_DECL(int, nd_mob_gl_shutdown, int, flags);
XY_DECL(int, nd_mob_gl_reset_context, int, flags);
XY_DECL(int, nd_mob_gl_sync, const nd_mob_actor_in_t *, actors, unsigned, count, float, dt);
XY_DECL(int, nd_mob_gl_draw_shadow, const nd_mob_shadow_pass_t *, pass);
XY_DECL(int, nd_mob_gl_draw_color, const nd_mob_frame_t *, frame);
XY_DECL(int, nd_mob_gl_get_stats, nd_mob_gl_stats_t *, out);
XY_DECL(int, nd_mob_gl_get_bone_matrix, uint64_t, ref, uint8_t, bone_idx, float *, out_m34);
XY_DECL(int, nd_mob_gl_upload_atlas_tile, uint32_t, tile, const uint8_t *, alb_mips, const uint8_t *, nrm_mips);

#endif /* ND_MOB_GL_H */
