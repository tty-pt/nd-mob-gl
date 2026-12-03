all := libnd-mob-gl

LDLIBS-libnd-mob-gl := -lxylem -lm

FOLDER := nd

LDFLAGS-libnd-mob-gl-Darwin += -undefined dynamic_lookup
LDLIBS-libnd-mob-gl-Windows := -lstele
LDFLAGS-libnd-mob-gl-Windows := -Wl,--export-all-symbols

-include ttypt/include.mk

CFLAGS := -DND_MOB_GL_STANDALONE_MOD \
	-I../nd-mob/include \
	-I../liblamina/include \
	-I../libxylem/include \
	-I../libstele/include \
	$(CFLAGS)
