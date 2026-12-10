/* What both backends share: the model list, reading ncnn weights, and the tile layout.
 *
 * Two fixed architectures are hardcoded, and the ncnn .bin is read in export order:
 *   RRDBNet          realesrgan-x4plus, realesrnet-x4plus (23 blocks), realesrgan-x4plus-anime (6 blocks)
 *   SRVGGNetCompact  realesr-animevideov3
 */
#ifndef MODEL_H
#define MODEL_H

#define SCALE 4
#define SRVGG_CONVS 18

typedef struct {
  int outc, inc;
  float *w;       /* [outc][inc][9] */
  float *bias;    /* [outc] */
  float *slope;   /* [outc] PReLU slopes, or NULL */
} Weights;

typedef struct {
  int blocks;     /* RRDB blocks; 0 = SRVGGNetCompact */
  int tile, pad;
  Weights *layers;
  int n;
} Model;

/* tile 0 = the model's default. Dies if the name is unknown or the file is missing or damaged. */
void model_load(Model *m, const char *model_dir, const char *name, int tile);
void model_free(Model *m);

/* Tiles have one fixed window size; edge windows shift inward and get extra context instead of shrinking. */
typedef struct {
  int nw, nh;     /* window size fed to the network */
  int tw, th;     /* core tile size */
} Grid;

Grid model_grid(const Model *m, int w, int h);
/* The window whose core starts at (x0, y0): its offset in the image, and the region of its 4x output to keep
 * (x0, y0, x1, y1 in window output pixels). */
void model_window(const Model *m, const Grid *g, int w, int h, int x0, int y0, int *wx, int *wy, int valid[4]);

#endif
