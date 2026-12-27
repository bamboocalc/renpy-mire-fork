#ifndef RLZ4_DECODE_H
#define RLZ4_DECODE_H

#include <SDL3/SDL.h>

/* RLZ4 is lossless pixels in one LZ4 block, faster to decode than QOI. All fields are little-endian:
 *
 *   0  "RLZ4"
 *   4  width (u32)
 *   8  height (u32)
 *  12  channels (u8): 2 for packed RG8 (B=0, A=255), 3 if every RGBA alpha byte is 255, else 4
 *  13  three zero bytes
 *  16  LZ4 block of width * height * 2 RG8 bytes (channels == 2) or width * height * 4 RGBA bytes,
 *      to the end of the file
 */

/* Loads an RLZ4 image as an RGBA32 surface, or returns NULL with the SDL error set.
 * If opaque is non-NULL, sets *opaque to 1 iff the header says every alpha byte is 255. */
SDL_Surface *Pygame_SDL3_LoadRLZ4_IO(SDL_IOStream *src, int *opaque);

/* Loads an RLZ4 image, returning 0 on success or -1 on failure with the SDL error set.
 * When allow_rg8 is non-zero and channels == 2, returns the SDL_malloc-allocated 2 B/px RG8 buffer
 * in *rg8_pixels_out (with *rg8_w_out, *rg8_h_out set) and leaves *surface_out NULL.
 * Otherwise returns an RGBA32 surface in *surface_out (expanding channels == 2 to B=0, A=255). */
int Pygame_SDL3_LoadRLZ4_Ex_IO(
    SDL_IOStream *src,
    int allow_rg8,
    int *opaque,
    SDL_Surface **surface_out,
    Uint8 **rg8_pixels_out,
    int *rg8_w_out,
    int *rg8_h_out);

#endif
