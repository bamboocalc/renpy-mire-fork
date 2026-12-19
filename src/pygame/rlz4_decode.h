#ifndef RLZ4_DECODE_H
#define RLZ4_DECODE_H

#include <SDL3/SDL.h>

/* RLZ4 is lossless RGBA pixels in one LZ4 block, faster to decode than QOI. All fields are little-endian:
 *
 *   0  "RLZ4"
 *   4  width (u32)
 *   8  height (u32)
 *  12  channels (u8): 3 if every alpha byte is 255, else 4
 *  13  three zero bytes
 *  16  LZ4 block of width * height * 4 RGBA bytes, to the end of the file
 */

/* Loads an RLZ4 image as an RGBA32 surface, or returns NULL with the SDL error set.
 * If opaque is non-NULL, sets *opaque to 1 iff the header says every alpha byte is 255. */
SDL_Surface *Pygame_SDL3_LoadRLZ4_IO(SDL_IOStream *src, int *opaque);

#endif
