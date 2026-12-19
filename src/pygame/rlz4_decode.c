/* RLZ4 loading for renpy.pygame.image. The format is described in rlz4_decode.h. */

#include "rlz4_decode.h"

#include <limits.h>
#include <string.h>

#include "lz4/lz4.h"

#define RLZ4_HEADER_SIZE 16

static Uint32 read_le32(const Uint8 *p) {
    return (Uint32) p[0] | (Uint32) p[1] << 8 | (Uint32) p[2] << 16 | (Uint32) p[3] << 24;
}

SDL_Surface *Pygame_SDL3_LoadRLZ4_IO(SDL_IOStream *src, int *opaque) {
    size_t size;
    Uint8 *data;
    Uint8 *pixels;
    Uint32 width, height;
    unsigned channels;
    int length;
    SDL_Surface *surface;

    data = (Uint8 *) SDL_LoadFile_IO(src, &size, false);
    if (!data) {
        return NULL;
    }

    width = size >= RLZ4_HEADER_SIZE ? read_le32(data + 4) : 0;
    height = size >= RLZ4_HEADER_SIZE ? read_le32(data + 8) : 0;
    channels = size >= RLZ4_HEADER_SIZE ? data[12] : 0;

    /* LZ4 sizes are ints, so the decoded pixels must fit in INT_MAX bytes. */
    if (size < RLZ4_HEADER_SIZE || size - RLZ4_HEADER_SIZE > INT_MAX || memcmp(data, "RLZ4", 4) != 0
            || width == 0 || height == 0 || (channels != 3 && channels != 4)
            || (Uint64) width * height > INT_MAX / 4) {
        SDL_free(data);
        SDL_SetError("Couldn't parse RLZ4 image");
        return NULL;
    }

    length = (int) (width * height * 4);
    pixels = (Uint8 *) SDL_malloc(length);
    if (!pixels) {
        SDL_free(data);
        return NULL;
    }

    if (LZ4_decompress_safe((const char *) data + RLZ4_HEADER_SIZE, (char *) pixels,
            (int) (size - RLZ4_HEADER_SIZE), length) != length) {
        SDL_free(data);
        SDL_free(pixels);
        SDL_SetError("Couldn't decode RLZ4 image");
        return NULL;
    }

    SDL_free(data);

    surface = SDL_CreateSurfaceFrom((int) width, (int) height, SDL_PIXELFORMAT_RGBA32, pixels, (int) width * 4);
    if (!surface) {
        SDL_free(pixels);
        return NULL;
    }

    if (opaque != NULL) {
        *opaque = channels == 3;
    }

    /* SDL frees the pixels with the surface, as for QOI. */
    surface->flags &= ~SDL_SURFACE_PREALLOCATED;
    return surface;
}
