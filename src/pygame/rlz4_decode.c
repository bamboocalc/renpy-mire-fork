/* RLZ4 loading for renpy.pygame.image. The format is described in rlz4_decode.h. */

#include "rlz4_decode.h"

#include <limits.h>
#include <string.h>

#include "lz4/lz4.h"

#define RLZ4_HEADER_SIZE 16

static Uint32 read_le32(const Uint8 *p) {
    return (Uint32) p[0] | (Uint32) p[1] << 8 | (Uint32) p[2] << 16 | (Uint32) p[3] << 24;
}

int Pygame_SDL3_LoadRLZ4_Ex_IO(
    SDL_IOStream *src,
    int allow_rg8,
    int *opaque,
    SDL_Surface **surface_out,
    Uint8 **rg8_pixels_out,
    int *rg8_w_out,
    int *rg8_h_out) {
    size_t size;
    Uint8 *data;
    Uint8 *pixels;
    Uint32 width, height;
    unsigned channels;
    int length;
    SDL_Surface *surface;

    if (surface_out) {
        *surface_out = NULL;
    }
    if (rg8_pixels_out) {
        *rg8_pixels_out = NULL;
    }
    if (rg8_w_out) {
        *rg8_w_out = 0;
    }
    if (rg8_h_out) {
        *rg8_h_out = 0;
    }

    data = (Uint8 *) SDL_LoadFile_IO(src, &size, false);
    if (!data) {
        return -1;
    }

    width = size >= RLZ4_HEADER_SIZE ? read_le32(data + 4) : 0;
    height = size >= RLZ4_HEADER_SIZE ? read_le32(data + 8) : 0;
    channels = size >= RLZ4_HEADER_SIZE ? data[12] : 0;

    /* LZ4 sizes are ints, so the decoded RGBA pixels must fit in INT_MAX bytes. */
    if (size < RLZ4_HEADER_SIZE || size - RLZ4_HEADER_SIZE > INT_MAX || memcmp(data, "RLZ4", 4) != 0
            || width == 0 || height == 0 || (channels != 2 && channels != 3 && channels != 4)
            || (Uint64) width * height > INT_MAX / 4) {
        SDL_free(data);
        SDL_SetError("Couldn't parse RLZ4 image");
        return -1;
    }

    if (channels == 2) {
        int rg_length = (int) (width * height * 2);
        if (allow_rg8 && rg8_pixels_out && rg8_w_out && rg8_h_out) {
            pixels = (Uint8 *) SDL_malloc((size_t) rg_length);
            if (!pixels) {
                SDL_free(data);
                return -1;
            }
            if (LZ4_decompress_safe((const char *) data + RLZ4_HEADER_SIZE, (char *) pixels,
                    (int) (size - RLZ4_HEADER_SIZE), rg_length) != rg_length) {
                SDL_free(data);
                SDL_free(pixels);
                SDL_SetError("Couldn't decode RLZ4 image");
                return -1;
            }
            SDL_free(data);
            *rg8_pixels_out = pixels;
            *rg8_w_out = (int) width;
            *rg8_h_out = (int) height;
            if (opaque != NULL) {
                *opaque = 1;
            }
            return 0;
        }

        length = (int) (width * height * 4);
        pixels = (Uint8 *) SDL_malloc((size_t) length);
        if (!pixels) {
            SDL_free(data);
            return -1;
        }
        /* Decompress into the upper half and expand front-to-back in-place (safe for all count >= 1). */
        if (LZ4_decompress_safe((const char *) data + RLZ4_HEADER_SIZE, (char *) (pixels + rg_length),
                (int) (size - RLZ4_HEADER_SIZE), rg_length) != rg_length) {
            SDL_free(data);
            SDL_free(pixels);
            SDL_SetError("Couldn't decode RLZ4 image");
            return -1;
        }
        SDL_free(data);

        {
            size_t count = (size_t) width * (size_t) height;
            const Uint8 *src_p = pixels + rg_length;
            Uint8 *dst_p = pixels;
            size_t i;
            for (i = 0; i < count; i++) {
                Uint8 r = src_p[0];
                Uint8 g = src_p[1];
                dst_p[0] = r;
                dst_p[1] = g;
                dst_p[2] = 0;
                dst_p[3] = 255;
                src_p += 2;
                dst_p += 4;
            }
        }

        surface = SDL_CreateSurfaceFrom((int) width, (int) height, SDL_PIXELFORMAT_RGBA32, pixels, (int) width * 4);
        if (!surface) {
            SDL_free(pixels);
            return -1;
        }
        if (opaque != NULL) {
            *opaque = 1;
        }
        surface->flags &= ~SDL_SURFACE_PREALLOCATED;
        if (surface_out) {
            *surface_out = surface;
        }
        return 0;
    }

    length = (int) (width * height * 4);
    pixels = (Uint8 *) SDL_malloc((size_t) length);
    if (!pixels) {
        SDL_free(data);
        return -1;
    }

    if (LZ4_decompress_safe((const char *) data + RLZ4_HEADER_SIZE, (char *) pixels,
            (int) (size - RLZ4_HEADER_SIZE), length) != length) {
        SDL_free(data);
        SDL_free(pixels);
        SDL_SetError("Couldn't decode RLZ4 image");
        return -1;
    }

    SDL_free(data);

    surface = SDL_CreateSurfaceFrom((int) width, (int) height, SDL_PIXELFORMAT_RGBA32, pixels, (int) width * 4);
    if (!surface) {
        SDL_free(pixels);
        return -1;
    }

    if (opaque != NULL) {
        *opaque = channels == 3;
    }

    /* SDL frees the pixels with the surface, as for QOI. */
    surface->flags &= ~SDL_SURFACE_PREALLOCATED;
    if (surface_out) {
        *surface_out = surface;
    }
    return 0;
}

SDL_Surface *Pygame_SDL3_LoadRLZ4_IO(SDL_IOStream *src, int *opaque) {
    SDL_Surface *surface = NULL;
    if (Pygame_SDL3_LoadRLZ4_Ex_IO(src, 0, opaque, &surface, NULL, NULL, NULL) != 0) {
        return NULL;
    }
    return surface;
}
