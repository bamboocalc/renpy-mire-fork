/* QOI loading for renpy.pygame.image. The output matches qoi_decode(data, size, desc, 4) from qoi.h
 * (Dominic Szablewski, MIT), the decoder SDL_image uses, for every input, including malformed ones. */

#include "qoi_decode.h"

#include <limits.h>
#include <string.h>

typedef union {
    Uint8 c[4];
    Uint32 v;
} QOIPixel;

#define QOI_HASH(p) (((p).c[0] * 3 + (p).c[1] * 5 + (p).c[2] * 7 + (p).c[3] * 11) & 63)
#define QOI_HEADER_SIZE 14
#define QOI_PADDING_SIZE 8
#define QOI_PIXELS_MAX 400000000u

int Pygame_SDL3_DecodeQOI(const Uint8 *bytes, size_t size, Uint8 *pixels, size_t length) {
    QOIPixel index[64];
    QOIPixel px;
    Uint8 alpha_and = 255;
    Uint8 *out = pixels;
    Uint8 *end = pixels + length;
    const Uint8 *p = bytes + QOI_HEADER_SIZE;
    const Uint8 *chunks_end = bytes + size - QOI_PADDING_SIZE;

    memset(index, 0, sizeof(index));
    px.c[0] = 0;
    px.c[1] = 0;
    px.c[2] = 0;
    px.c[3] = 255;

    while (out < end) {
        unsigned b1;

        if (p >= chunks_end) {
            /* qoi.h repeats the last pixel once the chunks run out. */
            alpha_and &= px.c[3];
            for (; out < end; out += 4) {
                memcpy(out, &px, 4);
            }
            break;
        }

        b1 = *p++;

        if (b1 < 0x40) {
            px = index[b1];
        } else if (b1 < 0x80) {
            px.c[0] += ((b1 >> 4) & 0x03) - 2;
            px.c[1] += ((b1 >> 2) & 0x03) - 2;
            px.c[2] += (b1 & 0x03) - 2;
        } else if (b1 < 0xc0) {
            unsigned b2 = *p++;
            int vg = (int) (b1 & 0x3f) - 32;
            px.c[0] += vg - 8 + ((b2 >> 4) & 0x0f);
            px.c[1] += vg;
            px.c[2] += vg - 8 + (b2 & 0x0f);
        } else if (b1 < 0xfe) {
            /* A run fills its pixels at once; qoi.h also stores the repeated pixel in the index. */
            size_t n = (b1 & 0x3f) + 1;
            size_t left = (size_t) (end - out) / 4;
            Uint32 v = px.v;
            Uint32 *o = (Uint32 *) out;
            size_t i;

            index[QOI_HASH(px)] = px;
            alpha_and &= px.c[3];

            if (n > left) {
                n = left;
            }

            for (i = 0; i < n; i++) {
                o[i] = v;
            }

            out += n * 4;
            continue;
        } else if (b1 == 0xfe) {
            px.c[0] = p[0];
            px.c[1] = p[1];
            px.c[2] = p[2];
            p += 3;
        } else {
            px.c[0] = p[0];
            px.c[1] = p[1];
            px.c[2] = p[2];
            px.c[3] = p[3];
            p += 4;
        }

        index[QOI_HASH(px)] = px;
        alpha_and &= px.c[3];
        memcpy(out, &px, 4);
        out += 4;
    }

    return alpha_and == 255;
}

SDL_Surface *Pygame_SDL3_LoadQOI_IO(SDL_IOStream *src, int *opaque) {
    size_t size;
    Uint8 *data;
    Uint8 *pixels;
    unsigned width, height, channels, colorspace;
    size_t length;
    int is_opaque;
    SDL_Surface *surface;

    data = (Uint8 *) SDL_LoadFile_IO(src, &size, false);
    if (!data) {
        return NULL;
    }

    if (size > INT_MAX) {
        SDL_free(data);
        SDL_SetError("QOI image is too big.");
        return NULL;
    }

    if (size < QOI_HEADER_SIZE + QOI_PADDING_SIZE || memcmp(data, "qoif", 4) != 0) {
        SDL_free(data);
        SDL_SetError("Couldn't parse QOI image");
        return NULL;
    }

    width = (unsigned) data[4] << 24 | (unsigned) data[5] << 16 | (unsigned) data[6] << 8 | data[7];
    height = (unsigned) data[8] << 24 | (unsigned) data[9] << 16 | (unsigned) data[10] << 8 | data[11];
    channels = data[12];
    colorspace = data[13];

    if (width == 0 || height == 0 || channels < 3 || channels > 4 || colorspace > 1 || height >= QOI_PIXELS_MAX / width) {
        SDL_free(data);
        SDL_SetError("Couldn't parse QOI image");
        return NULL;
    }

    length = (size_t) width * height * 4;
    pixels = (Uint8 *) SDL_malloc(length);
    if (!pixels) {
        SDL_free(data);
        return NULL;
    }

    is_opaque = Pygame_SDL3_DecodeQOI(data, size, pixels, length);
    SDL_free(data);

    surface = SDL_CreateSurfaceFrom((int) width, (int) height, SDL_PIXELFORMAT_RGBA32, pixels, (int) (width * 4));
    if (!surface) {
        SDL_free(pixels);
        return NULL;
    }

    if (opaque != NULL) {
        *opaque = is_opaque;
    }

    /* SDL frees the pixels with the surface, as it does for SDL_image's QOI surfaces. */
    surface->flags &= ~SDL_SURFACE_PREALLOCATED;
    return surface;
}
