#ifndef QOI_DECODE_H
#define QOI_DECODE_H

#include <SDL3/SDL.h>

/* Loads a QOI image as an RGBA32 surface, or returns NULL with the SDL error set. */
SDL_Surface *Pygame_SDL3_LoadQOI_IO(SDL_IOStream *src);

/* Decodes QOI data into width * height * 4 bytes at pixels, after the caller has validated the header. */
void Pygame_SDL3_DecodeQOI(const Uint8 *bytes, size_t size, Uint8 *pixels, size_t length);

#endif
