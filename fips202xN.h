/*=============================================================================
 * Copyright (c) 2020 by Cryptographic Engineering Research Group (CERG)
 * ECE Department, George Mason University
 * Fairfax, VA, U.S.A.
 * Author: Duc Tri Nguyen
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
=============================================================================*/
#ifndef FIPS202XN_H
#define FIPS202XN_H

#include <stddef.h>
#include <arm_sve.h>

#define SHAKE128_RATE 168
#define SHAKE256_RATE 136
#define SHA3_256_RATE 136
#define SHA3_512_RATE 72

typedef svuint64_t v64xN;

typedef struct {
  v64xN *s;
} keccakxN_state;

void KeccakF1600_StatePermutexN(v64xN *state);

void shake128xN_absorb(keccakxN_state *state,
                       const uint8_t *in,
                       size_t inlen);

void shake128xN_squeezeblocks(uint8_t *out,
                              size_t nblocks,
                              keccakxN_state *state);

void shake256xN_absorb(keccakxN_state *state,
                       const uint8_t *in,
                       size_t inlen);

void shake256xN_squeezeblocks(uint8_t *out,
                              size_t nblocks,
                              keccakxN_state *state);

void shake128xN(uint8_t *out,
                size_t outlen,
                const uint8_t *in,
                size_t inlen);

void shake256xN(uint8_t *out,
                size_t outlen,
                const uint8_t *in,
                size_t inlen);

void sha3_256xN(uint8_t *h,
                const uint8_t *in,
                size_t inlen);

void sha3_512xN(uint8_t* h,
                const uint8_t *in,
                size_t inlen);

#endif
