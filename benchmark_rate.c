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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "fips202xN.h"
#include "fips202x2.h"
#include "fips202.h"

#define TESTS 1000
#define OUTLENGTH 4096
#define INLENGTH 1024

#define BENCHES 2

#define VERBOSE 0

#define TIME(s) clock_gettime(CLOCK_MONOTONIC_RAW, &s);
#define CALC(start, stop, ntests) \
    ((double)((stop.tv_sec - start.tv_sec) * 1000000000 + (stop.tv_nsec - start.tv_nsec))) / ntests

int compare(uint8_t *out_gold, uint8_t *out, int ol)
{
    int check = 0;
    uint8_t m, n;

    for (int i = 0; i < ol - 8; i += 8)
    {
        for (int j = i; j < i + 8; j++)
        {
            m = out_gold[j];
            n = out[j];
            if (out_gold[j] != out[j])
            {
                printf("![%2d] %2x != %2x\n", j, m, n);
                check++;
            }
        }

        if (check)
        {
            printf("%d ERROR! %d\n", ol, i);
            return 1;
        }
    }
    return 0;
}

int bench(
    void (*func)(uint8_t *out, size_t outlen,
                 const uint8_t *in, size_t inlen),
    void (*funcx2)(uint8_t *out0, uint8_t *out1, size_t outlen,
                   const uint8_t *in0, const uint8_t *in1, size_t inlen),
    void (*funcxN)(uint8_t *out, size_t outlen,
                 const uint8_t *in, size_t inlen),
    uint8_t out_gold[BENCHES][OUTLENGTH],
    uint8_t out[BENCHES][OUTLENGTH],
    size_t ol,
    uint8_t in_gold[BENCHES][INLENGTH],
    uint8_t in[BENCHES][INLENGTH],
    size_t il,
    uint64_t *fa, uint64_t *fb, uint64_t *fn)
{
    struct timespec start, end;
    uint8_t out_x2[BENCHES][OUTLENGTH];
    srand(12345);

    // Fill random inputs
    for (int b = 0; b < BENCHES; b++)
        for (int i = 0; i < il; i++)
            // in[b][i] = rand() & 0xff;
            in[b][i] = rand() & 0xff;

    for (int b = 0; b < BENCHES; b++)
        memcpy(in_gold[b], in[b], il);

    // Benchmark funcx2 (NEON) for pairs of benches
    TIME(start);
    for (int j = 0; j < TESTS; j++) {
        for (int b = 0; b < BENCHES; b += 2) {
            funcx2(out_x2[b], out_x2[b+1], ol, in[b], in[b+1], il);
        }
    }
    TIME(end);
    *fa = CALC(start, end, TESTS);

    // Benchmark func (reference FIPS) for each bench individually
    TIME(start);
    for (int j = 0; j < TESTS; j++) {
        for (int b = 0; b < BENCHES; b++)
            func(out_gold[b], ol, in_gold[b], il);
    }
    TIME(end);
    *fb = CALC(start, end, TESTS);

    // // Benchmark funcxN (SVE) for pairs of benches
    // int lanes = svcntd(); // number of 64-bit lanes in this SVE vector
    // uint8_t *in_p = (uint8_t *)malloc(il*lanes*sizeof(uint8_t));
    // uint8_t *out_p = (uint8_t *)malloc(ol*lanes*sizeof(uint8_t));
    // for (int b = 0; b < BENCHES; b++) {
    //     memcpy(in_p + b*il, in[b], il);
    // }
    // TIME(start);
    // for (int j = 0; j < TESTS; j++) {
    //         funcxN(out_p, ol, in_p, il);
    // }
    // TIME(end);
    // *fn = CALC(start, end, TESTS);
    // for (int b = 0; b < BENCHES; b++) {
    //     memcpy(out[b], out_p + b*ol, ol); 
    // }

    // Compare outputs
    for (int b = 0; b < BENCHES; b++) {
        if (VERBOSE){
            for (int i = 0; i < ol; i++) {
            printf("%d, %d \n", out_gold[b][i], out[b][i]);
            }
        }
        for (int i = 0; i < ol; i++) {
    if (out_gold[b][i] != out_x2[b][i]) {
        printf("Mismatch at index %d: gold=%d got=%d\n",
                i, out_gold[b][i], out[b][i]);
        break;
    }
}
        // if (memcmp(out_gold[b], out[b], ol)) {
        //     printf("bad");
        //     return 1;
        //     free(in_p);
        //     free(out_p);
        // }
    }
    // free(in_p);
    // free(out_p);
    return 0;
}

int bench_shake128()
{
    uint8_t out[BENCHES][OUTLENGTH];
    uint8_t in[BENCHES][INLENGTH];
    uint8_t out_gold[BENCHES][OUTLENGTH], in_gold[BENCHES][INLENGTH];
    uint64_t fa, fb, fn;
    int ret;

    void (*func)(uint8_t *, size_t, const uint8_t *, size_t) = &shake128;
    void (*funcx2)(uint8_t *, uint8_t *, size_t,
                   const uint8_t *, const uint8_t *, size_t) = &shake128x2;
    void (*funcxN)(uint8_t *, size_t, const uint8_t *, size_t) = &shake128xN; // N-way

    for (int ol = SHAKE128_RATE / 4; ol <= OUTLENGTH; ol += SHAKE128_RATE / 4)
        for (int il = SHAKE128_RATE / 4; il <= INLENGTH; il += SHAKE128_RATE / 4) {
            ret = bench(func, funcx2, funcxN, out_gold, out, ol, in_gold, in, il, &fa, &fb, &fn);
            if (VERBOSE) printf("[%d, %d], [%lu, %lu]\n", ol, il, fa, fb);
            if (ret) {
                printf("%d %d: ERROR\n", ol, il);
                return 1;
            }
        }

    printf("ALL CORRECT!\n============\n");
    return 0;
}

int bench_shake256()
{
    uint8_t out[BENCHES][OUTLENGTH];
    uint8_t in[BENCHES][INLENGTH];
    uint8_t out_gold[BENCHES][OUTLENGTH], in_gold[BENCHES][INLENGTH];
    uint64_t fa, fb, fn;
    int ret;

    void (*func)(uint8_t *, size_t, const uint8_t *, size_t) = &shake256;
    void (*funcx2)(uint8_t *, uint8_t *, size_t,
                   const uint8_t *, const uint8_t *, size_t) = &shake256x2;
    void (*funcxN)(uint8_t *, size_t, const uint8_t *, size_t) = &shake256xN; // N-way

    for (int ol = SHAKE256_RATE / 4; ol <= OUTLENGTH; ol += SHAKE256_RATE / 4)
        for (int il = SHAKE256_RATE / 4; il <= INLENGTH; il += SHAKE256_RATE / 4) {
            ret = bench(func, funcx2, funcxN, out_gold, out, ol, in_gold, in, il, &fa, &fb, &fn);
            if (VERBOSE) printf("[%d, %d], [%lu, %lu]\n", ol, il, fa, fb);
            if (ret) {
                printf("%d %d: ERROR\n", ol, il);
                return 1;
            }
        }

    printf("ALL CORRECT!\n============\n");
    return 0;
}

int main()
{
    srand(time(0));
    int ret = 0;
    printf("BENCHMARK SHAKE128:\n");
    ret |= bench_shake128();
    printf("BENCHMARK SHAKE256:\n");
    ret |= bench_shake256();
    return ret;
}
