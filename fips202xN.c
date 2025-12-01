/* fips202xN.c
 *
 * SVE2 N-way implementation (uses all 64-bit lanes) alongside the original NEON x2
 * implementation.
 * https://arm-software.github.io/acle/main/acle.html#list-of-sve-intrinsics
 * https://developer.arm.com/architectures/instruction-sets/intrinsics
 */

#include <stdio.h>
#include <arm_sve.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include "fips202xN.h"

#define NROUNDS 24
#define SHA3 1

#ifndef MEM
#define MEM 1
#endif

/* ---------------------------------------------------------------------------
 * Utility helpers for SVE rotations and logical ops
 * All operations use the full predicate for 64-bit lanes: svptrue_b64()
 * -------------------------------------------------------------------------*/
// Bitwise-XOR: c = a ^ b
#define VXOR(pg, c, a, b) c = sveor_u64_z(pg, a, b);

#define pack(a, b, c, d, pg, ptr, vector_bytes) \
  svst1_u64(pg, (uint64_t *)(ptr), a);              \
  svst1_u64(pg, (uint64_t *)(ptr + vector_bytes), b);              \
  svst1_u64(pg, (uint64_t *)(ptr + 2*vector_bytes), c);              \
  svst1_u64(pg, (uint64_t *)(ptr + 3*vector_bytes), d);              \

#define unpack(a, b, c, d, pg, ptr, vector_bytes) \
  a = svld1_u64(pg, (uint64_t *)(ptr));               \
  b = svld1_u64(pg, (uint64_t *)(ptr + vector_bytes));             \
  c = svld1_u64(pg, (uint64_t *)(ptr + 2*vector_bytes));                \
  d = svld1_u64(pg, (uint64_t *)(ptr + 3*vector_bytes)); 



// Xor chain: out = a ^ b ^ c ^ d ^ e
#define vXOR5(out, a, b, c, d, e) \
  out = sveor3_u64(a, b, c);      \
  out = sveor3_u64(out, d, e);

// Rotate left by 1 bit, then XOR: a ^ ROL(b)
#define vRXOR(c, a, b) c = svrax1_u64(a, b);

// XOR then Rotate by n bit: c = ROL(a^b, n)
#define vXORR(c, a, b, n) c = svxar_n_u64(a, b, n);

// Xor Not And: out = a ^ ( (~b) & c)
#define vXNA(out, a, b, c) out = svbcax_u64(a, c, b);


/* Keccak round constants */
static const uint64_t neon_KeccakF_RoundConstants[NROUNDS] = {
    (uint64_t)0x0000000000000001ULL,
    (uint64_t)0x0000000000008082ULL,
    (uint64_t)0x800000000000808aULL,
    (uint64_t)0x8000000080008000ULL,
    (uint64_t)0x000000000000808bULL,
    (uint64_t)0x0000000080000001ULL,
    (uint64_t)0x8000000080008081ULL,
    (uint64_t)0x8000000000008009ULL,
    (uint64_t)0x000000000000008aULL,
    (uint64_t)0x0000000000000088ULL,
    (uint64_t)0x0000000080008009ULL,
    (uint64_t)0x000000008000000aULL,
    (uint64_t)0x000000008000808bULL,
    (uint64_t)0x800000000000008bULL,
    (uint64_t)0x8000000000008089ULL,
    (uint64_t)0x8000000000008003ULL,
    (uint64_t)0x8000000000008002ULL,
    (uint64_t)0x8000000000000080ULL,
    (uint64_t)0x000000000000800aULL,
    (uint64_t)0x800000008000000aULL,
    (uint64_t)0x8000000080008081ULL,
    (uint64_t)0x8000000000008080ULL,
    (uint64_t)0x0000000080000001ULL,
    (uint64_t)0x8000000080008008ULL};


/*************************************************
 * Name:        KeccakF1600_StatePermutexN
 *
 * Description: The Keccak F1600 Permutation
 *   N-way Keccak-f1600 permutation using SVE vectors.
 *   - state: 25 vectors (svuint64_t), each vector's lanes hold independent instances.
 *   - Operates on all 64-bit lanes available at runtime (svptrue_b64()).
 *
 * Arguments:   - v64xN state: pointer to input/output Keccak state
 **************************************************/
void KeccakF1600_StatePermutexN(v64xN *state)
{

    v64xN Aba, Abe, Abi, Abo, Abu;
    v64xN Aga, Age, Agi, Ago, Agu;
    v64xN Aka, Ake, Aki, Ako, Aku;
    v64xN Ama, Ame, Ami, Amo, Amu;
    v64xN Asa, Ase, Asi, Aso, Asu;
    v64xN BCa, BCe, BCi, BCo, BCu; // tmp
    v64xN Da, De, Di, Do, Du;      // D
    v64xN Eba, Ebe, Ebi, Ebo, Ebu;
    v64xN Ega, Ege, Egi, Ego, Egu;
    v64xN Eka, Eke, Eki, Eko, Eku;
    v64xN Ema, Eme, Emi, Emo, Emu;
    v64xN Esa, Ese, Esi, Eso, Esu;
    
    svbool_t pg = svptrue_b64(); /* enable all 64-bit lanes */

    size_t vector_bytes = svcntb(); // bytes per vector

    unsigned char* byte_ptr = (unsigned char*)state;
    
    unpack(Aba, Abe, Abi, Abo, pg, byte_ptr + 0 * vector_bytes, vector_bytes);

    unpack(Abu, Aga, Age, Agi, pg, byte_ptr + 4 * vector_bytes, vector_bytes);

    unpack(Ago, Agu, Aka, Ake, pg, byte_ptr + 8 * vector_bytes, vector_bytes);

    unpack(Aki, Ako, Aku, Ama, pg, byte_ptr + 12 * vector_bytes, vector_bytes);

    unpack(Ame, Ami, Amo, Amu, pg, byte_ptr + 16 * vector_bytes, vector_bytes);

    unpack(Asa, Ase, Asi, Aso, pg, byte_ptr + 20 * vector_bytes, vector_bytes);

    Asu = svld1_u64(pg, (uint64_t *)(byte_ptr + 24 * vector_bytes));

  for (int round = 0; round < NROUNDS; round += 2)
  {
    //    prepareTheta
    vXOR5(BCa, Aba, Aga, Aka, Ama, Asa);
    vXOR5(BCe, Abe, Age, Ake, Ame, Ase);
    vXOR5(BCi, Abi, Agi, Aki, Ami, Asi);
    vXOR5(BCo, Abo, Ago, Ako, Amo, Aso);
    vXOR5(BCu, Abu, Agu, Aku, Amu, Asu);

    vRXOR(Da, BCu, BCe);
    vRXOR(De, BCa, BCi);
    vRXOR(Di, BCe, BCo);
    vRXOR(Do, BCi, BCu);
    vRXOR(Du, BCo, BCa);

    VXOR(pg, Aba, Aba, Da);
    vXORR(BCe, Age, De, 20);
    vXORR(BCi, Aki, Di, 21);
    vXORR(BCo, Amo, Do, 43);
    vXORR(BCu, Asu, Du, 50);

    vXNA(Eba, Aba, BCe, BCi);
    VXOR(pg, Eba, Eba, svdup_n_u64_z(pg, neon_KeccakF_RoundConstants[round]));
    vXNA(Ebe, BCe, BCi, BCo);
    vXNA(Ebi, BCi, BCo, BCu);
    vXNA(Ebo, BCo, BCu, Aba);
    vXNA(Ebu, BCu, Aba, BCe);

    vXORR(BCa, Abo, Do, 36);
    vXORR(BCe, Agu, Du, 44);
    vXORR(BCi, Aka, Da, 61);
    vXORR(BCo, Ame, De, 19);
    vXORR(BCu, Asi, Di, 3);

    vXNA(Ega, BCa, BCe, BCi);
    vXNA(Ege, BCe, BCi, BCo);
    vXNA(Egi, BCi, BCo, BCu);
    vXNA(Ego, BCo, BCu, BCa);
    vXNA(Egu, BCu, BCa, BCe);

    vXORR(BCa, Abe, De, 63);
    vXORR(BCe, Agi, Di, 58);
    vXORR(BCi, Ako, Do, 39);
    vXORR(BCo, Amu, Du, 56);
    vXORR(BCu, Asa, Da, 46);

    vXNA(Eka, BCa, BCe, BCi);
    vXNA(Eke, BCe, BCi, BCo);
    vXNA(Eki, BCi, BCo, BCu);
    vXNA(Eko, BCo, BCu, BCa);
    vXNA(Eku, BCu, BCa, BCe);

    vXORR(BCa, Abu, Du, 37);
    vXORR(BCe, Aga, Da, 28);
    vXORR(BCi, Ake, De, 54);
    vXORR(BCo, Ami, Di, 49);
    vXORR(BCu, Aso, Do, 8);

    vXNA(Ema, BCa, BCe, BCi);
    vXNA(Eme, BCe, BCi, BCo);
    vXNA(Emi, BCi, BCo, BCu);
    vXNA(Emo, BCo, BCu, BCa);
    vXNA(Emu, BCu, BCa, BCe);

    vXORR(BCa, Abi, Di, 2);
    vXORR(BCe, Ago, Do, 9);
    vXORR(BCi, Aku, Du, 25);
    vXORR(BCo, Ama, Da, 23);
    vXORR(BCu, Ase, De, 62);

    vXNA(Esa, BCa, BCe, BCi);
    vXNA(Ese, BCe, BCi, BCo);
    vXNA(Esi, BCi, BCo, BCu);
    vXNA(Eso, BCo, BCu, BCa);
    vXNA(Esu, BCu, BCa, BCe);

    // Next Round

    //    prepareTheta
    vXOR5(BCa, Eba, Ega, Eka, Ema, Esa);
    vXOR5(BCe, Ebe, Ege, Eke, Eme, Ese);
    vXOR5(BCi, Ebi, Egi, Eki, Emi, Esi);
    vXOR5(BCo, Ebo, Ego, Eko, Emo, Eso);
    vXOR5(BCu, Ebu, Egu, Eku, Emu, Esu);

    // thetaRhoPiChiIotaPrepareTheta(round+1, E, A)
    vRXOR(Da, BCu, BCe);
    vRXOR(De, BCa, BCi);
    vRXOR(Di, BCe, BCo);
    vRXOR(Do, BCi, BCu);
    vRXOR(Du, BCo, BCa);

    VXOR(pg, Eba, Eba, Da);
    vXORR(BCe, Ege, De, 20);
    vXORR(BCi, Eki, Di, 21);
    vXORR(BCo, Emo, Do, 43);
    vXORR(BCu, Esu, Du, 50);

    vXNA(Aba, Eba, BCe, BCi);
    VXOR(pg, Aba, Aba, svdup_n_u64_z(pg, neon_KeccakF_RoundConstants[round + 1]));
    vXNA(Abe, BCe, BCi, BCo);
    vXNA(Abi, BCi, BCo, BCu);
    vXNA(Abo, BCo, BCu, Eba);
    vXNA(Abu, BCu, Eba, BCe);

    vXORR(BCa, Ebo, Do, 36);
    vXORR(BCe, Egu, Du, 44);
    vXORR(BCi, Eka, Da, 61);
    vXORR(BCo, Eme, De, 19);
    vXORR(BCu, Esi, Di, 3);

    vXNA(Aga, BCa, BCe, BCi);
    vXNA(Age, BCe, BCi, BCo);
    vXNA(Agi, BCi, BCo, BCu);
    vXNA(Ago, BCo, BCu, BCa);
    vXNA(Agu, BCu, BCa, BCe);

    vXORR(BCa, Ebe, De, 63);
    vXORR(BCe, Egi, Di, 58);
    vXORR(BCi, Eko, Do, 39);
    vXORR(BCo, Emu, Du, 56);
    vXORR(BCu, Esa, Da, 46);

    vXNA(Aka, BCa, BCe, BCi);
    vXNA(Ake, BCe, BCi, BCo);
    vXNA(Aki, BCi, BCo, BCu);
    vXNA(Ako, BCo, BCu, BCa);
    vXNA(Aku, BCu, BCa, BCe);

    vXORR(BCa, Ebu, Du, 37);
    vXORR(BCe, Ega, Da, 28);
    vXORR(BCi, Eke, De, 54);
    vXORR(BCo, Emi, Di, 49);
    vXORR(BCu, Eso, Do, 8);

    vXNA(Ama, BCa, BCe, BCi);
    vXNA(Ame, BCe, BCi, BCo);
    vXNA(Ami, BCi, BCo, BCu);
    vXNA(Amo, BCo, BCu, BCa);
    vXNA(Amu, BCu, BCa, BCe);

    vXORR(BCa, Ebi, Di, 2);
    vXORR(BCe, Ego, Do, 9);
    vXORR(BCi, Eku, Du, 25);
    vXORR(BCo, Ema, Da, 23);
    vXORR(BCu, Ese, De, 62);

    vXNA(Asa, BCa, BCe, BCi);
    vXNA(Ase, BCe, BCi, BCo);
    vXNA(Asi, BCi, BCo, BCu);
    vXNA(Aso, BCo, BCu, BCa);
    vXNA(Asu, BCu, BCa, BCe);
  }

    pack(Aba, Abe, Abi, Abo, pg, byte_ptr + 0 * vector_bytes, vector_bytes);

    pack(Abu, Aga, Age, Agi, pg, byte_ptr + 4 * vector_bytes, vector_bytes);

    pack(Ago, Agu, Aka, Ake, pg, byte_ptr + 8 * vector_bytes, vector_bytes);

    pack(Aki, Ako, Aku, Ama, pg, byte_ptr + 12 * vector_bytes, vector_bytes);

    pack(Ame, Ami, Amo, Amu, pg, byte_ptr + 16 * vector_bytes, vector_bytes);

    pack(Asa, Ase, Asi, Aso, pg, byte_ptr + 20 * vector_bytes, vector_bytes);

    svst1_u64(pg, (uint64_t *)(byte_ptr + 24 * vector_bytes), Asu);
}


/*************************************************
 * Name:        keccakxN_absorb
 *
 * Description: Absorb step of Keccak;
 *              non-incremental, starts by zeroeing the state.
 *
 * Arguments:   - v64xN *s: pointer to (uninitialized) output Keccak state
 *              - unsigned int r: rate in bytes (e.g., 168 for SHAKE128)
 *              - const uint8_t *in0, *in1: pointer to input to be absorbed into s
 *              - size_t mlen: length of input in bytes
 *              - uint8_t p: domain-separation byte for different
 *                           Keccak-derived functions
 * TODO: CHANGED TO *in rather than in0 and in1
 **************************************************/
void keccakxN_absorb(v64xN *s,
                     unsigned int r,
                     const uint8_t *in,
                     size_t inlen,
                     uint8_t p)
{
    size_t i, pos = 0;
    size_t insingle = inlen;


    // Declare SIMD registers
    svuint64_t tmp, mask;
    svuint64_t a, b, a1, b1, a2_0, a2_1, b2_0, b2_1, atmp0, atmp1, btmp0, btmp1;
    // End
    svbool_t pg = svptrue_b64(); /* enable all 64-bit lanes */
    //svcount_t png;

    size_t vector_bytes = svcntb(); // bytes per vector
    int lanes = svcntd(); // number of 64-bit lanes in this SVE vector
    svuint64_t s0, s1, s2, s3;
    uint64_t in_vals[2];

    unsigned char* byte_ptr = (unsigned char*)s;
    // load with 0s
    for (i = 0; i < 25; i += 1)
      {
      s0 = svld1_u64(pg, (uint64_t *)(byte_ptr + i * vector_bytes));
      s0 = svdup_u64(0);
      svst1_u64(pg, (uint64_t *)(byte_ptr + i * vector_bytes), s0);
      }
    // Load in0[i] to register, then in1[i] to register, exchange them
    //  Process full-rate blocks
    while (inlen >= r)
    {
        for (i = 0; i < r / 8 - 1; i += 4)
        {

        unpack(a2_0, a2_1, b2_0, b2_1, pg, (uint64_t *)&in[pos], vector_bytes);

        // BD = zip1(AB and CD) Interleave elements from low halves of two inputs       
        atmp0 = svzip1_u64(a2_0, b2_0);
        atmp1 = svzip1_u64(a2_1, b2_1);
        // AC = zip2(AB and CD) Interleave elements from upper halves of two inputs
        btmp0 = svzip2_u64(a2_0, b2_0);
        btmp1 = svzip2_u64(a2_1, b2_1);

        unpack(s0, s1, s2, s3, pg, byte_ptr + i * vector_bytes, vector_bytes);


        VXOR(pg, s0, s0, atmp0);
        VXOR(pg, s1, s1, btmp0);
        VXOR(pg, s2, s2, atmp1);
        VXOR(pg, s3, s3, btmp1);

        pack(s0, s1, s2, s3, pg, byte_ptr + i * vector_bytes, vector_bytes);

        pos += 8 * 2 * 2;
        }
        // Last iteration
        i = r / 8 - 1;
        a = svld1_u64(pg, (uint64_t *)&in[pos]);
        b = svld1_u64(pg, (uint64_t *)&in[pos + insingle]);
        tmp = svsplice_u64(pg, a, b);
        // VXOR(pg, s[i], s[i], tmp);
        s0 = svld1_u64(pg, (uint64_t *)(byte_ptr + i * vector_bytes));
        VXOR(pg, s0, s0, tmp);
        svst1_u64(pg, (uint64_t *)(byte_ptr + i * vector_bytes), s0);
        pos += 8;

        KeccakF1600_StatePermutexN(s);
        inlen -= r;
    }

    i = 0;
    // Process full 16-byte chunks (which correspond to two lanes combined: 8 bytes from in0 + 8 from in1)
    while (inlen >= 16)
    {
        a1 = svld1_u64(pg, (uint64_t *)&in[pos]);
        b1 = svld1_u64(pg, (uint64_t *)&in[pos + insingle]);
        // BD = zip1(AB and CD) Interleave elements from low halves of two inputs 
        atmp1 = svzip1_u64(a1, b1);
        // AC = zip2(AB and CD) Interleave elements from upper halves of two inputs
        btmp1 = svzip2_u64(a1, b1);


        s0 = svld1_u64(pg, (uint64_t *)(byte_ptr + i * vector_bytes));
        s1 = svld1_u64(pg, (uint64_t *)(byte_ptr + i * vector_bytes + vector_bytes));

        VXOR(pg, s0, s0, atmp1);
        VXOR(pg, s1, s1, btmp1);

        svst1_u64(pg, (uint64_t *)(byte_ptr + i * vector_bytes), s0);
        svst1_u64(pg, (uint64_t *)(byte_ptr + i * vector_bytes + vector_bytes), s1);

        i += 2;
        pos += 8 * 2;
        inlen -= 8 * 2;
    }
    // If there are >=8 leftover bytes, fill one lane
    if (inlen >= 8)
    {
        in_vals[0] = *(uint64_t *)&in[pos];
        in_vals[1] =  *(uint64_t *)&in[pos + insingle];
        tmp = svld1_u64(pg, in_vals);

        s0 = svld1_u64(pg, (uint64_t *)(byte_ptr + i * vector_bytes));
        // VXOR(pg, s[i], s[i], tmp);
        VXOR(pg, s0, s0, tmp );
        svst1_u64(pg, (uint64_t *)(byte_ptr + i * vector_bytes), tmp);

        i++;
        pos += 8;
        inlen -= 8;
    }
    s0 = svld1_u64(pg, (uint64_t *)(byte_ptr + i * vector_bytes));
    // unused bytes in the last 64-bit lane for processing 7 <= bytes <= 1
    if (inlen)
    {
        in_vals[0] = *(uint64_t *)&in[pos];
        in_vals[1] =  *(uint64_t *)&in[pos + insingle];
        tmp = svld1_u64(pg, in_vals);
        // mask off the unused bytes in the low 64-bit lane
        mask = svdup_n_u64_z(pg, (1ULL << (8 * inlen)) - 1);
        tmp = svand_u64_z(pg, tmp, mask);
        // VXOR(pg, s[i], s[i], tmp);
        VXOR(pg, s0, s0, tmp);
    }

    // t[i] = p;
    // Inject domain-separation byte(p) into next unused byte
    tmp = svdup_n_u64_z(pg, (uint64_t)p << (8 * inlen));
    VXOR(pg, s0, s0, tmp);
    svst1_u64(pg, (uint64_t *)(byte_ptr + i * vector_bytes), s0);

    // t[r-1] |= 128;
    // Set final padding bit (|128) in the last byte of the rate block
    mask = svdup_n_u64_z(pg, 1ULL << 63);
    s0 = svld1_u64(pg, (uint64_t *)(byte_ptr + (r / 8 - 1) * vector_bytes));
    VXOR(pg, s0, s0, mask);
    svst1_u64(pg, (uint64_t *)(byte_ptr + (r / 8 - 1)* vector_bytes), s0);
    }

    void svuint64_to_uint8(svuint64_t vec, svbool_t pg, uint8_t *out, uint64_t *tmp , size_t lanes)
    {
    // Store vector lanes into tmp array
    svst1(pg, tmp, vec);

    // Copy each 64-bit lane into 8 bytes in output
    for (size_t l = 0; l < lanes; l++) {
        memcpy(out + l * 8, &tmp[l], 8);
    }

    }

    /*************************************************
    * Name:        keccakxN_squeezeblocks
    *
    * Description: Squeeze step of Keccak. Squeezes full blocks of r bytes each.
    *              Modifies the state. Can be called multiple times to keep
    *              squeezing, i.e., is incremental.
    *
    * Arguments:   - uint8_t *out, *out1: pointer to output blocks
    *              - size_t nblocks: number of blocks to be squeezed (written to h)
    *              - unsigned int r: rate in bytes (e.g., 168 for SHAKE128)
    *              - svuint64_t *s: pointer to input/output Keccak state
    **************************************************/
    void keccakxN_squeezeblocks(uint8_t *out,
                                size_t nblocks,
                                unsigned int r,
                                v64xN *s)
    {
    unsigned int i;
    int outsingle = nblocks * sizeof(uint8_t);
    
    svuint64_t s0, s1, s2, s3, a2_0, a2_1, b2_0, b2_1;

    svbool_t pg = svptrue_b64(); /* enable all 64-bit lanes */

    
    size_t vector_bytes = svcntb(); // bytes per vector
    int lanes = svcntd(); // number of 64-bit lanes in this SVE vector
    uint64_t *tmp = (uint64_t *)malloc(lanes * sizeof(uint64_t));

    unsigned char* byte_ptr = (unsigned char*)s;

    while (nblocks > 0)
    {
        KeccakF1600_StatePermutexN(s);

        for (i = 0; i < r / 8 - 1; i += 4)
        {
        unpack(s0, s1, s2, s3, pg, (byte_ptr + i * vector_bytes), vector_bytes);
        
        a2_0 = svtrn1_u64(s0, s1);
        b2_0 = svtrn2_u64(s0, s1);
        a2_1 = svtrn1_u64(s2, s3);
        b2_1 = svtrn2_u64(s2, s3);


        svuint64_to_uint8(a2_0, pg, out, tmp , lanes);
        svuint64_to_uint8(a2_1, pg, out+lanes*8, tmp , lanes);
        svuint64_to_uint8(b2_0, pg, out+lanes*16, tmp , lanes);
        svuint64_to_uint8(b2_1, pg, out+lanes*24, tmp , lanes);


        out += lanes*32;
        }

        i = r / 8 - 1;
        // Load vector from s
        s0 = svld1(pg, (uint64_t *)(byte_ptr + i * vector_bytes));       

        // First half predicate
        svbool_t pg_low = svwhilelt_b64(0, (int)(lanes/2));
        svbool_t pg_high = svwhilelt_b64((int)(lanes/2)+1, lanes);

        // Store low and high halves
        svst1(pg_low, (uint64_t *)out, s0);            // stores first half lanes
        svst1(pg_high, (uint64_t *)(out + outsingle), s0);           // stores next half lanes

        // Increment pointers
        out += lanes*8;


        --nblocks;
    }
    free(tmp);
}

/*************************************************
 * Name:        shake128xN_absorb
 *
 * Description: Absorb step of the SHAKE128 XOF.
 *              non-incremental, starts by zeroeing the state.
 *
 * Arguments:   - keccakxN_state *state: pointer to (uninitialized) output
 *                                     Keccak state
 *              - const uint8_t *in0, *in1: pointer to input to be absorbed into s
 *              - size_t inlen: length of input in bytes
 **************************************************/
void shake128xN_absorb(keccakxN_state *state,
                       const uint8_t *in,
                       size_t inlen)
{
  keccakxN_absorb(state->s, SHAKE128_RATE, in, inlen, 0x1F);
}

/*************************************************
 * Name:        shake128xN_squeezeblocks
 *
 * Description: Squeeze step of SHAKE128 XOF. Squeezes full blocks of
 *              SHAKE128_RATE bytes each. Modifies the state. Can be called
 *              multiple times to keep squeezing, i.e., is incremental.
 *
 * Arguments:   - uint8_t *out0, *out1: pointer to output blocks
 *              - size_t nblocks:  number of blocks to be squeezed
 *                                 (written to output)
 *              - keccakxN_state *s: pointer to input/output Keccak state
 **************************************************/
void shake128xN_squeezeblocks(uint8_t *out,
                              size_t nblocks,
                              keccakxN_state *state)
{
  keccakxN_squeezeblocks(out, nblocks, SHAKE128_RATE, state->s);
}

/*************************************************
 * Name:        shake256xN_absorb
 *
 * Description: Absorb step of the SHAKE256 XOF.
 *              non-incremental, starts by zeroeing the state.
 *
 * Arguments:   - keccakxN_state *s: pointer to (uninitialized) output Keccak state
 *              - const uint8_t *in0, *in1: pointer to input to be absorbed into s
 *              - size_t inlen: length of input in bytes
 **************************************************/
void shake256xN_absorb(keccakxN_state *state,
                       const uint8_t *in,
                       size_t inlen)
{
  keccakxN_absorb(state->s, SHAKE256_RATE, in, inlen, 0x1F);
}

/*************************************************
 * Name:        shake256xN_squeezeblocks
 *
 * Description: Squeeze step of SHAKE256 XOF. Squeezes full blocks of
 *              SHAKE256_RATE bytes each. Modifies the state. Can be called
 *              multiple times to keep squeezing, i.e., is incremental.
 *
 * Arguments:   - uint8_t *out0, *out1: pointer to output blocks
 *              - size_t nblocks: number of blocks to be squeezed
 *                                 (written to output)
 *              - keccakxN_state *s: pointer to input/output Keccak state
 **************************************************/
void shake256xN_squeezeblocks(uint8_t *out,
                              size_t nblocks,
                              keccakxN_state *state)
{
  keccakxN_squeezeblocks(out, nblocks, SHAKE256_RATE, state->s);
}

/*************************************************
 * Name:        shake128xN
 *
 * Description: SHAKE128 XOF with non-incremental API
 *
 * Arguments:   - uint8_t *out0, *out1: pointer to output
 *              - size_t outlen: requested output length in bytes
 *              - const uint8_t *in0, *in1: pointer to input
 *              - size_t inlen: length of input in bytes
 **************************************************/
void shake128xN(uint8_t *out,
                size_t outlen,
                const uint8_t *in,
                size_t inlen)
{
  unsigned int i;
  size_t nblocks = outlen / SHAKE128_RATE;
  uint8_t *t = (uint8_t *)malloc(SHAKE128_RATE * svcntd() * sizeof(uint8_t));
  keccakxN_state state;
  state.s = (v64xN*)malloc(25 * svcntb()); // bytes per vector;

  shake128xN_absorb(&state, in, inlen);
  shake128xN_squeezeblocks(out, nblocks, &state);

  out += nblocks * SHAKE128_RATE;
  outlen -= nblocks * SHAKE128_RATE;

  if (outlen)
  {
    shake128xN_squeezeblocks(t, 1, &state);
    for (i = 0; i < outlen; ++i)
    {
      out[i] = t[i];
    }
  }
  free(t);
  free(state.s);
}

/*************************************************
 * Name:        shake256xN
 *
 * Description: SHAKE256 XOF with non-incremental API
 *
 * Arguments:   - uint8_t *out0, *out1: pointer to output
 *              - size_t outlen: requested output length in bytes
 *              - const uint8_t *in0, *in1: pointer to input
 *              - size_t inlen: length of input in bytes
 **************************************************/
void shake256xN(uint8_t *out,
                size_t outlen,
                const uint8_t *in,
                size_t inlen)
{
  unsigned int i;
  size_t nblocks = outlen / SHAKE256_RATE;
  uint8_t *t = (uint8_t *)malloc(SHA3_256_RATE * svcntd() * sizeof(uint8_t));
  keccakxN_state state;
  state.s = (v64xN*)malloc(25 * svcntb()); // bytes per vector;

  shake256xN_absorb(&state, in, inlen);
  shake256xN_squeezeblocks(out, nblocks, &state);

  out += nblocks * SHAKE256_RATE;
  outlen -= nblocks * SHAKE256_RATE;

  if (outlen)
  {
    shake256xN_squeezeblocks(t, 1, &state);
    for (i = 0; i < outlen; ++i)
    {
      out[i] = t[i];
    }
  }
  free(t);
  free(state.s);
}

/*************************************************
 * Name:        sha3_256xN
 *
 * Description: SHA3-256 with non-incremental API
 *
 * Arguments:   - uint8_t *h1, *h2: pointer to output (32 bytes)
 *              - const uint8_t *in0, *in1: pointer to input
 *              - size_t inlen: length of input in bytes
 **************************************************/
void sha3_256xN(uint8_t *h,
                const uint8_t *in,
                size_t inlen)
{
  v64xN* s = (v64xN*)malloc(25 * svcntb()); // bytes per vector
  int lanes = svcntd();
  int t_len = SHA3_256_RATE;
  int h_len = 32;
  uint8_t *t = (uint8_t *)malloc(t_len*lanes*sizeof(uint8_t));

  keccakxN_absorb(s, SHA3_256_RATE, in, inlen, 0x06);
  keccakxN_squeezeblocks(t, 1, SHA3_256_RATE, s);

  svbool_t pg = svwhilelt_b8(0, 32);

  // Declare SVE vectors
  svuint8_t vec;

  for (int i = 0; i < lanes; ++i)
  {

  // Load two vectors from t1 and t2
  vec = svld1(pg, (t + t_len*i)); // loads 32 bytes (or vector length)
  svst1(pg, (h + h_len*i), vec);
  }
  free(t);
  free(s);
}

/*************************************************
 * Name:        sha3_512xN
 *
 * Description: SHA3-512 with non-incremental API
 *
 * Arguments:   - uint8_t *h0, *h1: pointer to output (64 bytes)
 *              - const uint8_t *in0, *in1: pointer to input
 *              - size_t inlen: length of input in bytes
 **************************************************/
void sha3_512xN(uint8_t* h,
                const uint8_t *in,
                size_t inlen)
{
  v64xN* s = (v64xN*)malloc(25 * svcntb()); // bytes per vector
    int lanes = svcntd();
  int t_len = SHA3_512_RATE;
  int h_len = 64;
  uint8_t *t = (uint8_t *)malloc(t_len*lanes*sizeof(uint8_t));


  keccakxN_absorb(s, SHA3_512_RATE, in, inlen, 0x06);
  keccakxN_squeezeblocks(t, 1, SHA3_512_RATE, s);

    svbool_t pg = svwhilelt_b8(0, 64);

  // Declare SVE vectors
  svuint8_t vec;

  for (int i = 0; i < lanes; ++i)
  {

  vec = svld1(pg, (t + t_len*i)); // loads 32 bytes (or vector length)
  svst1(pg, (h + h_len*i), vec);
  }
  free(t);
  free(s);
}
