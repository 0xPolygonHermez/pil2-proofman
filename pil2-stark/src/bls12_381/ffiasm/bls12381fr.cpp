#include "bls12381fr.hpp"
#include <stdio.h>
#include <stdlib.h>
#include <gmp.h>
#include <assert.h>
#include <string>


static mpz_t q;
static mpz_t zero;
static mpz_t one;
static mpz_t mask;
static size_t nBits;
static bool initialized = false;


void Bls12381Fr_toMpz(mpz_t r, PBls12381FrElement pE) {
    Bls12381FrElement tmp;
    Bls12381Fr_toNormal(&tmp, pE);
    if (!(tmp.type & Bls12381Fr_LONG)) {
        mpz_set_si(r, tmp.shortVal);
        if (tmp.shortVal<0) {
            mpz_add(r, r, q);
        }
    } else {
        mpz_import(r, Bls12381Fr_N64, -1, 8, -1, 0, (const void *)tmp.longVal);
    }
}

void Bls12381Fr_fromMpz(PBls12381FrElement pE, mpz_t v) {
    if (mpz_fits_sint_p(v)) {
        pE->type = Bls12381Fr_SHORT;
        pE->shortVal = mpz_get_si(v);
    } else {
        pE->type = Bls12381Fr_LONG;
        for (int i=0; i<Bls12381Fr_N64; i++) pE->longVal[i] = 0;
        mpz_export((void *)(pE->longVal), NULL, -1, 8, -1, 0, v);
    }
}


bool Bls12381Fr_init() {
    if (initialized) return false;
    initialized = true;
    mpz_init(q);
    mpz_import(q, Bls12381Fr_N64, -1, 8, -1, 0, (const void *)Bls12381Fr_q.longVal);
    mpz_init_set_ui(zero, 0);
    mpz_init_set_ui(one, 1);
    nBits = mpz_sizeinbase (q, 2);
    mpz_init(mask);
    mpz_mul_2exp(mask, one, nBits);
    mpz_sub(mask, mask, one);
    return true;
}

void Bls12381Fr_str2element(PBls12381FrElement pE, char const *s) {
    mpz_t mr;
    mpz_init_set_str(mr, s, 10);
    mpz_fdiv_r(mr, mr, q);
    Bls12381Fr_fromMpz(pE, mr);
    mpz_clear(mr);
}

void Bls12381Fr_str2element(PBls12381FrElement pE, char const *s, unsigned int base) {
    mpz_t mr;
    mpz_init_set_str(mr, s, base);
    mpz_fdiv_r(mr, mr, q);
    Bls12381Fr_fromMpz(pE, mr);
    mpz_clear(mr);
}

char *Bls12381Fr_element2str(PBls12381FrElement pE) {
    Bls12381FrElement tmp;
    mpz_t r;
    if (!(pE->type & Bls12381Fr_LONG)) {
        if (pE->shortVal>=0) {
            char *r = new char[32];
            snprintf(r, 32, "%d", pE->shortVal);
            return r;
        } else {
            mpz_init_set_si(r, pE->shortVal);
            mpz_add(r, r, q);
        }
    } else {
        Bls12381Fr_toNormal(&tmp, pE);
        mpz_init(r);
        mpz_import(r, Bls12381Fr_N64, -1, 8, -1, 0, (const void *)tmp.longVal);
    }
    char *res = mpz_get_str (0, 10, r);
    mpz_clear(r);
    return res;
}

void Bls12381Fr_idiv(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b) {
    mpz_t ma;
    mpz_t mb;
    mpz_t mr;
    mpz_init(ma);
    mpz_init(mb);
    mpz_init(mr);

    Bls12381Fr_toMpz(ma, a);
    // char *s1 = mpz_get_str (0, 10, ma);
    // printf("s1 %s\n", s1);
    Bls12381Fr_toMpz(mb, b);
    // char *s2 = mpz_get_str (0, 10, mb);
    // printf("s2 %s\n", s2);
    mpz_fdiv_q(mr, ma, mb);
    // char *sr = mpz_get_str (0, 10, mr);
    // printf("r %s\n", sr);
    Bls12381Fr_fromMpz(r, mr);

    mpz_clear(ma);
    mpz_clear(mb);
    mpz_clear(mr);
}

void Bls12381Fr_mod(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b) {
    mpz_t ma;
    mpz_t mb;
    mpz_t mr;
    mpz_init(ma);
    mpz_init(mb);
    mpz_init(mr);

    Bls12381Fr_toMpz(ma, a);
    Bls12381Fr_toMpz(mb, b);
    mpz_fdiv_r(mr, ma, mb);
    Bls12381Fr_fromMpz(r, mr);

    mpz_clear(ma);
    mpz_clear(mb);
    mpz_clear(mr);
}

void Bls12381Fr_pow(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b) {
    mpz_t ma;
    mpz_t mb;
    mpz_t mr;
    mpz_init(ma);
    mpz_init(mb);
    mpz_init(mr);

    Bls12381Fr_toMpz(ma, a);
    Bls12381Fr_toMpz(mb, b);
    mpz_powm(mr, ma, mb, q);
    Bls12381Fr_fromMpz(r, mr);

    mpz_clear(ma);
    mpz_clear(mb);
    mpz_clear(mr);
}

void Bls12381Fr_inv(PBls12381FrElement r, PBls12381FrElement a) {
    mpz_t ma;
    mpz_t mr;
    mpz_init(ma);
    mpz_init(mr);

    Bls12381Fr_toMpz(ma, a);
    mpz_invert(mr, ma, q);
    Bls12381Fr_fromMpz(r, mr);
    mpz_clear(ma);
    mpz_clear(mr);
}

void Bls12381Fr_div(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b) {
    Bls12381FrElement tmp;
    Bls12381Fr_inv(&tmp, b);
    Bls12381Fr_mul(r, a, &tmp);
}

#ifdef __USE_ASSEMBLY__
void Bls12381Fr_fail() {
    assert(false);
}
#endif


RawBls12381Fr::RawBls12381Fr() {
#ifdef __USE_ASSEMBLY__
    Bls12381Fr_init();
    set(fZero, 0);
    set(fOne, 1);
    neg(fNegOne, fOne);
#endif
}

RawBls12381Fr::~RawBls12381Fr() {
}

void RawBls12381Fr::fromString(Element &r, const std::string &s, uint32_t radix) {
    mpz_t mr;
    mpz_init_set_str(mr, s.c_str(), radix);
    mpz_fdiv_r(mr, mr, q);
    for (int i=0; i<Bls12381Fr_N64; i++) r.v[i] = 0;
    mpz_export((void *)(r.v), NULL, -1, 8, -1, 0, mr);
    Bls12381Fr_rawToMontgomery(r.v,r.v);
    mpz_clear(mr);
}

void RawBls12381Fr::fromUI(Element &r, unsigned long int v) {
    mpz_t mr;
    mpz_init(mr);
    mpz_set_ui(mr, v);
    for (int i=0; i<Bls12381Fr_N64; i++) r.v[i] = 0;
    mpz_export((void *)(r.v), NULL, -1, 8, -1, 0, mr);
    Bls12381Fr_rawToMontgomery(r.v,r.v);
    mpz_clear(mr);
}

RawBls12381Fr::Element RawBls12381Fr::set(int value) {
  Element r;
  set(r, value);
  return r;
}

void RawBls12381Fr::set(Element &r, int value) {
  mpz_t mr;
  mpz_init(mr);
  mpz_set_si(mr, value);
  if (value < 0) {
      mpz_add(mr, mr, q);
  }

  mpz_export((void *)(r.v), NULL, -1, 8, -1, 0, mr);
      
  for (int i=0; i<Bls12381Fr_N64; i++) r.v[i] = 0;
  mpz_export((void *)(r.v), NULL, -1, 8, -1, 0, mr);
  Bls12381Fr_rawToMontgomery(r.v,r.v);
  mpz_clear(mr);
}

std::string RawBls12381Fr::toString(const Element &a, uint32_t radix) {
    Element tmp;
    mpz_t r;
    Bls12381Fr_rawFromMontgomery(tmp.v, a.v);
    mpz_init(r);
    mpz_import(r, Bls12381Fr_N64, -1, 8, -1, 0, (const void *)(tmp.v));
    char *res = mpz_get_str (0, radix, r);
    mpz_clear(r);
    std::string resS(res);
    free(res);
    return resS;
}

void RawBls12381Fr::inv(Element &r, const Element &a) {
    mpz_t mr;
    mpz_init(mr);
    mpz_import(mr, Bls12381Fr_N64, -1, 8, -1, 0, (const void *)(a.v));
    mpz_invert(mr, mr, q);


    for (int i=0; i<Bls12381Fr_N64; i++) r.v[i] = 0;
    mpz_export((void *)(r.v), NULL, -1, 8, -1, 0, mr);

    Bls12381Fr_rawMMul(r.v, r.v,Bls12381Fr_rawR3);
    mpz_clear(mr);
}

void RawBls12381Fr::div(Element &r, const Element &a, const Element &b) {
    Element tmp;
    inv(tmp, b);
    mul(r, a, tmp);
}

#define BIT_IS_SET(s, p) (s[p>>3] & (1 << (p & 0x7)))
void RawBls12381Fr::exp(Element &r, const Element &base, uint8_t* scalar, unsigned int scalarSize) {
    bool oneFound = false;
    Element copyBase;
    copy(copyBase, base);
    for (int i=scalarSize*8-1; i>=0; i--) {
        if (!oneFound) {
            if ( !BIT_IS_SET(scalar, i) ) continue;
            copy(r, copyBase);
            oneFound = true;
            continue;
        }
        square(r, r);
        if ( BIT_IS_SET(scalar, i) ) {
            mul(r, r, copyBase);
        }
    }
    if (!oneFound) {
        copy(r, fOne);
    }
}

void RawBls12381Fr::toMpz(mpz_t r, const Element &a) {
    Element tmp;
    Bls12381Fr_rawFromMontgomery(tmp.v, a.v);
    mpz_import(r, Bls12381Fr_N64, -1, 8, -1, 0, (const void *)tmp.v);
}

void RawBls12381Fr::fromMpz(Element &r, const mpz_t a) {
    for (int i=0; i<Bls12381Fr_N64; i++) r.v[i] = 0;
    mpz_export((void *)(r.v), NULL, -1, 8, -1, 0, a);
    Bls12381Fr_rawToMontgomery(r.v, r.v);
}

int RawBls12381Fr::toRprBE(const Element &element, uint8_t *data, int bytes)
{
    if (bytes < Bls12381Fr_N64 * 8) {
      return -(Bls12381Fr_N64 * 8);
    }

    mpz_t r;
    mpz_init(r);
  
    toMpz(r, element);
    
    mpz_export(data, NULL, 1, bytes, 1, 0, r);
  
    mpz_clear(r);
    return Bls12381Fr_N64 * 8;
}

int RawBls12381Fr::fromRprBE(Element &element, const uint8_t *data, int bytes)
{
    if (bytes < Bls12381Fr_N64 * 8) {
      return -(Bls12381Fr_N64* 8);
    }
    mpz_t r;
    mpz_init(r);

    mpz_import(r, Bls12381Fr_N64 * 8, 0, 1, 0, 0, data);
    fromMpz(element, r);

    mpz_clear(r);
    return Bls12381Fr_N64 * 8;
}

int RawBls12381Fr::fromRprLE(Element &element, const uint8_t *data, int bytes) {
    if (bytes < Bls12381Fr_N64 * 8) {
        return -(Bls12381Fr_N64 * 8);
    }
    mpz_t r;
    mpz_init(r);
    mpz_import(r, bytes, -1, 1, -1, 0, data);  // Change the order parameter to 1 for little-endian
    fromMpz(element, r);
    mpz_clear(r);
    return Bls12381Fr_N64 * 8;
}

int RawBls12381Fr::toRprLE(const Element &element, uint8_t *data, int bytes)
{
    if (bytes < Bls12381Fr_N64 * 8) {
        return -(Bls12381Fr_N64 * 8);
    }

    mpz_t r;
    mpz_init(r);

    toMpz(r, element);

    mpz_export(data, NULL, -1, 1, -1, 0, r);

    mpz_clear(r);
    return Bls12381Fr_N64 * 8;
}

static bool init = Bls12381Fr_init();

RawBls12381Fr RawBls12381Fr::field;
