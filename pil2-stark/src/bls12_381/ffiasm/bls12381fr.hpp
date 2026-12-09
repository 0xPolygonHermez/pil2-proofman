#ifndef __BLS12381FR_H
#define __BLS12381FR_H

#include <stdint.h>
#include <string>
#include <gmp.h>
#include <iostream>
#include <cassert>

#define Bls12381Fr_N64 4
#define Bls12381Fr_SHORT 0x00000000
#define Bls12381Fr_LONG 0x80000000
#define Bls12381Fr_LONGMONTGOMERY 0xC0000000
typedef uint64_t Bls12381FrRawElement[Bls12381Fr_N64];
typedef struct __attribute__((__packed__)) {
    int32_t shortVal;
    uint32_t type;
    Bls12381FrRawElement longVal;
} Bls12381FrElement;
typedef Bls12381FrElement *PBls12381FrElement;

#ifdef __USE_ASSEMBLY__

extern Bls12381FrElement Bls12381Fr_q;
extern Bls12381FrElement Bls12381Fr_R3;
extern Bls12381FrRawElement Bls12381Fr_rawq;
extern Bls12381FrRawElement Bls12381Fr_rawR3;

extern "C" void Bls12381Fr_copy(PBls12381FrElement r, PBls12381FrElement a);
extern "C" void Bls12381Fr_copyn(PBls12381FrElement r, PBls12381FrElement a, int n);
extern "C" void Bls12381Fr_add(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_sub(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_neg(PBls12381FrElement r, PBls12381FrElement a);
extern "C" void Bls12381Fr_mul(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_square(PBls12381FrElement r, PBls12381FrElement a);
extern "C" void Bls12381Fr_band(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_bor(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_bxor(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_bnot(PBls12381FrElement r, PBls12381FrElement a);
extern "C" void Bls12381Fr_shl(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_shr(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_eq(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_neq(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_lt(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_gt(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_leq(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_geq(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_land(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_lor(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
extern "C" void Bls12381Fr_lnot(PBls12381FrElement r, PBls12381FrElement a);
extern "C" void Bls12381Fr_toNormal(PBls12381FrElement r, PBls12381FrElement a);
extern "C" void Bls12381Fr_toLongNormal(PBls12381FrElement r, PBls12381FrElement a);
extern "C" void Bls12381Fr_toMontgomery(PBls12381FrElement r, PBls12381FrElement a);

extern "C" int Bls12381Fr_isTrue(PBls12381FrElement pE);
extern "C" int Bls12381Fr_toInt(PBls12381FrElement pE);

extern "C" void Bls12381Fr_rawCopy(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement pRawA);
extern "C" void Bls12381Fr_rawSwap(Bls12381FrRawElement pRawResult, Bls12381FrRawElement pRawA);
extern "C" void Bls12381Fr_rawAdd(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement pRawA, const Bls12381FrRawElement pRawB);
extern "C" void Bls12381Fr_rawSub(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement pRawA, const Bls12381FrRawElement pRawB);
extern "C" void Bls12381Fr_rawNeg(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement pRawA);
extern "C" void Bls12381Fr_rawMMul(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement pRawA, const Bls12381FrRawElement pRawB);
extern "C" void Bls12381Fr_rawMSquare(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement pRawA);
extern "C" void Bls12381Fr_rawMMul1(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement pRawA, uint64_t pRawB);
extern "C" void Bls12381Fr_rawToMontgomery(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement &pRawA);
extern "C" void Bls12381Fr_rawFromMontgomery(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement &pRawA);
extern "C" int Bls12381Fr_rawIsEq(const Bls12381FrRawElement pRawA, const Bls12381FrRawElement pRawB);
extern "C" int Bls12381Fr_rawIsZero(const Bls12381FrRawElement pRawB);

extern "C" void Bls12381Fr_fail();

#else
// Mock implementations for macOS builds

static Bls12381FrElement Bls12381Fr_q;
static Bls12381FrElement Bls12381Fr_R3;
static Bls12381FrRawElement Bls12381Fr_rawq;
static Bls12381FrRawElement Bls12381Fr_rawR3;

inline void Bls12381Fr_copy(PBls12381FrElement r, PBls12381FrElement a){
    std::cerr << "Bls12381Fr_copy() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_copyn(PBls12381FrElement r, PBls12381FrElement a, int n){
    std::cerr << "Bls12381Fr_copyn() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_add(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_add() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_sub(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_sub() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_neg(PBls12381FrElement r, PBls12381FrElement a){
    std::cerr << "Bls12381Fr_neg() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_mul(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_mul() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_square(PBls12381FrElement r, PBls12381FrElement a){
    std::cerr << "Bls12381Fr_square() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_band(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_band() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_bor(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_bor() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_bxor(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_bxor() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_bnot(PBls12381FrElement r, PBls12381FrElement a){
    std::cerr << "Bls12381Fr_bnot() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_shl(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_shl() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_shr(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_shr() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_eq(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_eq() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_neq(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_neq() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_lt(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_lt() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_gt(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_gt() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_leq(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_leq() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_geq(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_geq() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_land(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_land() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_lor(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b){
    std::cerr << "Bls12381Fr_lor() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_lnot(PBls12381FrElement r, PBls12381FrElement a){
    std::cerr << "Bls12381Fr_lnot() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_toNormal(PBls12381FrElement r, PBls12381FrElement a){
    std::cerr << "Bls12381Fr_toNormal() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_toLongNormal(PBls12381FrElement r, PBls12381FrElement a){
    std::cerr << "Bls12381Fr_toLongNormal() not implemented for macOS." << std::endl;
    assert(false);
}
inline void Bls12381Fr_toMontgomery(PBls12381FrElement r, PBls12381FrElement a){
    std::cerr << "Bls12381Fr_toMontgomery() not implemented for macOS." << std::endl;
    assert(false);
}

inline int Bls12381Fr_isTrue(PBls12381FrElement pE){
    std::cerr << "Bls12381Fr_isTrue() not implemented for macOS." << std::endl;
    assert(false);
    return 0;
}
inline int Bls12381Fr_toInt(PBls12381FrElement pE){
    std::cerr << "Bls12381Fr_toInt() not implemented for macOS." << std::endl;
    assert(false);
    return 0; // Placeholder return value
}

inline void Bls12381Fr_rawCopy(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement pRawA) {
    std::cerr << "Bls12381Fr_rawCopy() not implemented for macOS." << std::endl;
    assert(false);
}

inline void Bls12381Fr_rawSwap(Bls12381FrRawElement pRawResult, Bls12381FrRawElement pRawA) {
    std::cerr << "Bls12381Fr_rawSwap() not implemented for macOS." << std::endl;
    assert(false);
}

inline void Bls12381Fr_rawAdd(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement pRawA, const Bls12381FrRawElement pRawB) {
    std::cerr << "Bls12381Fr_rawAdd() not implemented for macOS." << std::endl;
    assert(false);
}

inline void Bls12381Fr_rawSub(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement pRawA, const Bls12381FrRawElement pRawB) {
    std::cerr << "Bls12381Fr_rawSub() not implemented for macOS." << std::endl;
    assert(false);
}

inline void Bls12381Fr_rawNeg(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement pRawA) {
    std::cerr << "Bls12381Fr_rawNeg() not implemented for macOS." << std::endl;
    assert(false);
}

inline void Bls12381Fr_rawMMul(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement pRawA, const Bls12381FrRawElement pRawB) {
    std::cerr << "Bls12381Fr_rawMMul() not implemented for macOS." << std::endl;
    assert(false);
}

inline void Bls12381Fr_rawMSquare(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement pRawA) {
    std::cerr << "Bls12381Fr_rawMSquare() not implemented for macOS." << std::endl;
    assert(false);
}

inline void Bls12381Fr_rawMMul1(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement pRawA, uint64_t pRawB) {
    std::cerr << "Bls12381Fr_rawMMul1() not implemented for macOS." << std::endl;
    assert(false);
}

inline void Bls12381Fr_rawToMontgomery(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement &pRawA) {
    std::cerr << "Bls12381Fr_rawToMontgomery() not implemented for macOS." << std::endl;
    assert(false);
}

inline void Bls12381Fr_rawFromMontgomery(Bls12381FrRawElement pRawResult, const Bls12381FrRawElement &pRawA) {
    std::cerr << "Bls12381Fr_rawFromMontgomery() not implemented for macOS." << std::endl;
    assert(false);
}

inline int Bls12381Fr_rawIsEq(const Bls12381FrRawElement pRawA, const Bls12381FrRawElement pRawB) {
    std::cerr << "Bls12381Fr_rawIsEq() not implemented for macOS." << std::endl;
    assert(false);
    return 0;
}

inline int Bls12381Fr_rawIsZero(const Bls12381FrRawElement pRawB) {
    std::cerr << "Bls12381Fr_rawIsZero() not implemented for macOS." << std::endl;
    assert(false);
    return 0;
}

inline void Bls12381Fr_fail() {
    assert(false);
}

#endif // __USE_ASSEMBLY__


// Pending functions to convert

void Bls12381Fr_str2element(PBls12381FrElement pE, char const*s);
void Bls12381Fr_str2element(PBls12381FrElement pE, char const *s, unsigned int base);
char *Bls12381Fr_element2str(PBls12381FrElement pE);
void Bls12381Fr_idiv(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
void Bls12381Fr_mod(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
void Bls12381Fr_inv(PBls12381FrElement r, PBls12381FrElement a);
void Bls12381Fr_div(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);
void Bls12381Fr_pow(PBls12381FrElement r, PBls12381FrElement a, PBls12381FrElement b);

class RawBls12381Fr {

public:
    const static int N64 = Bls12381Fr_N64;
    const static int MaxBits = 255;


    struct Element {
        Bls12381FrRawElement v;
    };

private:
    Element fZero;
    Element fOne;
    Element fNegOne;

public:

    RawBls12381Fr();
    ~RawBls12381Fr();

    const Element &zero() { return fZero; };
    const Element &one() { return fOne; };
    const Element &negOne() { return fNegOne; };
    Element set(int value);
    void set(Element &r, int value);

    void fromString(Element &r, const std::string &n, uint32_t radix = 10);
    std::string toString(const Element &a, uint32_t radix = 10);

    void inline copy(Element &r, const Element &a) { Bls12381Fr_rawCopy(r.v, a.v); };
    void inline swap(Element &a, Element &b) { Bls12381Fr_rawSwap(a.v, b.v); };
    void inline add(Element &r, const Element &a, const Element &b) { Bls12381Fr_rawAdd(r.v, a.v, b.v); };
    void inline sub(Element &r, const Element &a, const Element &b) { Bls12381Fr_rawSub(r.v, a.v, b.v); };
    void inline mul(Element &r, const Element &a, const Element &b) { Bls12381Fr_rawMMul(r.v, a.v, b.v); };

    Element inline add(const Element &a, const Element &b) { Element r; Bls12381Fr_rawAdd(r.v, a.v, b.v); return r;};
    Element inline sub(const Element &a, const Element &b) { Element r; Bls12381Fr_rawSub(r.v, a.v, b.v); return r;};
    Element inline mul(const Element &a, const Element &b) { Element r; Bls12381Fr_rawMMul(r.v, a.v, b.v); return r;};

    Element inline neg(const Element &a) { Element r; Bls12381Fr_rawNeg(r.v, a.v); return r; };
    Element inline square(const Element &a) { Element r; Bls12381Fr_rawMSquare(r.v, a.v); return r; };

    Element inline add(int a, const Element &b) { return add(set(a), b);};
    Element inline sub(int a, const Element &b) { return sub(set(a), b);};
    Element inline mul(int a, const Element &b) { return mul(set(a), b);};

    Element inline add(const Element &a, int b) { return add(a, set(b));};
    Element inline sub(const Element &a, int b) { return sub(a, set(b));};
    Element inline mul(const Element &a, int b) { return mul(a, set(b));};
    
    void inline mul1(Element &r, const Element &a, uint64_t b) { Bls12381Fr_rawMMul1(r.v, a.v, b); };
    void inline neg(Element &r, const Element &a) { Bls12381Fr_rawNeg(r.v, a.v); };
    void inline square(Element &r, const Element &a) { Bls12381Fr_rawMSquare(r.v, a.v); };
    void inv(Element &r, const Element &a);
    void div(Element &r, const Element &a, const Element &b);
    void exp(Element &r, const Element &base, uint8_t* scalar, unsigned int scalarSize);

    void inline toMontgomery(Element &r, const Element &a) { Bls12381Fr_rawToMontgomery(r.v, a.v); };
    void inline fromMontgomery(Element &r, const Element &a) { Bls12381Fr_rawFromMontgomery(r.v, a.v); };
    int inline eq(const Element &a, const Element &b) { return Bls12381Fr_rawIsEq(a.v, b.v); };
    int inline isZero(const Element &a) { return Bls12381Fr_rawIsZero(a.v); };

    void toMpz(mpz_t r, const Element &a);
    void fromMpz(Element &a, const mpz_t r);

    int toRprBE(const Element &element, uint8_t *data, int bytes);
    int fromRprBE(Element &element, const uint8_t *data, int bytes);
    int fromRprLE(Element &element, const uint8_t *data, int bytes);
    int toRprLE(const Element &element, uint8_t *data, int bytes);
    
    int bytes ( void ) { return Bls12381Fr_N64 * 8; };
    
    void fromUI(Element &r, unsigned long int v);

    static RawBls12381Fr field;

};


#endif // __BLS12381FR_H


