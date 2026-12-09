#ifndef __BLS12381FQ_H
#define __BLS12381FQ_H

#include <stdint.h>
#include <string>
#include <gmp.h>
#include <iostream>
#include <cassert>

#define Bls12381Fq_N64 6
#define Bls12381Fq_SHORT 0x00000000
#define Bls12381Fq_LONG 0x80000000
#define Bls12381Fq_LONGMONTGOMERY 0xC0000000
typedef uint64_t Bls12381FqRawElement[Bls12381Fq_N64];
typedef struct __attribute__((__packed__)) {
    int32_t shortVal;
    uint32_t type;
    Bls12381FqRawElement longVal;
} Bls12381FqElement;
typedef Bls12381FqElement *PBls12381FqElement;

#ifdef __USE_ASSEMBLY__
extern Bls12381FqElement Bls12381Fq_q;
extern Bls12381FqElement Bls12381Fq_R3;
extern Bls12381FqRawElement Bls12381Fq_rawq;
extern Bls12381FqRawElement Bls12381Fq_rawR3;

extern "C" void Bls12381Fq_copy(PBls12381FqElement r, PBls12381FqElement a);
extern "C" void Bls12381Fq_copyn(PBls12381FqElement r, PBls12381FqElement a, int n);
extern "C" void Bls12381Fq_add(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_sub(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_neg(PBls12381FqElement r, PBls12381FqElement a);
extern "C" void Bls12381Fq_mul(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_square(PBls12381FqElement r, PBls12381FqElement a);
extern "C" void Bls12381Fq_band(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_bor(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_bxor(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_bnot(PBls12381FqElement r, PBls12381FqElement a);
extern "C" void Bls12381Fq_shl(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_shr(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_eq(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_neq(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_lt(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_gt(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_leq(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_geq(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_land(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_lor(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
extern "C" void Bls12381Fq_lnot(PBls12381FqElement r, PBls12381FqElement a);
extern "C" void Bls12381Fq_toNormal(PBls12381FqElement r, PBls12381FqElement a);
extern "C" void Bls12381Fq_toLongNormal(PBls12381FqElement r, PBls12381FqElement a);
extern "C" void Bls12381Fq_toMontgomery(PBls12381FqElement r, PBls12381FqElement a);

extern "C" int Bls12381Fq_isTrue(PBls12381FqElement pE);
extern "C" int Bls12381Fq_toInt(PBls12381FqElement pE);

extern "C" void Bls12381Fq_rawCopy(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement pRawA);
extern "C" void Bls12381Fq_rawSwap(Bls12381FqRawElement pRawResult, Bls12381FqRawElement pRawA);
extern "C" void Bls12381Fq_rawAdd(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement pRawA, const Bls12381FqRawElement pRawB);
extern "C" void Bls12381Fq_rawSub(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement pRawA, const Bls12381FqRawElement pRawB);
extern "C" void Bls12381Fq_rawNeg(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement pRawA);
extern "C" void Bls12381Fq_rawMMul(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement pRawA, const Bls12381FqRawElement pRawB);
extern "C" void Bls12381Fq_rawMSquare(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement pRawA);
extern "C" void Bls12381Fq_rawMMul1(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement pRawA, uint64_t pRawB);
extern "C" void Bls12381Fq_rawToMontgomery(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement &pRawA);
extern "C" void Bls12381Fq_rawFromMontgomery(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement &pRawA);
extern "C" int Bls12381Fq_rawIsEq(const Bls12381FqRawElement pRawA, const Bls12381FqRawElement pRawB);
extern "C" int Bls12381Fq_rawIsZero(const Bls12381FqRawElement pRawB);

extern "C" void Bls12381Fq_fail();
#else
static Bls12381FqElement Bls12381Fq_q;
static Bls12381FqElement Bls12381Fq_R3;
static Bls12381FqRawElement Bls12381Fq_rawq;
static Bls12381FqRawElement Bls12381Fq_rawR3;

inline void Bls12381Fq_copy(PBls12381FqElement r, PBls12381FqElement a){
    std::cerr << "Bls12381Fq_copy() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_copyn(PBls12381FqElement r, PBls12381FqElement a, int n){
    std::cerr << "Bls12381Fq_copyn() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_add(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_add() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_sub(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_sub() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_neg(PBls12381FqElement r, PBls12381FqElement a){
    std::cerr << "Bls12381Fq_neg() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_mul(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_mul() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_square(PBls12381FqElement r, PBls12381FqElement a){
    std::cerr << "Bls12381Fq_square() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_band(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_band() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_bor(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_bor() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_bxor(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_bxor() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_bnot(PBls12381FqElement r, PBls12381FqElement a){
    std::cerr << "Bls12381Fq_bnot() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_shl(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_shl() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_shr(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_shr() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_eq(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_eq() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_neq(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_neq() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_lt(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_lt() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_gt(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_gt() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_leq(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_leq() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_geq(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_geq() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_land(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_land() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_lor(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b){
    std::cerr << "Bls12381Fq_lor() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_lnot(PBls12381FqElement r, PBls12381FqElement a){
    std::cerr << "Bls12381Fq_lnot() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_toNormal(PBls12381FqElement r, PBls12381FqElement a){
    std::cerr << "Bls12381Fq_toNormal() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_toLongNormal(PBls12381FqElement r, PBls12381FqElement a){
    std::cerr << "Bls12381Fq_toLongNormal() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_toMontgomery(PBls12381FqElement r, PBls12381FqElement a){
    std::cerr << "Bls12381Fq_toMontgomery() not implemented in C++ code." << std::endl;
    assert(false);
}
inline int Bls12381Fq_isTrue(PBls12381FqElement pE){
    std::cerr << "Bls12381Fq_isTrue() not implemented in C++ code." << std::endl;
    assert(false);
    return 0; // Placeholder return value
}
inline int Bls12381Fq_toInt(PBls12381FqElement pE){
    std::cerr << "Bls12381Fq_toInt() not implemented in C++ code." << std::endl;
    assert(false);
    return 0; // Placeholder return value
}
inline void Bls12381Fq_rawCopy(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement pRawA){
    std::cerr << "Bls12381Fq_rawCopy() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_rawSwap(Bls12381FqRawElement pRawResult, Bls12381FqRawElement pRawA){
    std::cerr << "Bls12381Fq_rawSwap() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_rawAdd(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement pRawA, const Bls12381FqRawElement pRawB){
    std::cerr << "Bls12381Fq_rawAdd() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_rawSub(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement pRawA, const Bls12381FqRawElement pRawB){
    std::cerr << "Bls12381Fq_rawSub() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_rawNeg(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement pRawA){
    std::cerr << "Bls12381Fq_rawNeg() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_rawMMul(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement pRawA, const Bls12381FqRawElement pRawB){
    std::cerr << "Bls12381Fq_rawMMul() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_rawMSquare(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement pRawA){
    std::cerr << "Bls12381Fq_rawMSquare() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_rawMMul1(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement pRawA, uint64_t pRawB){
    std::cerr << "Bls12381Fq_rawMMul1() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_rawToMontgomery(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement &pRawA){
    std::cerr << "Bls12381Fq_rawToMontgomery() not implemented in C++ code." << std::endl;
    assert(false);
}
inline void Bls12381Fq_rawFromMontgomery(Bls12381FqRawElement pRawResult, const Bls12381FqRawElement &pRawA){
    std::cerr << "Bls12381Fq_rawFromMontgomery() not implemented in C++ code." << std::endl;
    assert(false);
}
inline int Bls12381Fq_rawIsEq(const Bls12381FqRawElement pRawA, const Bls12381FqRawElement pRawB){
    std::cerr << "Bls12381Fq_rawIsEq() not implemented in C++ code." << std::endl;
    assert(false);
    return 0; // Placeholder return value
}
inline int Bls12381Fq_rawIsZero(const Bls12381FqRawElement pRawB){
    std::cerr << "Bls12381Fq_rawIsZero() not implemented in C++ code." << std::endl;
    assert(false);
    return 0; // Placeholder return value
}
inline void Bls12381Fq_fail() {
    assert(false);
}
#endif


// Pending functions to convert

void Bls12381FqP_str2element(PBls12381FqElement pE, char const*s);
char *Bls12381FqP_element2str(PBls12381FqElement pE);
void Bls12381FqP_idiv(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
void Bls12381FqP_mod(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
void Bls12381FqP_inv(PBls12381FqElement r, PBls12381FqElement a);
void Bls12381FqP_div(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);
void Bls12381FqP_pow(PBls12381FqElement r, PBls12381FqElement a, PBls12381FqElement b);

class RawBls12381Fq {

public:
    const static int N64 = Bls12381Fq_N64;
    const static int MaxBits = 381;


    struct Element {
        Bls12381FqRawElement v;
    };

private:
    Element fZero;
    Element fOne;
    Element fNegOne;

public:

    RawBls12381Fq();
    ~RawBls12381Fq();

    const Element &zero() { return fZero; };
    const Element &one() { return fOne; };
    const Element &negOne() { return fNegOne; };
    Element set(int value);
    void set(Element &r, int value);

    void fromString(Element &r, const std::string &n, uint32_t radix = 10);
    std::string toString(const Element &a, uint32_t radix = 10);

    void inline copy(Element &r, const Element &a) { Bls12381Fq_rawCopy(r.v, a.v); };
    void inline swap(Element &a, Element &b) { Bls12381Fq_rawSwap(a.v, b.v); };
    void inline add(Element &r, const Element &a, const Element &b) { Bls12381Fq_rawAdd(r.v, a.v, b.v); };
    void inline sub(Element &r, const Element &a, const Element &b) { Bls12381Fq_rawSub(r.v, a.v, b.v); };
    void inline mul(Element &r, const Element &a, const Element &b) { Bls12381Fq_rawMMul(r.v, a.v, b.v); };

    Element inline add(const Element &a, const Element &b) { Element r; Bls12381Fq_rawAdd(r.v, a.v, b.v); return r;};
    Element inline sub(const Element &a, const Element &b) { Element r; Bls12381Fq_rawSub(r.v, a.v, b.v); return r;};
    Element inline mul(const Element &a, const Element &b) { Element r; Bls12381Fq_rawMMul(r.v, a.v, b.v); return r;};

    Element inline neg(const Element &a) { Element r; Bls12381Fq_rawNeg(r.v, a.v); return r; };
    Element inline square(const Element &a) { Element r; Bls12381Fq_rawMSquare(r.v, a.v); return r; };

    Element inline add(int a, const Element &b) { return add(set(a), b);};
    Element inline sub(int a, const Element &b) { return sub(set(a), b);};
    Element inline mul(int a, const Element &b) { return mul(set(a), b);};

    Element inline add(const Element &a, int b) { return add(a, set(b));};
    Element inline sub(const Element &a, int b) { return sub(a, set(b));};
    Element inline mul(const Element &a, int b) { return mul(a, set(b));};
    
    void inline mul1(Element &r, const Element &a, uint64_t b) { Bls12381Fq_rawMMul1(r.v, a.v, b); };
    void inline neg(Element &r, const Element &a) { Bls12381Fq_rawNeg(r.v, a.v); };
    void inline square(Element &r, const Element &a) { Bls12381Fq_rawMSquare(r.v, a.v); };
    void inv(Element &r, const Element &a);
    void div(Element &r, const Element &a, const Element &b);
    void exp(Element &r, const Element &base, uint8_t* scalar, unsigned int scalarSize);

    void inline toMontgomery(Element &r, const Element &a) { Bls12381Fq_rawToMontgomery(r.v, a.v); };
    void inline fromMontgomery(Element &r, const Element &a) { Bls12381Fq_rawFromMontgomery(r.v, a.v); };
    int inline eq(const Element &a, const Element &b) { return Bls12381Fq_rawIsEq(a.v, b.v); };
    int inline isZero(const Element &a) { return Bls12381Fq_rawIsZero(a.v); };

    void toMpz(mpz_t r, const Element &a);
    void fromMpz(Element &a, const mpz_t r);

    int toRprBE(const Element &element, uint8_t *data, int bytes);
    int fromRprBE(Element &element, const uint8_t *data, int bytes);
    
    int toRprLE(const Element &element, uint8_t *data, int bytes);
    int fromRprLE(Element &element, const uint8_t *data, int bytes);
    
    int bytes ( void ) { return Bls12381Fq_N64 * 8; };
    
    void fromUI(Element &r, unsigned long int v);

    static RawBls12381Fq field;

};


#endif // __BLS12381FQ_H



