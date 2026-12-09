#ifndef BLS12381_ENGINE_HPP
#define BLS12381_ENGINE_HPP

// BLS12-381 over ffiasm's templates, as alt_bn128.hpp is BN128: Fq2 = Fq[u]/(u² + 1), G1 is
// y² = x³ + 4 over Fq and G2 the twist y² = x³ + 4(1 + u) over Fq2. bls12381fr and bls12381fq are
// ffiasm 0.1.4's buildzqfield output with the local edits of bn128/src/ffiasm/fr and fq.
#include "bls12381fq.hpp"
#include "bls12381fr.hpp"
#include "f2field.hpp"
#include "curve.hpp"

namespace Bls12_381 {

    typedef RawBls12381Fq::Element F1Element;
    typedef F2Field<RawBls12381Fq>::Element F2Element;
    typedef RawBls12381Fr::Element FrElement;
    typedef Curve<RawBls12381Fq>::Point G1Point;
    typedef Curve<RawBls12381Fq>::PointAffine G1PointAffine;
    typedef Curve< F2Field<RawBls12381Fq> >::Point G2Point;
    typedef Curve< F2Field<RawBls12381Fq> >::PointAffine G2PointAffine;

    class Engine {
    public:

        typedef RawBls12381Fq F1;
        typedef F2Field<RawBls12381Fq> F2;
        typedef RawBls12381Fr Fr;
        typedef Curve<RawBls12381Fq> G1;
        typedef Curve< F2Field<RawBls12381Fq> > G2;

        F1 f1;
        F2 f2;
        Fr fr;
        G1 g1;
        G2 g2;

        Engine();

        typedef F1::Element F1Element;
        typedef F2::Element F2Element;
        typedef Fr::Element FrElement;
        typedef G1::Point G1Point;
        typedef G1::PointAffine G1PointAffine;
        typedef G2::Point G2Point;
        typedef G2::PointAffine G2PointAffine;

        static Engine engine;
    };

}  // namespace Bls12_381

#endif
