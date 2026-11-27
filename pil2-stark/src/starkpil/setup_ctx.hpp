#ifndef SETUP_CTX_HPP
#define SETUP_CTX_HPP

#include "stark_info.hpp"
#include "const_pols.hpp"
#include "expressions_bin.hpp"

class ProverHelpers {
    public: 
    Goldilocks::Element *zi = nullptr;
    Goldilocks::Element *x = nullptr;
    Goldilocks::Element *x_n = nullptr; // Needed for PIL1 compatibility

    ProverHelpers() {}

    ProverHelpers(StarkInfo &starkInfo, bool pil1) {
        uint64_t nBits = starkInfo.starkStruct.nBits;
        uint64_t nBitsExt = starkInfo.starkStruct.nBitsExt;
        computeX(nBits, nBitsExt, pil1);
        computeZerofier(starkInfo);
    }

    // One period of each boundary's zerofier, laid out by starkInfo.ziOffsets.
    void computeZerofier(StarkInfo &starkInfo) {
        uint64_t nBits = starkInfo.starkStruct.nBits;
        uint64_t nBitsExt = starkInfo.starkStruct.nBitsExt;
        zi = new Goldilocks::Element[starkInfo.ziSize];

        for(uint64_t i = 0; i < starkInfo.boundaries.size(); ++i) {
            const Boundary &boundary = starkInfo.boundaries[i];
            if(boundary.name == "everyRow") {
                buildZHInv(nBits, nBitsExt, &zi[starkInfo.ziOffsets[i]]);
            } else {
                buildDomainZerofier(nBits, nBitsExt, boundary, &zi[starkInfo.ziOffsets[i]]);
            }
        }
    }

    void computeX(uint64_t nBits, uint64_t nBitsExt, bool pil1) {
        uint64_t NExtended = 1 << nBitsExt;
        uint64_t N = 1 << nBits;
        x = new Goldilocks::Element[NExtended];
        if(pil1) x_n = new Goldilocks::Element[N];
    #pragma omp parallel for
        for (uint64_t k = 0; k < NExtended; k+=4096) {
            if(pil1 && k < N) x_n[k] = Goldilocks::pow(Goldilocks::w(nBits), k);
            x[k] = Goldilocks::mul(Goldilocks::shift(), Goldilocks::pow(Goldilocks::w(nBitsExt), k));
            for(uint64_t j = k+1; j < std::min(k + 4096, NExtended); ++j) {
                if(pil1 && j < N) x_n[j] = x_n[j-1] * Goldilocks::w(nBits);
                x[j] = x[j-1] * Goldilocks::w(nBitsExt);
            }
        }
    }

    // 1/Zh over its period 2^(nBitsExt - nBits).
    void buildZHInv(uint64_t nBits, uint64_t nBitsExt, Goldilocks::Element *dst)
    {
        uint64_t extendBits = nBitsExt - nBits;
        uint64_t extend = (1 << extendBits);
        
        Goldilocks::Element w = Goldilocks::one();
        Goldilocks::Element sn = Goldilocks::shift();
        for (uint64_t i = 0; i < nBits; i++) Goldilocks::square(sn, sn);

        for (uint64_t i=0; i<extend; i++) {
            Goldilocks::inv(dst[i], (sn * w) - Goldilocks::one());
            Goldilocks::mul(w, w, Goldilocks::w(extendBits));
        }
    };

    // Zh/V_O (or V_O for a complement) over its period P: x^m = shift^m * w(log P)^i, m = N/2^c.
    void buildDomainZerofier(uint64_t nBits, uint64_t nBitsExt, const Boundary &boundary, Goldilocks::Element *dst)
    {
        uint64_t pBits = periodBits(boundary, nBits, nBitsExt);
        uint64_t P = uint64_t(1) << pBits;
        uint64_t c = boundary.cycleBits;
        Goldilocks::Element roots[MAX_DOMAIN_OFFSETS];
        Goldilocks::Element shiftM = domainRoots(boundary, nBits, roots);

    #pragma omp parallel for
        for (uint64_t k = 0; k < P; k += 4096) {
            uint64_t n = std::min(k + 4096, P) - k;
            std::vector<Goldilocks::Element> zh(boundary.complement ? 0 : n);
            Goldilocks::Element xm = shiftM * Goldilocks::exp(Goldilocks::w(pBits), k);
            for (uint64_t i = 0; i < n; ++i) {
                Goldilocks::Element v = Goldilocks::one();
                for (uint64_t r = 0; r < boundary.offsets.size(); r++) v = v * (xm - roots[r]);
                dst[k + i] = v;
                if (!boundary.complement) {
                    Goldilocks::Element z = xm;
                    for (uint64_t j = 0; j < c; j++) Goldilocks::square(z, z);
                    zh[i] = z - Goldilocks::one();
                }
                xm = xm * Goldilocks::w(pBits);
            }
            if (boundary.complement) continue;
            Goldilocks::batchInverse(dst + k, dst + k, n);
            for (uint64_t i = 0; i < n; ++i) dst[k + i] = zh[i] * dst[k + i];
        }
    }

    ~ProverHelpers() {
        if(zi != nullptr) delete[] zi;
        if(x != nullptr) delete[] x;
        if(x_n != nullptr) delete[] x_n;
    };
};

class SetupCtx {
public:

    StarkInfo &starkInfo;
    ExpressionsBin &expressionsBin;
    
    SetupCtx(StarkInfo &_starkInfo, ExpressionsBin& _expressionsBin) : starkInfo(_starkInfo), expressionsBin(_expressionsBin) {
        for (uint64_t i = 0; i < expressionsBin.constraintsInfoDebug.size(); i++) {
            const ParserParams &p = expressionsBin.constraintsInfoDebug[i];
            if (p.boundaryId >= starkInfo.boundaries.size() || !ziArgsKnown(p, expressionsBin.expressionsBinArgsConstraints)) {
                zklog.error("SetupCtx: constraint " + std::to_string(i) + " reads a boundary the starkinfo does not list; regenerate the setup");
                exitProcess();
            }
        }
        for (auto &[id, p] : expressionsBin.expressionsInfo) {
            if (!ziArgsKnown(p, expressionsBin.expressionsBinArgsExpressions)) {
                zklog.error("SetupCtx: expression " + std::to_string(id) + " reads a boundary the starkinfo does not list; regenerate the setup");
                exitProcess();
            }
        }
    };

    // Every Zi operand (type nStages + 2, arg boundaryId + 1) names a starkinfo boundary; an op is 8 args.
    bool ziArgsKnown(const ParserParams &p, const ParserArgs &a) const {
        if (a.args == nullptr) return true;
        for (uint64_t k = 0; k < p.nOps; k++) {
            for (uint64_t src : {2, 5}) {
                const uint16_t *o = &a.args[p.argsOffset + 8 * k + src];
                if (o[0] == starkInfo.nStages + 2 && o[1] > starkInfo.boundaries.size()) return false;
            }
        }
        return true;
    }
};

#endif