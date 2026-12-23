#include "test_helpers.hpp"

#include <omp.h>
#include "../src/hash_goldilocks.hpp"

// ---------------------------------------------------------------------------
// The hashes built from a core (hash_core.hpp): SHA-256 and Keccak-256 (padding 0x01).
//
// Golden vectors: XOF blocks 0, 1, 2 of the message of n words {7 i + 3}, each
// word 8 little-endian bytes. Block 0 is the hash's 32-byte digest read as four
// little-endian words reduced mod p; block j is the digest of (block 0 || j).
// Produced by tests/hash_core_golden.py from Python's hashlib, not with this
// codebase, so the tests anchor the construction to the real hash. The same
// n = 9 row is pinned in fields/src/hash_transcript.rs.
// ---------------------------------------------------------------------------

namespace {

struct GoldenXof
{
    uint32_t n;
    uint64_t out[12];
};

const GoldenXof kSha256Golden[] = {
    {0, {1449310910991872227ULL, 2646268962349054874ULL, 5517924826087534119ULL, 6176777564751238564ULL,
          18150758057639235ULL, 14148984551947872ULL, 9692441064754892266ULL, 10231405547813079096ULL,
          8276562181843281622ULL, 9309708279305647993ULL, 4114999218212992370ULL, 418012399283531777ULL}},
    {1, {1557487946971659829ULL, 9172064646502976074ULL, 11651066750355833624ULL, 10084203559633915999ULL,
          11796834819991255711ULL, 886294555589791097ULL, 7168508168000398033ULL, 1941061175729342999ULL,
          8119686534269449612ULL, 2858726091871991363ULL, 2280908059870750454ULL, 1725993146177056430ULL}},
    {7, {51644410146018820ULL, 8220645995430176595ULL, 13252605839675638360ULL, 12915772330355862950ULL,
          2825360415746491715ULL, 4259034689996238878ULL, 8030877864648134900ULL, 7155708813992245722ULL,
          9477064479746816548ULL, 13936517290524298545ULL, 12352418392793075406ULL, 11068797609347447923ULL}},
    {8, {12054518400442513278ULL, 11377475607731005310ULL, 3541683918066663055ULL, 5246974236745870463ULL,
          1634478244840528505ULL, 6241388673950812250ULL, 3072006049369992697ULL, 17847956252091855031ULL,
          14516373780900056635ULL, 9018541205005087339ULL, 3154882846917298772ULL, 4509287348267161458ULL}},
    {9, {18310565221610775139ULL, 2201179579751933063ULL, 10674292031654802774ULL, 17466519488165243434ULL,
          18040040538740130882ULL, 14585738839915400656ULL, 9073003438332956069ULL, 6032147027476819248ULL,
          10642722919020797327ULL, 3029624445897475406ULL, 15542221309186789752ULL, 8947857817863132827ULL}},
    {16, {10491118817752576582ULL, 408359083069891779ULL, 4549784229872515567ULL, 4489266808602224187ULL,
          4168933727514441160ULL, 11458810358089039576ULL, 15612623926493300144ULL, 5205722995160456867ULL,
          14925151593420531955ULL, 477901327515814751ULL, 15336501575399496570ULL, 369354248228779866ULL}},
    {17, {10015636088818621934ULL, 13425106534817107099ULL, 10126199659498404479ULL, 679562118628484822ULL,
          616090727633628457ULL, 1053202615243089041ULL, 792840948483071372ULL, 13391588767390230120ULL,
          5374783439903735141ULL, 6065264318886762461ULL, 6588682939143406293ULL, 9532590345869889261ULL}},
    {34, {2580225448357469485ULL, 13219928573494517092ULL, 17851905442792094557ULL, 15155934100898690828ULL,
          15658436617615486536ULL, 13223510768000676060ULL, 14551492582976675647ULL, 15615708809892613284ULL,
          822721654774770664ULL, 5742501581163813148ULL, 13239918378995051648ULL, 5903073605578059926ULL}},
    {137, {677565276978962406ULL, 16089034070793124570ULL, 18160029152665546139ULL, 6658058402428468106ULL,
          5414617652461450587ULL, 13462135577103513844ULL, 16025566110760984883ULL, 8128254634325329942ULL,
          5013975337746322109ULL, 4559104640821325672ULL, 5138973426439409757ULL, 1944595082612083760ULL}},
    {300, {10979791122207980992ULL, 9280790409908140200ULL, 2244217604581826234ULL, 17917737560184123145ULL,
          11554508311469576745ULL, 16084930659185100834ULL, 13013325336298776654ULL, 2470886258995618504ULL,
          6811208780354494522ULL, 15615591630182791588ULL, 11206003449396408633ULL, 14290598960065508715ULL}},
};

const GoldenXof kKeccak256Golden[] = {
    {0, {4333579421379646149ULL, 13836122230913597074ULL, 4262519377828905189ULL, 8116759062988257915ULL,
          5229288653084592470ULL, 17653440208452465099ULL, 15963952784571104406ULL, 15810958024799484408ULL,
          16103377161689445693ULL, 9223596087144461693ULL, 17013117954616587798ULL, 13563854837846934050ULL}},
    {1, {1900992900621878320ULL, 4301839664443624999ULL, 563613080659949589ULL, 1857007261070984753ULL,
          2602239685891304296ULL, 9242277674633953943ULL, 3100645834498631257ULL, 17571574408047458983ULL,
          13738952363134087991ULL, 9182556322734138470ULL, 12342177747402179413ULL, 12572110696385962840ULL}},
    {7, {16603106361462209867ULL, 15653533639651781543ULL, 1940453990691825815ULL, 325782779300642448ULL,
          8904577551222273703ULL, 6658852999416410423ULL, 3738225206875701841ULL, 11647947709202498635ULL,
          8157558880208648500ULL, 15836449365943869719ULL, 3827541066533655800ULL, 16216744758350859089ULL}},
    {8, {11948808127664652979ULL, 18129401395615062439ULL, 14290211047259520794ULL, 1305986246446945431ULL,
          4675030903386325993ULL, 12615940630514335409ULL, 16678451020074135388ULL, 9359164750281097718ULL,
          9123614894086663460ULL, 10780642663845578507ULL, 2160395219156968235ULL, 18166268900116670783ULL}},
    {9, {10644971235624936140ULL, 10536918410720682056ULL, 10862608133427553446ULL, 16872330432300582733ULL,
          2346429138836058740ULL, 14116777435302998261ULL, 2315746441400072900ULL, 12970357041477023729ULL,
          14890651783281873554ULL, 14650448965583103906ULL, 16381943302862913414ULL, 110859310174804172ULL}},
    {16, {6499151531129456586ULL, 17052013783615727049ULL, 15351184336890655305ULL, 17518101627630169422ULL,
          11330656994646292044ULL, 12801353579573830097ULL, 1817047208848514198ULL, 9842270133259480700ULL,
          716185752209534321ULL, 9007860195664149727ULL, 14917298748667017720ULL, 13822311115510545980ULL}},
    {17, {12744675400411640606ULL, 427022195719942097ULL, 8299831167098997957ULL, 1863691621057375311ULL,
          17087396686338895151ULL, 7333401649982224408ULL, 11792058836112339485ULL, 7884429528152308674ULL,
          14765400727091677602ULL, 12735884499282837048ULL, 11698107872955528796ULL, 1012177664951337372ULL}},
    {34, {12889558663631934571ULL, 929480543743353896ULL, 17220210767675005033ULL, 8917695622193622009ULL,
          5955659969503605959ULL, 15770113266412771539ULL, 16650717744828857912ULL, 1962191277316372544ULL,
          10081471050194742251ULL, 398845515255603373ULL, 17216560402829815416ULL, 16325552218755841803ULL}},
    {137, {9152267112914171330ULL, 15744182016996939161ULL, 14044605557253981946ULL, 17883442041541260547ULL,
          11772862411929655035ULL, 10795992249919722198ULL, 9562465685222004116ULL, 4638937858825378262ULL,
          6852116009290555770ULL, 8211198010119615856ULL, 4379966861182336056ULL, 4309916212407389146ULL}},
    {300, {4173090319666292666ULL, 17464514253936494979ULL, 4704470653051479314ULL, 8298338707280359944ULL,
          14544725016635861925ULL, 10199236102008483706ULL, 12436376572711477510ULL, 5492896520776836816ULL,
          11270014515419941609ULL, 2346928069542791998ULL, 4592508930786075314ULL, 5153036857073725375ULL}},
};

std::vector<uint64_t> makeStream(uint32_t n)
{
    std::vector<uint64_t> v(n);
    for (uint32_t i = 0; i < n; ++i) v[i] = (uint64_t)i * 7 + 3;
    return v;
}

template <class C, size_t N>
void checkGolden(const GoldenXof (&golden)[N])
{
    for (const GoldenXof &g : golden)
    {
        const std::vector<uint64_t> in = makeStream(g.n);

        uint64_t dig[4];
        hashcore::hash_le64<C>(in.data(), g.n, dig);
        for (int i = 0; i < 4; ++i) ASSERT_EQ(dig[i], g.out[i]) << "digest n=" << g.n << " word=" << i;

        // The transcript's hasher, absorbing in two pieces at every split point.
        for (uint32_t split = 0; split <= g.n; split += (g.n > 40 ? 13 : 1))
        {
            hashcore::Hasher<C> h;
            h.init();
            h.absorb(in.data(), split);
            h.absorb(in.data() + split, g.n - split);
            for (uint32_t ob = 0; ob < 3; ++ob)
            {
                uint64_t x[4];
                h.finalize_xof(ob, x);
                for (int i = 0; i < 4; ++i)
                    ASSERT_EQ(x[i], g.out[4 * ob + i]) << "n=" << g.n << " split=" << split << " block=" << ob;
            }
        }
    }
}

// xof8 of the first 8 words of the stream 7i + 3: the words hashed as a tree node, then XOF block 1
// of that digest. From tests/hash_core_golden.py.
const uint64_t kSha256GoldenXof8[8] = {
    6490625544983568441ULL, 18081771834186824099ULL, 17961885020298832840ULL, 1049990028784439878ULL,
    5781219986474676399ULL, 3056699585114375395ULL, 3349287415978255770ULL, 18056932147414170903ULL,
};
const uint64_t kKeccak256GoldenXof8[8] = {
    11948808127664652979ULL, 18129401395615062439ULL, 14290211047259520794ULL, 1305986246446945431ULL,
    4675030903386325993ULL, 12615940630514335409ULL, 16678451020074135388ULL, 9359164750281097718ULL,
};

// Grinding's hash, and the verifier's entry to it (xof8), which takes any representative of a word.
template <class C>
void checkXof8(const uint64_t want[8])
{
    const std::vector<uint64_t> in = makeStream(8);
    uint64_t out[8];
    hashcore::xof8<C>(in.data(), out);
    for (int i = 0; i < 8; ++i) ASSERT_EQ(out[i], want[i]) << "xof8 word=" << i;

    Goldilocks::Element x[8], y[8];
    for (int i = 0; i < 8; ++i) x[i].fe = in[i] + (i % 3 == 0 ? hashcore::GL_P : 0);
    HashGoldilocks<C>::xof8(y, x);
    for (int i = 0; i < 8; ++i) ASSERT_EQ(y[i].fe, want[i]) << "verifier xof8 word=" << i;
}

// A word is hashed as its canonical value: x and x + p are the same element.
template <class C>
void checkCanonicalInput()
{
    for (uint32_t n : {1u, 8u, 9u, 17u, 40u})
    {
        std::vector<uint64_t> a = makeStream(n), b = a;
        a[0] = 0;
        b[0] = hashcore::GL_P;
        for (uint32_t i = 1; i < n; i += 2) b[i] += hashcore::GL_P;
        uint64_t da[4], db[4];
        hashcore::hash_le64<C>(a.data(), n, da);
        hashcore::hash_le64<C>(b.data(), n, db);
        for (int i = 0; i < 4; ++i)
        {
            ASSERT_EQ(da[i], db[i]) << "n=" << n;
            ASSERT_LT(da[i], hashcore::GL_P);
        }
    }
}

// SHA-256 tree nodes when they are the compression alone over the children (NODE_PADDED false):
// n words of the stream 7i + 3.
// From tests/hash_core_golden.py, a pure-Python compression that it checks against hashlib.
struct GoldenNode
{
    uint32_t n;
    uint64_t out[4];
};

const GoldenNode kSha256GoldenNodes[] = {
    {8,  {6490625544983568441ULL, 18081771834186824099ULL, 17961885020298832840ULL, 1049990028784439878ULL}},
    {12, {7314112153684455018ULL, 5342034752842931652ULL, 14411101521876826341ULL, 6091195658591887192ULL}},
    {16, {17098559992063545422ULL, 6131140903966353900ULL, 9518012733446718988ULL, 1773255105806819682ULL}},
};

// A tree node of 2, 3 and 4 children is what the core states (NODE_PADDED): the padded hash of the
// children, or the compression alone, whose digests `alone` holds. Children are hashed as their
// canonical values, and the verifier's entry (merkleNode) agrees.
template <class C>
void checkNode(const GoldenNode *alone)
{
    const uint32_t sizes[] = {8, 12, 16};
    for (uint32_t k = 0; k < 3; ++k)
    {
        const uint32_t n = sizes[k];
        std::vector<uint64_t> in = makeStream(n);
        uint64_t want[4];
        if constexpr (C::NODE_PADDED)
        {
            hashcore::hash_le64<C>(in.data(), n, want);
        }
        else
        {
            ASSERT_EQ(alone[k].n, n);
            for (int i = 0; i < 4; ++i) want[i] = alone[k].out[i];
        }
        uint64_t dig[4];
        hashcore::hash_node<C>(in.data(), n, dig);
        for (int i = 0; i < 4; ++i) ASSERT_EQ(dig[i], want[i]) << "node n=" << n << " word=" << i;

        for (uint32_t i = 0; i < n; i += 3) in[i] += hashcore::GL_P;
        Goldilocks::Element node[4];
        HashGoldilocks<C>::merkleNode(node, (Goldilocks::Element *)in.data(), n);
        for (int i = 0; i < 4; ++i) ASSERT_EQ(node[i].fe, want[i]) << "merkleNode n=" << n << " word=" << i;
    }
}

// merkletree against the definition: leaf = H(row), node = hash_node(its children), each level
// padded with zero digests up to a multiple of the arity.
template <class C>
void checkMerkleTree(uint64_t nRows, uint64_t nCols, uint64_t arity)
{
    using H = HashGoldilocks<C>;
    std::vector<Goldilocks::Element> trace(nRows * nCols);
    uint64_t x = 0x9E3779B97F4A7C15ull;
    for (auto &e : trace)
    {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        e.fe = x;   // any representative, also in [p, 2^64)
    }

    std::vector<std::vector<uint64_t>> level(1);
    level[0].resize(nRows * 4);
    for (uint64_t r = 0; r < nRows; ++r)
        hashcore::hash_le64<C>((const uint64_t *)&trace[r * nCols], (uint32_t)nCols, &level[0][r * 4]);
    uint64_t numElems = 0;
    while (level.back().size() > 4)
    {
        std::vector<uint64_t> cur = level.back();
        cur.resize(cur.size() + ((arity - (cur.size() / 4) % arity) % arity) * 4, 0);
        numElems += cur.size();
        std::vector<uint64_t> next(cur.size() / arity);
        for (uint64_t i = 0; i < next.size() / 4; ++i)
            hashcore::hash_node<C>(&cur[i * arity * 4], (uint32_t)(arity * 4), &next[i * 4]);
        level.back() = cur;
        level.push_back(next);
    }
    numElems += 4;

    std::vector<Goldilocks::Element> tree(numElems);
    H::merkletree(tree.data(), trace.data(), nCols, nRows, arity);
    uint64_t off = 0;
    for (const auto &l : level)
    {
        for (uint64_t i = 0; i < l.size(); ++i)
            ASSERT_EQ(tree[off + i].fe, l[i]) << "rows=" << nRows << " cols=" << nCols << " arity=" << arity
                                              << " elem=" << off + i;
        off += l.size();
    }

    Goldilocks::Element root[4];
    H::merkletreeReduce(root, tree.data(), nRows, arity);
    for (int i = 0; i < 4; ++i) ASSERT_EQ(root[i].fe, level.back()[i]);
}

// The nonce is the smallest one that the verifier's check (xof8) accepts at n_bits.
template <class C>
void checkGrinding()
{
    const uint64_t in[3] = {0x1234567ull, hashcore::GL_P - 1, 42};
    const uint32_t n_bits = 12;
    uint64_t nonce = 0;
    HashGoldilocks<C>::grinding(nonce, in, n_bits);
    for (uint64_t n = 0; n <= nonce; ++n)
    {
        const uint64_t m[8] = {in[0], in[1], in[2], n, 0, 0, 0, 0};
        uint64_t out[8];
        hashcore::xof8<C>(m, out);
        ASSERT_EQ(out[0] < (uint64_t(1) << (64 - n_bits)), n == nonce) << "nonce " << n;
    }
}

}  // namespace

TEST(HashCore, Sha256MatchesHashlib) { checkGolden<sha256core::Core>(kSha256Golden); }
TEST(HashCore, Sha256HashesTheCanonicalValue) { checkCanonicalInput<sha256core::Core>(); }
TEST(HashCore, Sha256MerkleNode) { checkNode<sha256core::Core>(kSha256GoldenNodes); }
TEST(HashCore, Sha256MerkleTree)
{
    for (uint64_t nCols : {1ull, 7ull, 8ull, 9ull, 38ull})
        for (uint64_t nRows : {1ull, 2ull, 37ull, 64ull}) checkMerkleTree<sha256core::Core>(nRows, nCols, 2);
}
TEST(HashCore, Sha256Xof8) { checkXof8<sha256core::Core>(kSha256GoldenXof8); }
TEST(HashCore, Sha256GrindingFindsTheMinimalNonce) { checkGrinding<sha256core::Core>(); }

TEST(HashCore, Keccak256MatchesTheReference) { checkGolden<keccakcore::Core>(kKeccak256Golden); }
TEST(HashCore, Keccak256HashesTheCanonicalValue) { checkCanonicalInput<keccakcore::Core>(); }
TEST(HashCore, Keccak256MerkleNode) { checkNode<keccakcore::Core>(nullptr); }
TEST(HashCore, Keccak256MerkleTree)
{
    for (uint64_t nCols : {1ull, 16ull, 17ull, 18ull, 38ull})
        for (uint64_t nRows : {1ull, 2ull, 37ull, 64ull})
            for (uint64_t arity : {2ull, 4ull}) checkMerkleTree<keccakcore::Core>(nRows, nCols, arity);
}
TEST(HashCore, Keccak256Xof8) { checkXof8<keccakcore::Core>(kKeccak256GoldenXof8); }
TEST(HashCore, Keccak256GrindingFindsTheMinimalNonce) { checkGrinding<keccakcore::Core>(); }
