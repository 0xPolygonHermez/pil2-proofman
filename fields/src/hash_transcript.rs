//! Fiat-Shamir transcript of SHA-256 and Keccak-256: the hash of the absorbed stream, with the
//! challenges read off an XOF built on its digest.
//!
//! The construction is `hashcore::Hasher` of the C++ prover
//! (`pil2-stark/src/goldilocks/src/hash_core.hpp`), with blake3's conventions: an element
//! is absorbed as its canonical value in 8 little-endian bytes, and a digest is read as four
//! little-endian words, each reduced to `[0, p)`. XOF block 0 is the digest `D`; block `j >= 1`
//! is the digest of `D`'s four words followed by the word `j`.
//!
//! Wraps the reference crate of each hash, so this side is the oracle for the C++ cores.

use alloc::vec::Vec;

use crate::blake3_transcript::canon;
use crate::PrimeField64;

/// A hash with a 32-byte digest, at the surface the transcript uses.
pub trait TranscriptHash: Clone + Default {
    fn update(&mut self, bytes: &[u8]);
    /// The digest of what was absorbed so far. Does not consume: the transcript keeps absorbing.
    fn digest(&self) -> [u8; 32];
}

impl TranscriptHash for sha2::Sha256 {
    fn update(&mut self, bytes: &[u8]) {
        sha2::Digest::update(self, bytes)
    }
    fn digest(&self) -> [u8; 32] {
        sha2::Digest::finalize(self.clone()).into()
    }
}

/// Keccak-256 as Ethereum uses it: the pre-standard padding (0x01), not SHA3-256's (0x06).
impl TranscriptHash for sha3::Keccak256 {
    fn update(&mut self, bytes: &[u8]) {
        sha3::Digest::update(self, bytes)
    }
    fn digest(&self) -> [u8; 32] {
        sha3::Digest::finalize(self.clone()).into()
    }
}

pub type Sha256Transcript<F> = HashTranscript<F, sha2::Sha256>;
pub type Keccak256Transcript<F> = HashTranscript<F, sha3::Keccak256>;

/// Words in a digest, in an XOF block and in what `get_state` returns.
pub const HASH_TRANSCRIPT_WORDS: usize = 4;

fn digest_words<H: TranscriptHash>(hasher: &H) -> [u64; HASH_TRANSCRIPT_WORDS] {
    let bytes = hasher.digest();
    core::array::from_fn(|i| canon(u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap())))
}

pub struct HashTranscript<F: PrimeField64, H: TranscriptHash> {
    hasher: H,
    /// The XOF block currently loaded.
    xof: [u64; HASH_TRANSCRIPT_WORDS],
    /// Words already consumed from `xof`.
    offset: usize,
    /// Index of the block held in `xof`.
    block: u64,
    /// Whether `xof` reflects the current absorbed stream.
    valid: bool,
    _marker: core::marker::PhantomData<F>,
}

impl<F: PrimeField64, H: TranscriptHash> Default for HashTranscript<F, H> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: PrimeField64, H: TranscriptHash> HashTranscript<F, H> {
    pub fn new() -> Self {
        HashTranscript {
            hasher: H::default(),
            xof: [0u64; HASH_TRANSCRIPT_WORDS],
            offset: 0,
            block: 0,
            valid: false,
            _marker: core::marker::PhantomData,
        }
    }

    pub fn put(&mut self, inputs: &[F]) {
        // Absorbing nothing leaves the stream, and so the position in its XOF, as they were.
        if inputs.is_empty() {
            return;
        }
        for x in inputs {
            self.hasher.update(&x.as_canonical_u64().to_le_bytes());
        }
        // The stream changed, so XOF material from the old prefix is stale.
        self.valid = false;
        self.offset = 0;
        self.block = 0;
    }

    fn load_block(&mut self) {
        let digest = digest_words(&self.hasher);
        self.xof = if self.block == 0 {
            digest
        } else {
            let mut h = H::default();
            for w in digest.iter().chain(core::iter::once(&self.block)) {
                h.update(&w.to_le_bytes());
            }
            digest_words(&h)
        };
        self.offset = 0;
        self.valid = true;
    }

    fn get_fields1(&mut self) -> F {
        if !self.valid {
            self.block = 0;
            self.load_block();
        } else if self.offset == HASH_TRANSCRIPT_WORDS {
            self.block += 1;
            self.load_block();
        }
        let v = self.xof[self.offset];
        self.offset += 1;
        F::from_u64(v)
    }

    /// The digest of the transcript so far. Does not consume.
    pub fn get_state(&mut self) -> Vec<F> {
        digest_words(&self.hasher).iter().map(|&w| F::from_u64(w)).collect()
    }

    pub fn get_field(&mut self, value: &mut [F]) {
        for v in value.iter_mut().take(3) {
            *v = self.get_fields1();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Field, Goldilocks};

    const GL_P: u64 = 0xFFFFFFFF00000001;

    fn words(n: usize) -> Vec<Goldilocks> {
        (0..n).map(|i| Goldilocks::new((i as u64) * 7 + 3)).collect()
    }

    fn draw<H: TranscriptHash>(t: &mut HashTranscript<Goldilocks, H>, n: usize) -> Vec<u64> {
        (0..n)
            .map(|_| {
                let mut v = [Goldilocks::ZERO; 1];
                t.get_field(&mut v);
                v[0].as_canonical_u64()
            })
            .collect()
    }

    /// The vectors of the C++ cores' tests (tests/test_hash_core_cpu.cpp): n words `7 i + 3`, the
    /// first three XOF blocks, produced outside this codebase. Here the reference crate of the hash
    /// computes them, so the crate, the C++ core and the generator agree on every row.
    fn check_golden<H: TranscriptHash>(golden: &[(usize, [u64; 12])]) {
        for (n, expect) in golden {
            let mut t = HashTranscript::<Goldilocks, H>::new();
            t.put(&words(*n));
            let state: Vec<u64> = t.get_state().iter().map(|x| x.as_canonical_u64()).collect();
            assert_eq!(state, &expect[..4], "n = {n}");
            assert_eq!(draw(&mut t, 12), expect, "n = {n}");
        }
    }

    #[test]
    fn sha256_matches_the_cpp_golden_vectors() {
        check_golden::<sha2::Sha256>(&SHA256_GOLDEN);
    }

    #[test]
    fn keccak256_matches_the_cpp_golden_vectors() {
        check_golden::<sha3::Keccak256>(&KECCAK256_GOLDEN);
    }

    /// An element is absorbed as its canonical value, whatever representative it arrives in.
    #[test]
    fn absorbs_the_canonical_representative() {
        let mut a = Sha256Transcript::<Goldilocks>::new();
        a.put(&[Goldilocks::new(5), Goldilocks::ZERO]);
        let mut b = Sha256Transcript::<Goldilocks>::new();
        b.put(&[Goldilocks::new(GL_P + 5), Goldilocks::new(GL_P)]);
        assert_eq!(a.get_state(), b.get_state());
    }

    /// A put after a read restarts the XOF from the new prefix, and get_state does not consume.
    #[test]
    fn put_invalidates_and_get_state_does_not_consume() {
        let mut t = Sha256Transcript::<Goldilocks>::new();
        t.put(&words(4));
        let a = draw(&mut t, 3);
        t.put(&words(1));
        let _ = t.get_state();
        let b = draw(&mut t, 3);
        assert_ne!(a, b);

        let mut fresh = Sha256Transcript::<Goldilocks>::new();
        fresh.put(&words(4));
        fresh.put(&words(1));
        assert_eq!(draw(&mut fresh, 3), b);
    }

    /// As in the C++ transcript (StreamTranscript::absorb): an empty put does not rewind the XOF.
    #[test]
    fn an_empty_put_keeps_the_challenge_position() {
        fn check<H: TranscriptHash>() {
            let mut t = HashTranscript::<Goldilocks, H>::new();
            t.put(&words(4));
            let mut got = draw(&mut t, 1);
            t.put(&[]);
            got.extend(draw(&mut t, 5));

            let mut fresh = HashTranscript::<Goldilocks, H>::new();
            fresh.put(&words(4));
            assert_eq!(got, draw(&mut fresh, 6));
        }
        check::<sha2::Sha256>();
        check::<sha3::Keccak256>();
    }

    #[rustfmt::skip]
    const SHA256_GOLDEN: [(usize, [u64; 12]); 10] = [
        (0, [1449310910991872227, 2646268962349054874, 5517924826087534119, 6176777564751238564,
            18150758057639235, 14148984551947872, 9692441064754892266, 10231405547813079096,
            8276562181843281622, 9309708279305647993, 4114999218212992370, 418012399283531777]),
        (1, [1557487946971659829, 9172064646502976074, 11651066750355833624, 10084203559633915999,
            11796834819991255711, 886294555589791097, 7168508168000398033, 1941061175729342999,
            8119686534269449612, 2858726091871991363, 2280908059870750454, 1725993146177056430]),
        (7, [51644410146018820, 8220645995430176595, 13252605839675638360, 12915772330355862950,
            2825360415746491715, 4259034689996238878, 8030877864648134900, 7155708813992245722,
            9477064479746816548, 13936517290524298545, 12352418392793075406, 11068797609347447923]),
        (8, [12054518400442513278, 11377475607731005310, 3541683918066663055, 5246974236745870463,
            1634478244840528505, 6241388673950812250, 3072006049369992697, 17847956252091855031,
            14516373780900056635, 9018541205005087339, 3154882846917298772, 4509287348267161458]),
        (9, [18310565221610775139, 2201179579751933063, 10674292031654802774, 17466519488165243434,
            18040040538740130882, 14585738839915400656, 9073003438332956069, 6032147027476819248,
            10642722919020797327, 3029624445897475406, 15542221309186789752, 8947857817863132827]),
        (16, [10491118817752576582, 408359083069891779, 4549784229872515567, 4489266808602224187,
            4168933727514441160, 11458810358089039576, 15612623926493300144, 5205722995160456867,
            14925151593420531955, 477901327515814751, 15336501575399496570, 369354248228779866]),
        (17, [10015636088818621934, 13425106534817107099, 10126199659498404479, 679562118628484822,
            616090727633628457, 1053202615243089041, 792840948483071372, 13391588767390230120,
            5374783439903735141, 6065264318886762461, 6588682939143406293, 9532590345869889261]),
        (34, [2580225448357469485, 13219928573494517092, 17851905442792094557, 15155934100898690828,
            15658436617615486536, 13223510768000676060, 14551492582976675647, 15615708809892613284,
            822721654774770664, 5742501581163813148, 13239918378995051648, 5903073605578059926]),
        (137, [677565276978962406, 16089034070793124570, 18160029152665546139, 6658058402428468106,
            5414617652461450587, 13462135577103513844, 16025566110760984883, 8128254634325329942,
            5013975337746322109, 4559104640821325672, 5138973426439409757, 1944595082612083760]),
        (300, [10979791122207980992, 9280790409908140200, 2244217604581826234, 17917737560184123145,
            11554508311469576745, 16084930659185100834, 13013325336298776654, 2470886258995618504,
            6811208780354494522, 15615591630182791588, 11206003449396408633, 14290598960065508715]),
    ];

    #[rustfmt::skip]
    const KECCAK256_GOLDEN: [(usize, [u64; 12]); 10] = [
        (0, [4333579421379646149, 13836122230913597074, 4262519377828905189, 8116759062988257915,
            5229288653084592470, 17653440208452465099, 15963952784571104406, 15810958024799484408,
            16103377161689445693, 9223596087144461693, 17013117954616587798, 13563854837846934050]),
        (1, [1900992900621878320, 4301839664443624999, 563613080659949589, 1857007261070984753,
            2602239685891304296, 9242277674633953943, 3100645834498631257, 17571574408047458983,
            13738952363134087991, 9182556322734138470, 12342177747402179413, 12572110696385962840]),
        (7, [16603106361462209867, 15653533639651781543, 1940453990691825815, 325782779300642448,
            8904577551222273703, 6658852999416410423, 3738225206875701841, 11647947709202498635,
            8157558880208648500, 15836449365943869719, 3827541066533655800, 16216744758350859089]),
        (8, [11948808127664652979, 18129401395615062439, 14290211047259520794, 1305986246446945431,
            4675030903386325993, 12615940630514335409, 16678451020074135388, 9359164750281097718,
            9123614894086663460, 10780642663845578507, 2160395219156968235, 18166268900116670783]),
        (9, [10644971235624936140, 10536918410720682056, 10862608133427553446, 16872330432300582733,
            2346429138836058740, 14116777435302998261, 2315746441400072900, 12970357041477023729,
            14890651783281873554, 14650448965583103906, 16381943302862913414, 110859310174804172]),
        (16, [6499151531129456586, 17052013783615727049, 15351184336890655305, 17518101627630169422,
            11330656994646292044, 12801353579573830097, 1817047208848514198, 9842270133259480700,
            716185752209534321, 9007860195664149727, 14917298748667017720, 13822311115510545980]),
        (17, [12744675400411640606, 427022195719942097, 8299831167098997957, 1863691621057375311,
            17087396686338895151, 7333401649982224408, 11792058836112339485, 7884429528152308674,
            14765400727091677602, 12735884499282837048, 11698107872955528796, 1012177664951337372]),
        (34, [12889558663631934571, 929480543743353896, 17220210767675005033, 8917695622193622009,
            5955659969503605959, 15770113266412771539, 16650717744828857912, 1962191277316372544,
            10081471050194742251, 398845515255603373, 17216560402829815416, 16325552218755841803]),
        (137, [9152267112914171330, 15744182016996939161, 14044605557253981946, 17883442041541260547,
            11772862411929655035, 10795992249919722198, 9562465685222004116, 4638937858825378262,
            6852116009290555770, 8211198010119615856, 4379966861182336056, 4309916212407389146]),
        (300, [4173090319666292666, 17464514253936494979, 4704470653051479314, 8298338707280359944,
            14544725016635861925, 10199236102008483706, 12436376572711477510, 5492896520776836816,
            11270014515419941609, 2346928069542791998, 4592508930786075314, 5153036857073725375]),
    ];
}
